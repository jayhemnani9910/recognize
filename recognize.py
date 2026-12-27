"""Find things in photos by name with Meta's SAM 3.

recognize photos/ -p "red car" writes marked-up pictures, masks and the data to a folder.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pillow_heif import register_heif_opener

register_heif_opener()  # iPhone photos
# Pillow stops at twice this. Phones reach 200 million.
Image.MAX_IMAGE_PIXELS = 300_000_000

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"}
# Only these, whatever the file is called: Pillow hands some others to outside programs.
FORMATS = ["JPEG", "PNG", "HEIF", "WEBP", "BMP", "TIFF"]
GDAL_NODATA = 42113  # the TIFF tag for the number that means "no data here"
CROWD = 70  # from about here on, SAM 3 misses some in one photo
MATCH_KEYS = ["match", "word", "score", "box", "area", "mask"]
# What the EXIF orientation tag asks for.
TURNS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}
COLORS = [
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (188, 189, 34),
    (23, 190, 207),
]


class Stop(Exception):
    """A problem that ends the run, with a message for the user."""


class Detector:
    """SAM 3 through Hugging Face transformers, on an NVIDIA GPU or the CPU."""

    def __init__(self, model, device):
        import torch
        import transformers

        transformers.logging.set_verbosity_error()
        self.torch = torch
        self.device = device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device == "cuda" and not torch.cuda.is_available():
            raise Stop("PyTorch can't see an NVIDIA GPU. Leave out --device cuda.")
        try:
            try:
                # Without this, a model that is already here still waits for the internet.
                self.load(transformers, model, local_files_only=True)
            except OSError:
                self.load(transformers, model)
        except (Stop, MemoryError):
            raise
        except Exception as error:
            if isinstance(error, RuntimeError) and "memory" in str(error):
                raise
            # A name that doesn't exist gives "a private or gated repo".
            if "gated" in str(error).replace("private or gated", ""):
                raise Stop(
                    f"The {model} weights are gated. Ask for access at "
                    f"https://huggingface.co/{model}, then run: hf auth login\n"
                    f"Hugging Face says: {error}"
                ) from error
            raise Stop(
                f"Can't load the model {model}: {error}\n"
                "Check the --model name. The first run also needs the internet."
            ) from error
        self.model.to(self.device).eval()
        # Half precision is over twice as fast. Scores move by up to 0.05.
        self.half = self.device == "cuda" and torch.cuda.is_bf16_supported(
            including_emulation=False
        )

    def load(self, transformers, model, **options):
        self.processor = transformers.Sam3Processor.from_pretrained(model, **options)
        self.model, info = transformers.Sam3Model.from_pretrained(
            model, output_loading_info=True, **options
        )
        if info["missing_keys"]:
            # transformers fills these with random numbers, and the results are random too.
            raise Stop(f"{model} is not a complete SAM 3 model.")
        if len(self.processor.tokenizer) < self.model.vocab_size:
            # transformers makes an empty tokenizer then, and all words look the same.
            raise OSError("tokenizer.json is missing")

    def find(self, img, words, threshold):
        """Yield (word, score, box, mask) for each match, best first per word."""
        torch = self.torch
        w, h = img.size
        self.best = {}  # the top score of each word, also when it is under the threshold
        texts = [self.processor(text=word, return_tensors="pt") for word in words]
        for word, text in zip(words, texts):
            if text["input_ids"].shape[1] > 32:
                raise Stop(f"This prompt is too long, use a short phrase: {word}")
        half = torch.autocast(self.device, torch.bfloat16, enabled=self.half)
        with torch.inference_mode(), half:
            pixels = self.processor(images=img, return_tensors="pt")["pixel_values"]
            # The photo is encoded once, however many words there are.
            vision = self.model.get_vision_features(pixels.to(self.device))
            for word, text in zip(words, texts):
                out = self.model(vision_embeds=vision, **text.to(self.device))
                scores = out.pred_logits[0].float().sigmoid()
                scores = scores * out.presence_logits[0].float().sigmoid()
                self.best[word] = scores.max().item()
                for i in scores.argsort(descending=True).tolist():
                    if scores[i] < threshold:
                        break
                    # Masks are scaled up one at a time: a big photo with many
                    # matches would not fit in GPU memory all at once.
                    mask = torch.nn.functional.interpolate(
                        out.pred_masks[0, i].float().sigmoid()[None, None],
                        size=(h, w),
                        mode="bilinear",
                    )[0, 0]
                    x0, y0, x1, y1 = out.pred_boxes[0, i].float().clamp(0, 1).tolist()
                    box = [x0 * w, y0 * h, x1 * w, y1 * h]
                    yield word, scores[i].item(), box, (mask > 0.5).cpu().numpy()


class Marker:
    """Draws matches on a copy of the photo."""

    def __init__(self, img):
        self.pixels = np.array(img)
        self.labels = []

    def add(self, mask, box, label):
        color = COLORS[len(self.labels) % len(COLORS)]
        rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        if len(rows):
            # Only the part of the photo the mask covers, a strip at a time: big photos
            # would take seconds and gigabytes otherwise.
            for top in range(rows[0], rows[-1] + 1, 500):
                strip = slice(top, top + 500), slice(cols[0], cols[-1] + 1)
                pixels, inside = self.pixels[strip], mask[strip]
                pixels[inside] = pixels[inside] * 0.6 + np.array(color) * 0.4
        self.labels.append((box, label, color))

    def picture(self):
        img = Image.fromarray(self.pixels)
        draw = ImageDraw.Draw(img)
        # Lines and text grow with the photo, so they stay readable.
        size = min(max(img.size), 4 * min(img.size))
        line = max(1, round(size / 500))
        font = ImageFont.load_default(max(10, size / 60))
        right, bottom = img.width - 1, img.height - 1
        for (x0, y0, x1, y1), _, color in self.labels:
            corners = (x0, y0, max(x0, min(x1, right)), max(y0, min(y1, bottom)))
            draw.rectangle(corners, outline=color, width=line)
        # Labels go on top of all boxes, and move down to where they hide no other label.
        placed = []
        for (x0, y0, _, _), label, color in self.labels:
            _, _, tw, th = draw.textbbox((0, 0), label, font=font)
            tx = max(0, min(x0, img.width - tw))
            top = ty = max(0, y0 - th)
            for px, py, pw, ph in sorted(placed, key=lambda box: box[1]):
                if tx < px + pw and px < tx + tw and ty < py + ph and py < ty + th:
                    ty = py + ph + 1
            if ty + th > img.height:
                ty = top
            placed.append((tx, ty, tw, th))
            draw.rectangle((tx, ty, tx + tw, ty + th), fill=color)
            draw.text((tx, ty), label, fill="white", font=font)
        return img


class Results:
    """The output folder. results.json is saved after every photo, so a stopped run can go on."""

    def __init__(self, folder, settings):
        self.folder = folder
        self.file = folder / "results.json"
        self.data = {**settings, "photos": []}
        self.refuse_links()
        # How results.json may look on disk if no other run writes to it.
        self.saved = [stamp(self.file) if self.file.exists() else None]
        if self.file.exists():
            self.data = self.load(settings)
            self.clear(self.data.pop("unfinished", None))
            for path in self.data.pop("leftover", []):
                (folder / path).unlink(missing_ok=True)
        elif (folder / "results.csv").exists() or any(
            (folder / sub).is_dir() and any((folder / sub).iterdir())
            for sub in ("marked", "masks")
        ):
            raise Stop(
                f"{folder} has files but no results.json, so they may be from "
                "something else. Pick another -o folder."
            )
        self.photos = {p["photo"]: p for p in self.data["photos"]}
        self.names = self.names_taken()

    def refuse_links(self):
        """A link in a folder from someone else could send our files, or deletes, elsewhere."""
        subs = [self.folder / "marked", self.folder / "masks"]
        ours = [*subs, self.folder / "results.csv", self.folder / "results.json.part"]
        inside = (f for sub in subs if sub.is_dir() for f in sub.iterdir())
        for path in (*ours, *inside):
            if path.is_symlink():
                raise Stop(f"{path} is a link. Pick another -o folder.")

    def load(self, settings):
        try:
            data = json.loads(self.file.read_text(encoding="utf-8"))
            old = {key: data[key] for key in settings}
            paths = {path for p in data["photos"] for path in files_of(p)}
            paths.update(data.get("leftover", []), [f"marked/{data.get('unfinished')}"])
            for p in data["photos"]:
                p["photo"], "error" in p or (p["marked"], p["modified"], p["bytes"])
                [[m[key] for key in MATCH_KEYS] for m in p.get("matches", [])]
            # These get deleted when a photo is done again, so never outside the folder.
            if not all(re.fullmatch(r"(marked|masks)/[^/\\]+", p) for p in paths):
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            raise Stop(f"{self.file} is not from recognize. Pick another -o folder.")
        if old == settings:
            return data
        if any("marked" in p for p in data["photos"]):
            raise Stop(
                f"{self.folder} holds a run with other settings: {old}\n"
                "Pick another -o folder."
            )
        return {**data, **settings, "photos": []}

    def done(self, photo):
        old = self.photos.get(readable(photo))
        return (
            old is not None
            and "error" not in old
            and [old["modified"], old["bytes"]] == stamp(photo)
            and all((self.folder / path).exists() for path in files_of(old))
        )

    def warn(self, photos):
        """Say when old results may not be what the user thinks they are."""
        rows = [p for p in self.photos.values() if "error" not in p]
        now = {readable(p): p for p in photos}
        gone = [p for p in rows if p["photo"] not in now]
        gone = sum(not Path(p["photo"]).exists() for p in gone)
        if gone:
            say(
                f"{gone} photos were moved or deleted since the last run. Their old "
                "results stay, so a moved photo counts twice."
            )
        here = [p for p in rows if p["photo"] in now]
        changed = sum(
            stamp(now[p["photo"]]) != [p["modified"], p["bytes"]] for p in here
        )
        if changed:
            say(
                f"{changed} photos changed since the last run, and their old results get "
                "replaced. If these are other photos with the same names, stop now and "
                "use another -o folder."
            )

    def names_taken(self):
        """The names in use, also by files that a user put in our folders."""
        names = {Path(p["marked"]).stem for p in self.data["photos"] if "marked" in p}
        names |= {f.stem for f in self.folder.glob("marked/*")}
        names |= {re.sub(r"_\d+$", "", f.stem) for f in self.folder.glob("masks/*")}
        return {same_name(name) for name in names}

    def name_for(self, photo):
        """A file name for this photo's outputs that nothing else uses."""
        # File systems stop at 255 bytes, and the names get a number and an ending.
        stem = readable(photo.stem).replace("\\", "_")
        stem = stem.encode()[:200].decode(errors="ignore")
        name, n = stem, 1
        while same_name(name) in self.names:
            n += 1
            name = f"{stem}-{n}"
        return name

    def begin(self, photo):
        """Drop what an earlier run saved for this photo, and give the name for its files."""
        old = self.photos.pop(readable(photo), None)
        if old:
            self.data["photos"].remove(old)
        ours = {self.folder / path for path in files_of(old or {})}
        name = Path(old["marked"]).stem if old and "marked" in old else None
        if name is None or set(self.files_named(name)) - ours:
            name = self.name_for(photo)
        # If the run stops halfway through this photo, the next one clears its files.
        self.data["unfinished"] = name
        self.data["leftover"] = sorted(files_of(old or {}))
        self.save()
        for path in ours:
            path.unlink(missing_ok=True)
        return name

    def files_named(self, name):
        """The files on disk that a photo with this name would write."""
        mask = re.compile(re.escape(name) + r"_\d+\.png")
        files = [f for f in self.folder.glob("masks/*") if mask.fullmatch(f.name)]
        marked = [self.folder / f"marked/{name}.{ending}" for ending in ("jpg", "png")]
        return files + [f for f in marked if f.exists()]

    def clear(self, name):
        for file in self.files_named(name) if name else ():
            file.unlink()

    def mask_file(self, name, n):
        return self.folder / f"masks/{name}_{n}.png"

    def add(self, record):
        self.data["photos"].append(record)
        self.data.pop("unfinished", None)
        self.data.pop("leftover", None)
        self.photos[record["photo"]] = record
        if "marked" in record:
            self.names.add(same_name(Path(record["marked"]).stem))
        self.save()

    def check_alone(self):
        if (stamp(self.file) if self.file.exists() else None) not in self.saved:
            raise Stop(f"{self.folder} is used by another run. Pick another -o folder.")

    def save(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.check_alone()
        # Write next to the file, then swap: a crash never leaves half a file.
        part = self.file.with_suffix(".json.part")
        part.write_text(self.text(), encoding="utf-8")
        # Both, because Ctrl-C can come just before or just after the swap.
        self.saved = [self.saved[-1], stamp(part)]
        for wait in (0.1, 0.5, 2, None):
            try:
                os.replace(part, self.file)
                break
            except PermissionError:  # Windows, while another program has it open
                if wait is None:
                    raise
                time.sleep(wait)
        for sub in ("marked", "masks"):
            (self.folder / sub).mkdir(exist_ok=True)

    def text(self):
        """The data as JSON, one line per photo: easy to read, and quick with many photos."""
        rest = {key: value for key, value in self.data.items() if key != "photos"}
        head = json.dumps(rest, ensure_ascii=False)[:-1]
        lines = [json.dumps(photo, ensure_ascii=False) for photo in self.data["photos"]]
        return f'{head}, "photos": [\n' + ",\n".join(lines) + "\n]}\n"

    def save_csv(self):
        """Write results.csv. False if another program, like Excel, has it open."""
        self.check_alone()
        path = self.folder / "results.csv"
        try:
            self.write_csv(path)
        except PermissionError:
            say(f"Can't write {path}. Close it and give the same command again.")
            return False
        return True

    def write_csv(self, path):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            out = csv.writer(f)
            out.writerow(
                [
                    "photo",
                    "match",
                    "word",
                    "score",
                    "x0",
                    "y0",
                    "x1",
                    "y1",
                    "area",
                    "mask",
                ]
            )
            for p in self.data["photos"]:
                for m in p.get("matches", []):
                    out.writerow(
                        [p["photo"], m["match"], m["word"], m["score"], *m["box"]]
                        + [m["area"], m["mask"]]
                    )


def readable(path):
    """The path as text that can always be printed and saved, even with broken letters."""
    return os.fsencode(path).decode("utf-8", "backslashreplace")


def same_name(name):
    """Equal for names that Windows or macOS treats as one file."""
    return unicodedata.normalize("NFC", name).lower()


def stamp(file):
    """Changes when the file changes."""
    info = file.stat()
    return [info.st_mtime, info.st_size]


def files_of(record):
    masks = {m["mask"] for m in record.get("matches", [])}
    return masks | ({record["marked"]} if "marked" in record else set())


def say(text, file=None):
    # A file name can hold control codes, and those could change the whole terminal.
    print(re.sub(r"[^\n\x20-\x7e\xa0-\U0010ffff]", "?", text), file=file, flush=True)


def list_photos(paths):
    photos = []
    for path in map(Path, paths):
        if path.is_dir():
            files = [
                f for f in path.iterdir() if f.is_file() and not f.name.startswith(".")
            ]
            found = sorted(f for f in files if f.suffix.lower() in PHOTO_TYPES)
            other = {f.suffix.lower() or f.name for f in files} - PHOTO_TYPES
            if not found:
                # Not a reason to stop: photos/* also names our own output folder.
                empty = f"No photos I can read in {path}. Folders inside it are not searched."
                if len(paths) == 1:
                    raise Stop(empty)
                say(empty)
            elif other:
                say(f"Skipping other files in {path}: {' '.join(sorted(other))}")
            photos += found
        elif path.is_file():
            photos.append(path)
        else:
            raise Stop(f"No such photo or folder: {path}")
    if not photos:
        raise Stop("No photos I can read in any of these folders.")
    return list(dict.fromkeys(p.resolve() for p in photos))


def open_photo(path):
    with Image.open(path, formats=FORMATS) as img:
        if img.format == "TIFF" and path.suffix.lower() not in PHOTO_TYPES:
            # Camera raw files look like TIFF, and only their tiny preview would be read.
            raise ValueError(
                "looks like a camera raw file, export it as JPG. "
                "If it is a normal TIFF, rename it to .tif"
            )
        img.load()
        profile = img.info.get("icc_profile")
        # Phones save photos sideways with a tag that says how to turn them.
        turn = TURNS.get(img.getexif().get(0x0112))
        if img.mode[0] in "IF":
            # 16-bit and float greyscale: convert() would turn it all white.
            values = np.asarray(img, dtype=np.float32)
            # Measured data, like height maps, marks holes with NaN, a huge number,
            # one of these or its own tag.
            hole = getattr(img, "tag_v2", {}).get(GDAL_NODATA, "nan")
            try:
                hole = np.float32(str(hole).strip("\0 "))
            except ValueError:
                hole = np.nan
            real = values[abs(values) < 1e30]
            for number in (-9999, -32768, -(2**31), hole):
                real = real[real != number]
            if not real.size:
                low, high = 0, 1
            elif img.mode == "F":
                low, high = np.percentile(real, (0.1, 99.9))
            else:
                low, high = real.min(), real.max()
            values = np.nan_to_num((values - low) / max(high - low, 1e-9)).clip(0, 1)
            img = Image.fromarray((values * 255).astype(np.uint8))
        if img.has_transparency_data:
            # See-through parts can hide any color. Show them white.
            img = img.convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
        img = img.convert("RGB")
        # A profile for print or grey colors no longer fits after convert().
        fits = profile and profile[16:20] == b"RGB "
        img.info["icc_profile"] = profile if fits else None
        return img if turn is None else img.transpose(turn)


def mark_photo(photo, changed, img, name, detector, words, threshold, results):
    marker = Marker(img)
    matches = []
    found = detector.find(img, words, threshold)
    for n, (word, score, box, mask) in enumerate(found, 1):
        mask_file = results.mask_file(name, n)
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_file)
        label = f"{n} {word} {score:.2f}" if len(words) > 1 else f"{n}  {score:.2f}"
        marker.add(mask, box, label)
        matches.append(
            {
                "match": n,
                "word": word,
                "score": round(score, 4),
                "box": [round(v, 1) for v in box],
                "area": int(mask.sum()),
                "mask": f"masks/{mask_file.name}",
            }
        )
    # A JPEG can't be longer than 65500 pixels.
    marked = f"marked/{name}.{'jpg' if max(img.size) <= 65500 else 'png'}"
    # Phones save colors in their own range. Without the profile they look dull.
    profile = img.info.get("icc_profile")
    marker.picture().save(results.folder / marked, quality=92, icc_profile=profile)
    return {
        "photo": readable(photo),
        "modified": changed[0],
        "bytes": changed[1],
        "width": img.width,
        "height": img.height,
        "marked": marked,
        "matches": matches,
    }


def run(args):
    words = list(dict.fromkeys(w.strip() for w in args.prompt))
    if "" in words:
        raise Stop("The prompt is empty.")
    for text in (*words, args.model):
        if readable(text) != text:
            raise Stop(f"Some letters can't be read: {readable(text)}")
    folder = Path(args.out).expanduser()
    paths = args.photos
    if len(paths) > 1:
        # photos/* with the same folder as output also names what we wrote there.
        ours = ("marked", "masks", "results.json", "results.csv")
        ours = {(folder / name).resolve() for name in ours}
        paths = [p for p in paths if Path(p).resolve() not in ours]
    photos = list_photos(paths)
    for sub in ("marked", "masks"):
        if any(p.parent == (folder / sub).resolve() for p in photos):
            raise Stop(
                f"Some photos are inside {folder / sub}. Pick another -o folder."
            )

    settings = {"model": args.model, "words": words, "threshold": args.threshold}
    results = Results(folder, settings)
    todo = [p for p in photos if not results.done(p)]
    if len(todo) < len(photos):
        say(f"{len(photos) - len(todo)} photos already done in {folder}")

    for word in words:
        if "," in word:
            say(
                f'"{word}" is one prompt. To find several things, give each its own -p.'
            )

    results.warn(photos)

    detector = None
    failed = total = 0
    results.save()
    try:
        for i, photo in enumerate(todo, 1):
            step = f"[{i}/{len(todo)}] {readable(photo.name)}"
            try:
                # Taken first: a photo that changes from here on is done again next time.
                changed = stamp(photo)
                img = open_photo(photo)
            except Exception as error:  # noqa: BLE001 broken files raise all sorts
                failed += 1
                say(f"{step}: can't read it: {error}")
                results.begin(photo)
                results.add({"photo": readable(photo), "error": str(error)})
                continue
            if detector is None:
                say("Loading SAM 3...")
                detector = Detector(args.model, args.device)
                say(f"Running on {detector.device}")
            # Not earlier: this drops the old results, and the model may fail to load.
            name = results.begin(photo)
            record = mark_photo(
                photo, changed, img, name, detector, words, args.threshold, results
            )
            results.add(record)
            total += len(record["matches"])
            seen = {m["word"] for m in record["matches"]}
            near = [
                f"{word} {int(best * 100 + 0.001) / 100:.2f}"  # never rounded up to the threshold
                for word, best in detector.best.items()
                if word not in seen and best >= 0.1
            ]
            note = f" (under the threshold: {', '.join(near)})" if near else ""
            say(f"{step}: {len(record['matches'])} found{note}")
            for word in words:
                count = sum(m["word"] == word for m in record["matches"])
                if count >= CROWD:
                    say(
                        f"  {count} is a lot of {word} for one photo. SAM 3 may have missed "
                        "some, cut the photo into parts to count them all."
                    )
    finally:
        csv_saved = results.save_csv()

    if not todo:
        say("Nothing new to do.")
        return 0 if csv_saved else 1
    say(f"{total} found in {len(todo) - failed} photos. Saved in {folder}")
    if failed:
        say(f"{failed} photos could not be read, see results.json")
    return 1 if failed or not csv_saved else 0


def score(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="recognize",
        description="Find things in photos by name, mark them, and save the data.",
        epilog='example: recognize photos/ -p person -p "red car"',
    )
    parser.add_argument("photos", nargs="+", help="photos, or folders of photos")
    parser.add_argument(
        "-p",
        "--prompt",
        action="append",
        required=True,
        help='what to find, like dog or "red car"; repeat it to find several things',
    )
    parser.add_argument(
        "-o", "--out", default="recognize-out", help="output folder (%(default)s)"
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=score,
        default=0.5,
        help="lowest score to keep, 0 to 1 (%(default)s)",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument(
        "--model", default="facebook/sam3", help="Hugging Face id or local folder"
    )
    args = parser.parse_intermixed_args(argv)
    for stream in (sys.stdout, sys.stderr):
        # A file name the terminal can't show must not end the run.
        stream.reconfigure(errors="replace")
    try:
        return run(args)
    except Stop as stop:
        say(f"recognize: {stop}", sys.stderr)
        return 2
    except BrokenPipeError:
        # recognize ... | head: nobody reads on. Python would complain again at the end.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    except OSError as error:
        # A full disk, a folder we may not write to.
        say(f"recognize: {error}", sys.stderr)
        return 1
    except (MemoryError, RuntimeError) as error:
        text = str(error)
        if "CUDA" in text and "out of memory" in text:
            print(
                "recognize: not enough free GPU memory, SAM 3 needs about 5 GB. "
                "Close other programs that use the GPU, or add --device cpu.",
                file=sys.stderr,
            )
        elif "no kernel image" in text:
            say(
                "recognize: this PyTorch is too new for your NVIDIA card. "
                "Add --device cpu.",
                sys.stderr,
            )
        elif isinstance(error, MemoryError) or re.search(
            "allocate memory|not enough memory", text
        ):
            print(
                "recognize: not enough memory, SAM 3 needs about 5 GB. "
                "Close other programs and give the same command again.",
                file=sys.stderr,
            )
        else:
            raise
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to go on.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
