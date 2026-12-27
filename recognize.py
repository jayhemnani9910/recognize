"""Find things in photos by name with Meta's SAM 3.

recognize photos/ -p "red car" writes marked-up pictures, masks and the data to a folder.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
UNREADABLE = (OSError, SyntaxError, ValueError, Image.DecompressionBombError)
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
            self.processor = transformers.Sam3Processor.from_pretrained(model)
            self.model = transformers.Sam3Model.from_pretrained(model)
        except OSError as error:
            raise Stop(
                f"Can't load the model {model}:\n{error}\n\n"
                "The weights are gated. Ask for access at "
                "https://huggingface.co/facebook/sam3, then run: hf auth login"
            ) from error
        self.model.to(self.device).eval()

    def find(self, img, words, threshold):
        """Yield (word, score, box, mask) for each match, best first per word."""
        torch = self.torch
        w, h = img.size
        with torch.inference_mode():
            pixels = self.processor(images=img, return_tensors="pt")["pixel_values"]
            # The photo is encoded once, however many words there are.
            vision = self.model.get_vision_features(pixels.to(self.device))
            for word in words:
                text = self.processor(text=word, return_tensors="pt").to(self.device)
                if text["input_ids"].shape[1] > 32:
                    raise Stop(f"This prompt is too long, use a short phrase: {word}")
                out = self.model(vision_embeds=vision, **text)
                scores = out.pred_logits[0].sigmoid() * out.presence_logits[0].sigmoid()
                for i in scores.argsort(descending=True).tolist():
                    if scores[i] <= threshold:
                        break
                    # Masks are scaled up one at a time: a big photo with many
                    # matches would not fit in GPU memory all at once.
                    mask = torch.nn.functional.interpolate(
                        out.pred_masks[0, i].sigmoid()[None, None],
                        size=(h, w),
                        mode="bilinear",
                    )[0, 0]
                    x0, y0, x1, y1 = out.pred_boxes[0, i].clamp(0, 1).tolist()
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
            # Only touch the part of the photo the mask covers: much faster on big photos.
            area = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
            pixels, mask = self.pixels[area], mask[area]
            pixels[mask] = pixels[mask] * 0.6 + np.array(color) * 0.4
        self.labels.append((box, label, color))

    def picture(self):
        img = Image.fromarray(self.pixels)
        draw = ImageDraw.Draw(img)
        # Lines and text grow with the photo, so they stay readable.
        size = max(img.size)
        line = max(1, round(size / 500))
        font = ImageFont.load_default(max(10, size / 60))
        for (x0, y0, x1, y1), label, color in self.labels:
            draw.rectangle((x0, y0, x1, y1), outline=color, width=line)
            _, _, tw, th = draw.textbbox((0, 0), label, font=font)
            tx = max(0, min(x0, img.width - tw))
            ty = max(0, y0 - th)
            draw.rectangle((tx, ty, tx + tw, ty + th), fill=color)
            draw.text((tx, ty), label, fill="white", font=font)
        return img


class Results:
    """The output folder. results.json is saved after every photo, so a stopped run can go on."""

    def __init__(self, folder, settings):
        self.folder = folder
        self.file = folder / "results.json"
        self.data = {**settings, "photos": []}
        if self.file.exists():
            self.data = self.load(settings)
        elif any((folder / sub).exists() for sub in ("marked", "masks", "results.csv")):
            raise Stop(
                f"{folder} has files from something else. Pick another -o folder."
            )
        self.photos = {p["photo"]: p for p in self.data["photos"]}

    def load(self, settings):
        try:
            data = json.loads(self.file.read_text(encoding="utf-8"))
            old = {key: data[key] for key in settings}
            data["photos"]
        except (ValueError, KeyError, TypeError):
            raise Stop(f"{self.file} is not from recognize. Pick another -o folder.")
        if old != settings:
            raise Stop(
                f"{self.folder} holds a run with other settings: {old}\n"
                "Pick another -o folder."
            )
        return data

    def done(self, photo):
        old = self.photos.get(str(photo))
        return (
            old is not None
            and "error" not in old
            and old["modified"] == photo.stat().st_mtime
            and (self.folder / old["marked"]).exists()
        )

    def name_for(self, photo):
        """A file name for this photo's outputs that no other photo uses."""
        old = self.photos.get(str(photo), {})
        if "marked" in old:
            return Path(old["marked"]).stem
        used = {
            Path(p["marked"]).stem.lower() for p in self.data["photos"] if "marked" in p
        }
        name, n = photo.stem, 1
        while name.lower() in used:
            n += 1
            name = f"{photo.stem}-{n}"
        return name

    def add(self, record):
        old = self.photos.get(record["photo"])
        if old:
            self.data["photos"].remove(old)
            for path in files_of(old) - files_of(record):
                (self.folder / path).unlink(missing_ok=True)
        self.data["photos"].append(record)
        self.photos[record["photo"]] = record
        self.save()

    def save(self):
        for sub in ("marked", "masks"):
            (self.folder / sub).mkdir(parents=True, exist_ok=True)
        # Write next to the file, then swap: a crash never leaves half a file.
        part = self.file.with_suffix(".json.part")
        text = json.dumps(self.data, indent=1, ensure_ascii=False)
        part.write_text(text + "\n", encoding="utf-8")
        os.replace(part, self.file)

    def save_csv(self):
        path = self.folder / "results.csv"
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


def files_of(record):
    masks = {m["mask"] for m in record.get("matches", [])}
    return masks | ({record["marked"]} if "marked" in record else set())


def list_photos(paths):
    photos = []
    for path in map(Path, paths):
        if path.is_dir():
            found = sorted(
                f
                for f in path.iterdir()
                if f.suffix.lower() in PHOTO_TYPES
                and not f.name.startswith(".")
                and f.is_file()
            )
            if not found:
                raise Stop(f"No photos in {path}. Folders inside it are not searched.")
            photos += found
        elif path.is_file():
            photos.append(path)
        else:
            raise Stop(f"No such photo or folder: {path}")
    return list(dict.fromkeys(p.resolve() for p in photos))


def open_photo(path):
    with Image.open(path) as img:
        # Phones save photos sideways with a tag that says how to turn them.
        img = ImageOps.exif_transpose(img)
        if img.mode[0] in "IF":
            # 16-bit and float greyscale: convert() would turn it all white.
            values = np.asarray(img, dtype=np.float32)
            low, high = values.min(), values.max()
            values = (values - low) / max(high - low, 1e-9) * 255
            img = Image.fromarray(values.astype(np.uint8))
        return img.convert("RGB")


def mark_photo(photo, img, detector, words, threshold, results):
    name = results.name_for(photo)
    marker = Marker(img)
    matches = []
    found = detector.find(img, words, threshold)
    for n, (word, score, box, mask) in enumerate(found, 1):
        mask_path = f"masks/{name}_{n}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(results.folder / mask_path)
        label = f"{n} {word} {score:.2f}" if len(words) > 1 else f"{n}  {score:.2f}"
        marker.add(mask, box, label)
        matches.append(
            {
                "match": n,
                "word": word,
                "score": round(score, 4),
                "box": [round(v, 1) for v in box],
                "area": int(mask.sum()),
                "mask": mask_path,
            }
        )
    marked = f"marked/{name}.jpg"
    marker.picture().save(results.folder / marked, quality=92)
    return {
        "photo": str(photo),
        "modified": photo.stat().st_mtime,
        "width": img.width,
        "height": img.height,
        "marked": marked,
        "matches": matches,
    }


def run(args):
    words = list(dict.fromkeys(w.strip() for w in args.prompt))
    if "" in words:
        raise Stop("The prompt is empty.")
    photos = list_photos(args.photos)
    folder = Path(args.out)
    for sub in ("marked", "masks"):
        if any(p.parent == (folder / sub).resolve() for p in photos):
            raise Stop(
                f"Some photos are inside {folder / sub}. Pick another -o folder."
            )

    settings = {"model": args.model, "words": words, "threshold": args.threshold}
    results = Results(folder, settings)
    todo = [p for p in photos if not results.done(p)]
    if len(todo) < len(photos):
        print(f"{len(photos) - len(todo)} photos already done in {folder}")

    detector = None
    failed = total = 0
    results.save()
    try:
        for i, photo in enumerate(todo, 1):
            step = f"[{i}/{len(todo)}] {photo.name}"
            try:
                img = open_photo(photo)
            except UNREADABLE as error:
                failed += 1
                print(f"{step}: can't read it: {error}")
                results.add({"photo": str(photo), "error": str(error)})
                continue
            if detector is None:
                print("Loading SAM 3...")
                detector = Detector(args.model, args.device)
                print(f"Running on {detector.device}")
            record = mark_photo(photo, img, detector, words, args.threshold, results)
            results.add(record)
            total += len(record["matches"])
            print(f"{step}: {len(record['matches'])} found")
    finally:
        results.save_csv()

    print(f"{total} found in {len(todo) - failed} photos. Saved in {folder}")
    if failed:
        print(f"{failed} photos could not be read, see results.json")
    return 1 if failed else 0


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
    args = parser.parse_args(argv)
    try:
        return run(args)
    except Stop as stop:
        print(f"recognize: {stop}", file=sys.stderr)
        return 2
    except OSError as error:
        # A full disk, a folder we may not write to.
        print(f"recognize: {error}", file=sys.stderr)
        return 1
    except RuntimeError as error:
        if "out of memory" not in str(error):
            raise
        print(
            "recognize: not enough free GPU memory, SAM 3 needs about 4 GB. "
            "Close other programs that use the GPU, or add --device cpu.",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to go on.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
