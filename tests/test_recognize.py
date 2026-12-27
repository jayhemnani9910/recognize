"""Run the recognize command on CPU with a fake SAM 3, so no GPU or weights are needed."""

import csv
import json
import os
import subprocess
import sys
import types
import unicodedata
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageCms, ImageOps

import recognize

W, H = 80, 40
PHOTO = (200, 50, 50)

# Boxes as fractions of the photo, with their raw score. The third is under the cutoff.
FOUND = [((0.1, 0.1, 0.3, 0.9), 0.6), ((0.6, 0.2, 0.9, 0.8), 0.9), ((0, 0, 1, 1), 0.3)]


class Inputs(dict):
    def to(self, device):
        return self


class FakeProcessor:
    tokenizer = "words"

    @classmethod
    def from_pretrained(cls, name, **options):
        return cls()

    def __call__(self, images=None, text=None, return_tensors=None):
        if images is not None:
            return Inputs(pixel_values=torch.zeros(1, 3, 8, 8))
        length = max(32, len(text.split()))
        return Inputs(input_ids=torch.zeros(1, length), word=text)


class FakeModel:
    loads = 0
    photos = 0
    missing = ()
    vocab_size = 5

    @classmethod
    def from_pretrained(cls, name, **options):
        FakeModel.loads += 1
        return cls(), {"missing_keys": FakeModel.missing}

    def to(self, device):
        return self

    def eval(self):
        return self

    def get_vision_features(self, pixels):
        FakeModel.photos += 1
        return "vision"

    def __call__(self, vision_embeds, input_ids, word):
        assert vision_embeds == "vision"
        found = [] if word == "nothing" else FOUND
        masks = torch.full((1, len(FOUND), 20, 40), -10.0)
        for i, ((x0, y0, x1, y1), _) in enumerate(FOUND):
            masks[0, i, int(y0 * 20) : int(y1 * 20), int(x0 * 40) : int(x1 * 40)] = 10
        return types.SimpleNamespace(
            pred_logits=torch.logit(torch.tensor([[s for _, s in FOUND]])),
            presence_logits=torch.tensor([[20.0 if found else -20.0]]),
            pred_boxes=torch.tensor([[b for b, _ in FOUND]], dtype=torch.float32),
            pred_masks=masks,
        )


@pytest.fixture(autouse=True)
def fake_sam3(monkeypatch):
    transformers = types.ModuleType("transformers")
    transformers.Sam3Model = FakeModel
    transformers.Sam3Processor = FakeProcessor
    transformers.logging = types.SimpleNamespace(set_verbosity_error=lambda: None)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(FakeModel, "loads", 0)
    monkeypatch.setattr(FakeModel, "photos", 0)


@pytest.fixture
def photos(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "photos"
    folder.mkdir()
    for name in ("a.jpg", "b.png"):
        Image.new("RGB", (W, H), PHOTO).save(folder / name)
    return folder


def run(*args):
    return recognize.main([*map(str, args), "--device", "cpu"])


def results(folder="recognize-out"):
    with open(f"{folder}/results.json", encoding="utf-8") as f:
        return json.load(f)


def by_name(data):
    return {p["photo"].replace("\\", "/").split("/")[-1]: p for p in data["photos"]}


def test_folder_gives_pictures_masks_and_data(photos, tmp_path):
    assert run(photos, "-p", "dog") == 0
    data = results()
    assert (data["words"], data["threshold"]) == (["dog"], 0.5)
    assert list(by_name(data)) == ["a.jpg", "b.png"]
    a = by_name(data)["a.jpg"]
    assert (a["width"], a["height"]) == (W, H)
    # Best score first, and nothing under the cutoff.
    assert [m["score"] for m in a["matches"]] == [0.9, 0.6]
    assert a["matches"][0]["box"] == [48, 8, 72, 32]

    out = tmp_path / "recognize-out"
    mask = np.array(Image.open(out / a["matches"][0]["mask"]))
    assert mask.shape == (H, W)
    assert set(np.unique(mask)) == {0, 255}
    assert (mask == 255).sum() == a["matches"][0]["area"]
    assert mask[20, 60] == 255 and mask[20, 40] == 0

    marked = Image.open(out / a["marked"])
    assert marked.size == (W, H)

    def off(x, y):
        return max(abs(p - q) for p, q in zip(marked.getpixel((x, y)), PHOTO))

    assert off(40, 30) < 12  # outside every mask: the photo is unchanged
    assert off(60, 24) > 30  # inside a mask: colored

    with open(out / "results.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert rows[0]["score"] == "0.9" and rows[0]["x1"] == "72.0"


def test_model_loads_once_and_reads_each_photo_once(photos):
    assert run(photos, "-p", "dog", "-p", "cat") == 0
    assert (FakeModel.loads, FakeModel.photos) == (1, 2)
    words = [m["word"] for m in by_name(results())["a.jpg"]["matches"]]
    assert words == ["dog", "dog", "cat", "cat"]


def test_threshold(photos):
    assert run(photos, "-p", "dog", "-t", "0.7") == 0
    assert len(by_name(results())["a.jpg"]["matches"]) == 1


def test_no_match_is_not_a_failure(photos):
    assert run(photos, "-p", "nothing") == 0
    assert by_name(results())["a.jpg"]["matches"] == []


def test_sideways_phone_photo_is_turned_upright(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    img = Image.new("RGB", (W, H), PHOTO)
    exif = img.getexif()
    exif[0x0112] = 6  # turn 90 degrees
    img.save("phone.jpg", exif=exif)
    assert run("phone.jpg", "-p", "dog") == 0
    record = results()["photos"][0]
    assert (record["width"], record["height"]) == (H, W)
    assert Image.open(tmp_path / "recognize-out" / record["marked"]).size == (H, W)


def test_broken_photo_does_not_stop_the_others(photos, capsys):
    (photos / "aa.jpg").write_bytes(b"not a photo")
    good = (photos / "a.jpg").read_bytes()
    (photos / "ab.jpg").write_bytes(good[: len(good) // 2])
    assert run(photos, "-p", "dog") == 1
    data = by_name(results())
    assert data["aa.jpg"]["error"] and data["ab.jpg"]["error"]
    assert len(data["a.jpg"]["matches"]) == len(data["b.png"]["matches"]) == 2
    assert "2 photos could not be read" in capsys.readouterr().out


def test_wrong_path_stops_before_the_model_loads(photos, capsys):
    assert run(photos, "nope.jpg", "-p", "dog") == 2
    assert "nope.jpg" in capsys.readouterr().err
    assert FakeModel.loads == 0


def test_second_run_only_does_new_and_changed_photos(photos, tmp_path, capsys):
    assert run(photos, "-p", "dog") == 0
    first = results()
    assert run(photos, "-p", "dog") == 0
    assert (FakeModel.loads, FakeModel.photos) == (1, 2)
    assert results() == first
    assert "2 found" not in capsys.readouterr().out.split("already done")[1]

    Image.new("RGB", (W * 2, H), PHOTO).save(photos / "a.jpg")
    Image.new("RGB", (W, H), PHOTO).save(photos / "c.jpg")
    assert run(photos, "-p", "dog") == 0
    assert FakeModel.photos == 4
    data = by_name(results())
    assert len(data) == 3
    assert data["a.jpg"]["width"] == W * 2


def test_stopped_run_goes_on(photos, monkeypatch, capsys):
    real = FakeModel.get_vision_features

    def stop_on_second(self, pixels):
        if FakeModel.photos == 1:
            raise KeyboardInterrupt
        return real(self, pixels)

    with monkeypatch.context() as m:
        m.setattr(FakeModel, "get_vision_features", stop_on_second)
        assert run(photos, "-p", "dog") == 130
    assert list(by_name(results())) == ["a.jpg"]
    assert run(photos, "-p", "dog") == 0
    assert FakeModel.photos == 2
    assert list(by_name(results())) == ["a.jpg", "b.png"]
    with open("recognize-out/results.csv", encoding="utf-8-sig", newline="") as f:
        assert len(list(csv.DictReader(f))) == 4


def test_other_settings_never_mix_into_the_same_folder(photos, capsys):
    assert run(photos, "-p", "dog") == 0
    before = results()
    assert run(photos, "-p", "cat") == 2
    assert run(photos, "-p", "dog", "-t", "0.7") == 2
    assert "other settings" in capsys.readouterr().err
    assert results() == before


def test_never_writes_over_files_it_did_not_make(photos, tmp_path):
    mine = tmp_path / "out" / "marked" / "a.jpg"
    mine.parent.mkdir(parents=True)
    mine.write_text("mine")
    assert run(photos, "-p", "dog", "-o", "out") == 2
    assert mine.read_text() == "mine"

    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "results.json").write_text("[1]")
    assert run(photos, "-p", "dog", "-o", "other") == 2
    assert (tmp_path / "other" / "results.json").read_text() == "[1]"


def test_same_file_name_twice(photos, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    Image.new("RGB", (W, H), PHOTO).save(other / "A.png")
    assert run(photos, other, "-p", "dog") == 0
    marked = [p["marked"].lower() for p in results()["photos"]]
    assert len(set(marked)) == 3


def test_marking_marked_pictures_is_refused(photos):
    assert run(photos, "-p", "dog") == 0
    assert run("recognize-out/marked", "-p", "dog") == 2


def test_too_long_prompt(photos, capsys):
    assert run(photos, "-p", "dog " * 40) == 2
    assert "too long" in capsys.readouterr().err


def test_16_bit_photo_keeps_its_contrast(tmp_path):
    ramp = np.linspace(1000, 60000, W * H).reshape(H, W).astype(np.uint16)
    Image.fromarray(ramp).save(tmp_path / "scan.png")
    pixels = np.array(recognize.open_photo(tmp_path / "scan.png"))
    assert pixels[0, 0, 0] == 0 and pixels[-1, -1, 0] == 255
    assert 120 < pixels[H // 2, 0, 0] < 135


def test_full_gpu_keeps_the_photos_done_so_far(photos, monkeypatch, capsys):
    real = FakeModel.get_vision_features

    def full_on_second(self, pixels):
        if FakeModel.photos == 1:
            raise torch.OutOfMemoryError("CUDA out of memory.")
        return real(self, pixels)

    monkeypatch.setattr(FakeModel, "get_vision_features", full_on_second)
    assert run(photos, "-p", "dog") == 1
    assert "--device cpu" in capsys.readouterr().err
    assert list(by_name(results())) == ["a.jpg"]


def test_photo_that_changed_leaves_no_old_files(photos, tmp_path):
    assert run(photos, "-p", "dog") == 0
    (photos / "a.jpg").write_bytes(b"broken now")
    assert run(photos, "-p", "dog") == 1
    out = tmp_path / "recognize-out"
    assert [f.name for f in (out / "marked").iterdir()] == ["b.jpg"]
    assert sorted(f.name for f in (out / "masks").iterdir()) == ["b_1.png", "b_2.png"]


def test_denied_model_explains_what_to_do(photos, monkeypatch, capsys):
    def denied(name, **options):
        raise OSError("You are trying to access a gated repo.")

    with monkeypatch.context() as m:
        m.setattr(FakeModel, "from_pretrained", denied)
        assert run(photos, "-p", "dog", "--model", "wrong/one") == 2
    assert "hf auth login" in capsys.readouterr().err
    # Nothing was done, so the folder is still free for other settings.
    assert run(photos, "-p", "cat") == 0
    assert results()["words"] == ["cat"]


def test_very_wide_photo_and_very_long_name(photos):
    Image.new("RGB", (66000, 4), PHOTO).save(photos / "wide.png")
    Image.new("RGB", (W, H), PHOTO).save(photos / ("é" * 123 + ".jpg"))
    assert run(photos, "-p", "dog") == 0
    data = by_name(results())
    assert len(data) == 4
    assert Image.open("recognize-out/" + data["wide.png"]["marked"]).size == (66000, 4)


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux allows such names")
def test_file_name_with_broken_letters(photos):
    good = (photos / "a.jpg").read_bytes()
    for name in (b"caf\xe9.jpg", b"caf\xe8.jpg"):
        (photos / os.fsdecode(name)).write_bytes(good)
    assert run(photos, "-p", "dog") == 0
    assert len({p["marked"] for p in results()["photos"]}) == 4
    assert run(photos, "-p", "dog") == 0
    assert FakeModel.photos == 4


def test_photo_changed_while_it_is_processed_is_done_again(photos, monkeypatch):
    real = FakeModel.get_vision_features

    def change(self, pixels):
        Image.new("RGB", (W * 3, H), PHOTO).save(photos / "a.jpg")
        return real(self, pixels)

    with monkeypatch.context() as m:
        m.setattr(FakeModel, "get_vision_features", change)
        assert run(photos / "a.jpg", "-p", "dog") == 0
    assert results()["photos"][0]["width"] == W
    assert run(photos / "a.jpg", "-p", "dog") == 0
    assert results()["photos"][0]["width"] == W * 3


def test_lost_mask_is_made_again(photos, tmp_path):
    assert run(photos, "-p", "dog") == 0
    lost = tmp_path / "recognize-out" / "masks" / "a_2.png"
    lost.unlink()
    assert run(photos, "-p", "dog") == 0
    assert lost.exists()
    assert FakeModel.photos == 3


def test_see_through_parts_are_white(tmp_path):
    img = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    img.putpixel((1, 1), (0, 0, 255, 255))
    img.save(tmp_path / "logo.png")
    seen = recognize.open_photo(tmp_path / "logo.png")
    assert seen.getpixel((0, 0)) == (255, 255, 255)
    assert seen.getpixel((1, 1)) == (0, 0, 255)


def test_skipped_files_are_named(photos, capsys):
    (photos / "clip.MOV").write_bytes(b"x")
    assert run(photos, "-p", "dog") == 0
    assert ".mov" in capsys.readouterr().out


@pytest.mark.parametrize("tag", range(1, 9))
def test_every_rotation_tag(tmp_path, tag):
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (6, 9, 3), "uint8"))
    for name in ("p.png", "p.tiff"):
        exif = Image.Exif()
        exif[0x0112] = tag
        img.save(tmp_path / name, exif=exif)
        with Image.open(tmp_path / name) as saved:
            right = np.array(ImageOps.exif_transpose(saved).convert("RGB"))
        assert np.array_equal(np.array(recognize.open_photo(tmp_path / name)), right)


def test_two_runs_into_one_folder_do_not_mix(photos, monkeypatch, capsys):
    real = FakeModel.get_vision_features
    codes = []

    def start_another(self, pixels):
        if not codes:
            codes.append(None)
            codes[0] = run(photos / "b.png", "-p", "cat")
        return real(self, pixels)

    monkeypatch.setattr(FakeModel, "get_vision_features", start_another)
    assert run(photos / "a.jpg", "-p", "dog") == 2
    assert "another run" in capsys.readouterr().err
    assert codes == [0]
    assert results()["words"] == ["cat"]
    assert list(by_name(results())) == ["b.png"]
    with open("recognize-out/results.csv", encoding="utf-8-sig", newline="") as f:
        assert {row["word"] for row in csv.DictReader(f)} == {"cat"}


def test_iphone_photo(photos):
    img = Image.new("RGB", (W, H), PHOTO)
    exif = Image.Exif()
    exif[0x0112] = 6
    img.info["exif"] = exif.tobytes()  # stored sideways, with the turn in the file
    img.save(photos / "IMG_1.HEIC", format="HEIF")
    assert run(photos, "-p", "dog") == 0
    photo = by_name(results())["IMG_1.HEIC"]
    assert (photo["width"], photo["height"]) == (H, W)
    assert len(photo["matches"]) == 2


def saved_files(folder="recognize-out"):
    out = Path(folder)
    return sorted(
        f"{sub}/{f.name}" for sub in ("marked", "masks") for f in (out / sub).iterdir()
    )


def test_stop_in_the_middle_of_a_photo_leaves_no_old_masks(photos, monkeypatch):
    real = recognize.Marker.add

    def stop_after_two(self, *args):
        real(self, *args)
        if len(self.labels) == 2:
            raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(recognize.Marker, "add", stop_after_two)
        assert run(photos / "a.jpg", "-p", "dog") == 130
    assert saved_files() == ["masks/a_1.png", "masks/a_2.png"]
    # Another word that finds nothing, and another photo.
    assert run(photos / "b.png", "-p", "nothing") == 0
    assert saved_files() == ["marked/b.jpg"]


def test_a_changed_results_file_cannot_delete_outside_the_folder(photos, tmp_path):
    assert run(photos, "-p", "dog") == 0
    file = tmp_path / "recognize-out" / "results.json"
    good = file.read_text()
    file.write_text(good.replace("masks/a_1.png", "masks/../../photos/b.png"))
    assert run(photos, "-p", "dog") == 2
    file.write_text(good.replace('"photos":', '"unfinished": "../x", "photos":', 1))
    assert run(photos, "-p", "dog") == 2
    bad = '"leftover": ["marked/../../photos/b.png"], "photos":'
    file.write_text(good.replace('"photos":', bad, 1))
    assert run(photos, "-p", "dog") == 2
    assert (photos / "b.png").exists()


def test_csv_has_the_same_as_json(photos, tmp_path):
    assert run(photos, "-p", "dog", "-p", 'red "car", big') == 0
    raw = (tmp_path / "recognize-out" / "results.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # so Excel reads the letters right
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    right = [
        {
            "photo": p["photo"],
            "match": str(m["match"]),
            "word": m["word"],
            "score": str(m["score"]),
            **{k: str(v) for k, v in zip(("x0", "y0", "x1", "y1"), m["box"])},
            "area": str(m["area"]),
            "mask": m["mask"],
        }
        for p in results()["photos"]
        for m in p["matches"]
    ]
    assert rows == right and len(rows) == 8


def test_csv_open_in_another_program(photos, monkeypatch, capsys):
    def locked(self, path):
        raise PermissionError("in use")

    with monkeypatch.context() as m:
        m.setattr(recognize.Results, "write_csv", locked)
        assert run(photos, "-p", "dog") == 1
    assert "Close it" in capsys.readouterr().out
    assert run(photos, "-p", "dog") == 0
    assert Path("recognize-out/results.csv").exists()


def test_edited_photo_and_failed_photo_are_done_again(photos):
    broken = photos / "c.jpg"
    broken.write_bytes(b"x")
    assert run(photos, "-p", "dog") == 1
    broken.write_bytes((photos / "a.jpg").read_bytes())
    os.utime(photos / "b.png", (1, 1))  # same size, other time
    assert run(photos, "-p", "dog") == 0
    assert FakeModel.photos == 4
    assert "error" not in by_name(results())["c.jpg"]


def test_drawing():
    img = Image.new("RGB", (300, 200), "white")
    marker = recognize.Marker(img)
    empty = np.zeros((200, 300), bool)
    for i in range(12):  # more matches than colors, and masks with nothing in them
        marker.add(empty, [i * 5, 100, i * 5 + 100, 150], "word")
    marker.add(empty, [200, 120, 300, 200], "")  # touches the right and bottom edges
    picture = np.array(marker.picture())
    edge = np.array(recognize.COLORS[12 % len(recognize.COLORS)])
    assert (picture[150, 299] == edge).all()
    assert (picture[199, 250] == edge).all()


def test_labels_do_not_hide_each_other():
    marker = recognize.Marker(Image.new("RGB", (300, 200), "white"))
    for word in ("car", "red car", "vehicle"):  # three words, one object
        marker.add(np.zeros((200, 300), bool), [50, 50, 200, 150], word)
    picture = np.array(marker.picture()).reshape(-1, 3)
    for color in recognize.COLORS[:3]:
        assert (picture == color).all(1).sum() > 100


def test_several_words_are_named_on_the_picture(photos, monkeypatch):
    labels = []
    real = recognize.Marker.add
    monkeypatch.setattr(
        recognize.Marker,
        "add",
        lambda self, mask, box, label: (
            labels.append(label),
            real(self, mask, box, label),
        ),
    )
    assert run(photos / "a.jpg", "-p", "dog", "-p", "cat") == 0
    assert labels == ["1 dog 0.90", "2 dog 0.60", "3 cat 0.90", "4 cat 0.60"]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["photos", "-p", " "], "empty"),
        (["empty", "-p", "dog"], "No photos"),
        (["photos", "-p", "dog", "--model", "broken"], "Can't load the model broken"),
        (["used/masks/a.png", "-p", "dog", "-o", "used"], "inside"),
        (["photos", "-p", "dog", "-o", "with-csv"], "something else"),
    ],
)
def test_wrong_commands(photos, tmp_path, monkeypatch, capsys, args, message):
    (tmp_path / "empty").mkdir()
    (tmp_path / "used" / "masks").mkdir(parents=True)
    Image.new("L", (4, 4)).save(tmp_path / "used" / "masks" / "a.png")
    (tmp_path / "with-csv").mkdir()
    (tmp_path / "with-csv" / "results.csv").write_text("mine")
    real = FakeModel.from_pretrained

    def load(name, **options):
        if name == "broken":
            raise ValueError("bad file")
        return real(name, **options)

    monkeypatch.setattr(FakeModel, "from_pretrained", load)
    assert run(*args) == 2
    assert message in capsys.readouterr().err
    assert (tmp_path / "with-csv" / "results.csv").read_text() == "mine"


def test_threshold_must_be_a_score(photos):
    with pytest.raises(SystemExit) as stop:
        run(photos, "-p", "dog", "-t", "50")
    assert stop.value.code == 2


def test_doubles_count_once(photos):
    (photos / "._a.jpg").write_bytes(b"x")  # macOS leaves these behind
    assert run(photos, photos / "a.jpg", "-p", "dog", "-p", "dog ") == 0
    assert len(results()["photos"]) == 2
    assert results()["words"] == ["dog"]


def test_output_that_cannot_be_written(photos, capsys):
    assert run(photos, "-p", "dog", "-o", photos / "a.jpg") == 1
    assert "a.jpg" in capsys.readouterr().err


def test_model_on_this_computer_needs_no_internet(photos, monkeypatch):
    asked = []
    real = FakeModel.from_pretrained

    def load(name, local_files_only=False, **options):
        asked.append(local_files_only)
        if local_files_only and len(asked) == 1:
            raise OSError("not here")
        return real(name)

    monkeypatch.setattr(FakeModel, "from_pretrained", load)
    assert run(photos, "-p", "dog") == 0
    assert asked == [True, False]


def test_not_enough_memory_on_the_cpu(photos, monkeypatch, capsys):
    def full(self, pixels):
        raise RuntimeError("DefaultCPUAllocator: can't allocate memory")

    monkeypatch.setattr(FakeModel, "get_vision_features", full)
    assert run(photos, "-p", "dog") == 1
    assert "not enough memory" in capsys.readouterr().err


def test_picks_the_gpu_if_there_is_one(monkeypatch):
    new_card = True

    def is_bf16_supported(including_emulation):
        assert not including_emulation  # that is slow
        return new_card

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", is_bf16_supported)
    for gpu, used in ((True, "cuda"), (False, "cpu")):
        monkeypatch.setattr(torch.cuda, "is_available", lambda gpu=gpu: gpu)
        detector = recognize.Detector("facebook/sam3", "auto")
        assert (detector.device, detector.half) == (used, gpu)
    new_card = False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert not recognize.Detector("facebook/sam3", "auto").half


def test_cuda_without_a_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(recognize.Stop, match="NVIDIA"):
        recognize.Detector("facebook/sam3", "cuda")


def test_label_is_written_and_the_whole_mask_is_colored():
    mask = np.zeros((200, 300), bool)
    mask[100:120, 100:130] = True
    marker = recognize.Marker(Image.new("RGB", (300, 200), "black"))
    marker.add(mask, [100, 100, 130, 120], "7")
    assert (marker.pixels.any(2) == mask).all()
    assert (np.array(marker.picture()) > 200).all(2).any()  # white text


def test_another_model_needs_another_folder(photos):
    assert run(photos, "-p", "dog") == 0
    assert run(photos, "-p", "dog", "--model", "other/model") == 2


def test_incomplete_model_is_refused(photos, monkeypatch, capsys):
    monkeypatch.setattr(FakeModel, "missing", ("text_encoder.weight",))
    assert run(photos, "-p", "dog", "--model", "half") == 2
    assert "half is not a complete SAM 3 model" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt", reason="links need extra rights on Windows")
@pytest.mark.parametrize(
    "link", ["marked", "masks", "results.csv", "results.json.part", "masks/a_1.png"]
)
def test_links_in_the_output_folder_are_refused(photos, tmp_path, link):
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "holiday.jpg").write_text("keep")
    out = tmp_path / "out"
    (out / link).parent.mkdir(parents=True)
    is_folder = link in ("marked", "masks")
    (out / link).symlink_to(mine if is_folder else mine / "holiday.jpg")
    settings = {"model": "facebook/sam3", "words": ["dog"], "threshold": 0.5}
    data = {**settings, "unfinished": "holiday", "photos": []}
    (out / "results.json").write_text(json.dumps(data))
    assert run(photos, "-p", "dog", "-o", out) == 2
    assert [f.name for f in mine.iterdir()] == ["holiday.jpg"]
    assert (mine / "holiday.jpg").read_text() == "keep"


@pytest.mark.parametrize("entry", ["1", '{"photo": "a"}', '{"marked": "marked/a.jpg"}'])
def test_damaged_results_file_is_refused(photos, tmp_path, entry):
    assert run(photos, "-p", "dog") == 0
    file = tmp_path / "recognize-out" / "results.json"
    file.write_text(file.read_text().replace('"photos": [', f'"photos": [{entry},'))
    assert run(photos, "-p", "dog") == 2


def test_only_real_photo_formats_are_opened(photos):
    (photos / "c.jpg").write_bytes(b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 9 9\n")
    assert run(photos, "-p", "dog") == 1
    assert "cannot identify" in by_name(results())["c.jpg"]["error"]


def test_big_mask_is_colored_everywhere():
    marker = recognize.Marker(Image.new("RGB", (7, 1701), "black"))
    marker.add(np.ones((1701, 7), bool), [0, 0, 7, 1701], "")
    assert (marker.pixels == marker.pixels[0, 0]).all()
    assert marker.pixels[0, 0].any()


def test_near_miss_is_shown(photos, capsys):
    assert run(photos / "a.jpg", "-p", "dog", "-t", "0.95") == 0
    assert "0 found (under the threshold: dog 0.90)" in capsys.readouterr().out
    assert run(photos / "a.jpg", "-p", "nothing", "-o", "other") == 0
    assert "under" not in capsys.readouterr().out


def test_color_profile_is_kept_only_when_it_fits(photos):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    Image.new("RGB", (W, H), PHOTO).save(photos / "p3.jpg", icc_profile=profile)
    Image.new("RGBA", (W, H), PHOTO).save(photos / "shot.png", icc_profile=profile)
    Image.new("RGB", (W, H), PHOTO).quantize().save(
        photos / "pal.png", icc_profile=profile
    )
    printing = profile[:16] + b"CMYK" + profile[20:]
    Image.new("CMYK", (W, H)).save(photos / "print.jpg", icc_profile=printing)
    assert run(photos, "-p", "dog") == 0
    marked = {
        name: Image.open("recognize-out/" + p["marked"]).info.get("icc_profile")
        for name, p in by_name(results()).items()
    }
    assert marked["p3.jpg"] == marked["shot.png"] == marked["pal.png"] == profile
    assert marked["print.jpg"] is None and marked["a.jpg"] is None


def test_near_miss_is_never_rounded_up_to_the_threshold(photos, monkeypatch, capsys):
    monkeypatch.setitem(globals(), "FOUND", [((0, 0, 1, 1), 0.4996)])
    assert run(photos / "a.jpg", "-p", "dog") == 0
    assert "(under the threshold: dog 0.49)" in capsys.readouterr().out


@pytest.mark.parametrize("hole", [-3.4e38, -9999, np.inf, np.nan])
def test_measured_data_with_holes_keeps_its_detail(tmp_path, hole):
    data = np.linspace(10, 20, 10000, dtype=np.float32).reshape(100, 100)
    data[0, 0] = hole
    Image.fromarray(data).save(tmp_path / "map.tif")
    seen = np.array(recognize.open_photo(tmp_path / "map.tif"))[..., 0]
    assert len(np.unique(seen)) > 200


def test_same_letters_stored_in_two_ways(photos, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    for file in (photos / "caf\u00e9.jpg", other / "cafe\u0301.jpg"):
        Image.new("RGB", (W, H), PHOTO).save(file)
    assert run(photos, other, "-p", "dog") == 0
    names = [unicodedata.normalize("NFC", p["marked"]) for p in results()["photos"]]
    assert len(set(names)) == 4


@pytest.mark.parametrize(
    "hole, tag", [(-9999, None), (-3.4e38, None), (-32768, "-32768")]
)
def test_measured_data_with_many_holes_keeps_its_detail(tmp_path, hole, tag):
    data = np.linspace(10, 20, 10000, dtype=np.float32).reshape(100, 100)
    data[:20] = hole
    info = {recognize.GDAL_NODATA: tag} if tag else {}
    Image.fromarray(data).save(tmp_path / "map.tif", tiffinfo=info)
    seen = np.array(recognize.open_photo(tmp_path / "map.tif"))[..., 0]
    assert len(np.unique(seen[20:])) > 200


def test_failed_photos_stay_in_the_list(photos, tmp_path):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"no photo")
    assert run(broken, "-p", "dog") == 1
    assert run(photos, "-p", "dog") == 0
    assert "error" in by_name(results())["broken.jpg"]


def test_home_folder_in_out(photos, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    assert run(photos, "-p", "dog", "-o", "~/x") == 0
    assert (tmp_path / "home" / "x" / "results.json").exists()


def test_files_of_the_user_in_the_output_folder_stay(photos, tmp_path):
    assert run(photos, "-p", "dog") == 0
    out = tmp_path / "recognize-out"
    mine = [out / f for f in ("marked/a.png", "marked/new.jpg", "masks/other_1.png")]
    for file in mine:
        file.write_text("mine")
    for name in ("a.jpg", "new.jpg", "other.jpg"):
        Image.new("RGB", (W + 2, H), PHOTO).save(photos / name)
    assert run(photos, "-p", "dog") == 0
    assert [file.read_text() for file in mine] == ["mine"] * 3
    data = by_name(results())
    assert data["a.jpg"]["marked"] == "marked/a-2.jpg"
    assert data["new.jpg"]["marked"] == "marked/new-2.jpg"
    assert data["other.jpg"]["marked"] == "marked/other-2.jpg"
    ours = {p["marked"] for p in data.values()}
    ours |= {m["mask"] for p in data.values() for m in p["matches"]}
    on_disk = {f.relative_to(out).as_posix() for f in out.glob("m*/*")}
    assert on_disk - ours == {f.relative_to(out).as_posix() for f in mine}


def test_masks_of_a_stopped_photo_go_even_with_a_gap(photos, tmp_path):
    assert run(photos, "-p", "dog") == 0
    out = tmp_path / "recognize-out"
    data = results()
    data["photos"] = [p for p in data["photos"] if not p["photo"].endswith("a.jpg")]
    (out / "results.json").write_text(json.dumps({**data, "unfinished": "a"}))
    (out / "masks" / "a_1.png").unlink()
    (photos / "a.jpg").unlink()
    assert run(photos, "-p", "dog") == 0
    assert not list(out.glob("m*/a[._]*"))


@pytest.mark.parametrize("when", ["before", "after"])
def test_stop_around_the_swap_is_a_normal_stop(photos, monkeypatch, capsys, when):
    real, count = os.replace, []

    def replace(*args):
        count.append(1)
        if len(count) == 3 and when == "before":
            raise KeyboardInterrupt
        real(*args)
        if len(count) == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", replace)
    assert run(photos, "-p", "dog") == 130
    assert "Stopped" in capsys.readouterr().err
    assert run(photos, "-p", "dog") == 0
    assert len(results()["photos"]) == 2


@pytest.mark.parametrize("hole, tag", [(-9999, None), (-32768, None), (-5, "-5")])
def test_whole_number_maps_with_holes_keep_their_detail(tmp_path, hole, tag):
    data = np.linspace(0, 300, 10000).astype(np.int32).reshape(100, 100)
    data[:20] = hole
    info = {recognize.GDAL_NODATA: tag} if tag else {}
    Image.fromarray(data).save(tmp_path / "map.tif", tiffinfo=info)
    seen = np.array(recognize.open_photo(tmp_path / "map.tif"))[..., 0]
    assert len(np.unique(seen[20:])) > 200


def test_model_that_does_not_fit_is_refused(photos, monkeypatch, capsys):
    def load(name, **options):
        raise RuntimeError("size mismatch for weight")

    monkeypatch.setattr(FakeModel, "from_pretrained", load)
    assert run(photos, "-p", "dog", "--model", "odd") == 2
    assert "Can't load the model odd: size mismatch" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such letters")
def test_prompt_with_broken_letters(photos, capsys):
    assert run(photos, "-p", "caf\udce9") == 2
    assert "can't be read" in capsys.readouterr().err


def test_each_word_is_searched_with_its_own_text(photos):
    assert run(photos / "a.jpg", "-p", "dog", "-p", "nothing") == 0
    assert {m["word"] for m in results()["photos"][0]["matches"]} == {"dog"}
    assert run(photos / "a.jpg", "-p", "nothing", "-p", "dog", "-o", "other") == 0
    assert {m["word"] for m in results("other")["photos"][0]["matches"]} == {"dog"}


def test_mask_holds_the_pixels_over_one_half(photos, monkeypatch):
    real = FakeModel.__call__

    def weak(self, **inputs):
        out = real(self, **inputs)
        out.pred_masks[:, :, :, :20] = -1.0  # 0.27 after the sigmoid
        out.pred_masks[:, :, :, 20:] = 0.3  # 0.57
        return out

    monkeypatch.setattr(FakeModel, "__call__", weak)
    assert run(photos / "a.jpg", "-p", "dog") == 0
    area = results()["photos"][0]["matches"][0]["area"]
    assert abs(area - W * H / 2) <= H


def test_crash_while_saving_leaves_the_old_file(photos, tmp_path, monkeypatch):
    assert run(photos / "a.jpg", "-p", "dog") == 0
    before = results()

    def crash(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", crash)
    assert run(photos, "-p", "dog") == 1
    assert results() == before


def test_photo_of_200_megapixels_is_allowed():
    assert Image.MAX_IMAGE_PIXELS * 2 > 200_000_000


def test_photo_changed_while_it_is_read_is_done_again(photos, monkeypatch):
    real = recognize.open_photo

    def slow(path):
        img = real(path)
        os.utime(path, (1, 1))
        return img

    monkeypatch.setattr(recognize, "open_photo", slow)
    assert run(photos / "a.jpg", "-p", "dog") == 0
    monkeypatch.setattr(recognize, "open_photo", real)
    assert run(photos / "a.jpg", "-p", "dog") == 0
    assert FakeModel.photos == 2


@pytest.mark.parametrize("place", ["from_pretrained", "get_vision_features"])
@pytest.mark.parametrize(
    "text, advice",
    [
        ("CUDA out of memory.", "--device cpu"),
        ("CUDA error: out of memory", "--device cpu"),
        ("DefaultCPUAllocator: not enough memory: you tried", "Close other programs"),
        (
            "DefaultCPUAllocator: can't allocate memory: you tried",
            "Close other programs",
        ),
    ],
)
def test_full_memory_is_explained(photos, monkeypatch, capsys, place, text, advice):
    def full(*args, **options):
        raise RuntimeError(text)

    monkeypatch.setattr(FakeModel, place, full)
    assert run(photos, "-p", "dog") == 1
    assert advice in capsys.readouterr().err


def test_stop_while_old_files_go_leaves_nothing_behind(photos, tmp_path, monkeypatch):
    assert run(photos, "-p", "dog") == 0
    out = tmp_path / "recognize-out"
    (out / "masks" / "a_9.png").write_text("mine")
    Image.new("RGB", (W + 2, H), PHOTO).save(photos / "a.jpg")
    real = Path.unlink

    def stop(self, **options):
        real(self, **options)
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "unlink", stop)
    assert run(photos, "-p", "dog") == 130
    monkeypatch.setattr(Path, "unlink", real)
    assert run(photos, "-p", "dog") == 0
    listed = {p["marked"] for p in results()["photos"]}
    listed |= {m["mask"] for p in results()["photos"] for m in p["matches"]}
    on_disk = {f.relative_to(out).as_posix() for f in out.glob("m*/*")}
    assert on_disk - listed == {"masks/a_9.png"}


def test_camera_raw_file_is_refused(photos, tmp_path):
    raw = tmp_path / "DSC_1.NEF"
    Image.new("RGB", (160, 120)).save(raw, format="TIFF")
    assert run(raw, photos, "-p", "dog") == 1
    data = by_name(results())
    assert "export it as JPG" in data["DSC_1.NEF"]["error"]
    assert "matches" in data["a.jpg"]


def test_missing_tokenizer_is_fetched_or_refused(photos, monkeypatch, capsys):
    tried = []

    class Processor(FakeProcessor):
        @classmethod
        def from_pretrained(cls, name, **options):
            tried.append(options)
            made = cls()
            here = options.get("local_files_only")
            made.tokenizer = "" if here or name == "folder" else "words"
            return made

    monkeypatch.setattr(sys.modules["transformers"], "Sam3Processor", Processor)
    assert run(photos, "-p", "dog") == 0
    assert tried == [{"local_files_only": True}, {}]
    assert run(photos, "-p", "dog", "--model", "folder", "-o", "other") == 2
    assert "tokenizer.json is missing" in capsys.readouterr().err


def test_label_fits_on_a_long_screenshot():
    marker = recognize.Marker(Image.new("RGB", (1080, 20000), "black"))
    marker.add(np.zeros((20000, 1080), bool), [0, 5000, 500, 6000], "1 red car 0.91")
    pixels = np.array(marker.picture())
    label = (pixels[4000:4999] == recognize.COLORS[0]).all(-1)
    assert label.any()
    assert not label[:, -1].any()


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such names")
def test_control_codes_in_names_stay_out_of_the_terminal(photos, capsys):
    (photos / "a.jpg").rename(photos / "bad\x1b[2K\r\x9b.jpg")
    (photos / "x.\x07odd").write_text("")
    assert run(photos, "-p", "dog") == 0
    assert run(photos / "no\x1bsuch", "-p", "dog") == 2
    shown = "".join(capsys.readouterr())
    assert "bad?[2K??.jpg" in shown and "no?such" in shown
    assert not set(shown) & set("\x1b\r\x07\x9b")


def test_star_also_names_the_output_folder(photos, monkeypatch, capsys):
    monkeypatch.chdir(photos)
    assert run(*sorted(os.listdir()), "-p", "dog") == 0
    Image.new("RGB", (W, H), PHOTO).save("new.jpg")
    assert run(*sorted(os.listdir()), "-p", "dog") == 0
    assert "No photos I can read in recognize-out" in capsys.readouterr().out
    assert len(results()["photos"]) == 3


def test_several_folders_without_photos(photos, tmp_path, capsys):
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    assert run("x", "y", "-p", "dog") == 2
    assert "any of these folders" in capsys.readouterr().err


def test_photos_on_both_sides_of_the_prompt(photos, capsys):
    assert run("photos/a.jpg", "-p", "dog", "photos/b.png") == 0
    assert list(by_name(results())) == ["a.jpg", "b.png"]
    assert run("photos", "-p", "red", "car") == 2
    assert "No such photo or folder: car" in capsys.readouterr().err


def test_star_with_the_photo_folder_as_output(photos, monkeypatch):
    monkeypatch.chdir(photos)
    for _ in range(2):
        assert run(*sorted(os.listdir()), "-p", "dog", "-o", ".") == 0
    assert list(by_name(results("."))) == ["a.jpg", "b.png"]


def test_first_run_without_internet(photos, monkeypatch, capsys):
    def load(name, **options):
        raise OSError("Can't load image processor")

    monkeypatch.setattr(FakeProcessor, "from_pretrained", load)
    assert run(photos, "-p", "dog") == 2
    assert "needs the internet" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt", reason="Windows closes pipes in its own way")
def test_closed_pipe_is_quiet(tmp_path):
    (tmp_path / "x").mkdir()
    Image.new("RGB", (W, H)).save(tmp_path / "x" / "a.jpg")
    (tmp_path / "x" / "b.jpg").write_text("broken")
    (tmp_path / "y").mkdir()
    code = "import sys, recognize; sys.exit(recognize.main(sys.argv[1:]))"
    read, write = os.pipe()
    os.close(read)
    done = subprocess.run(
        [sys.executable, "-c", code, "x", "y", "-p", "dog"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(recognize.__file__).parent)},
        stdout=write,
        stderr=subprocess.PIPE,
        check=False,
    )
    os.close(write)
    assert (done.returncode, done.stderr) == (1, b"")


def test_list_in_one_prompt_gets_a_hint(photos, capsys):
    assert run(photos, "-p", "dog, cat") == 0
    assert "give each its own -p" in capsys.readouterr().out


def test_mistyped_model_is_not_called_gated(photos, monkeypatch, capsys):
    def load(name, **options):
        raise OSError("If you are trying to access a private or gated repo, log in")

    monkeypatch.setattr(FakeProcessor, "from_pretrained", load)
    assert run(photos, "-p", "dog", "--model", "facebook/sam33") == 2
    shown = capsys.readouterr().err
    assert "Check the --model name" in shown and "Ask for access" not in shown


def test_card_too_old_for_pytorch(photos, monkeypatch, capsys):
    def old(*args):
        raise RuntimeError("CUDA error: no kernel image is available for execution")

    monkeypatch.setattr(FakeModel, "get_vision_features", old)
    assert run(photos, "-p", "dog") == 1
    assert "--device cpu" in capsys.readouterr().err


def test_many_matches_get_a_warning(photos, monkeypatch, capsys):
    monkeypatch.setitem(globals(), "FOUND", [((0, 0, 0.5, 0.5), 0.9)] * 69)
    assert run(photos / "a.jpg", "-p", "dog") == 0
    assert "a lot" not in capsys.readouterr().out
    monkeypatch.setitem(globals(), "FOUND", [((0, 0, 0.5, 0.5), 0.9)] * 70)
    assert run(photos / "a.jpg", "-p", "dog", "-o", "other") == 0
    assert "70 is a lot of dog for one photo" in capsys.readouterr().out


def test_replaced_and_moved_photos_are_mentioned(photos, tmp_path, capsys):
    assert run(photos, "-p", "dog") == 0
    assert run(photos, "-p", "dog") == 0
    assert "since the last run" not in capsys.readouterr().out
    Image.new("RGB", (W + 9, H), PHOTO).save(photos / "a.jpg")
    assert run(photos, "-p", "dog") == 0
    assert "1 photos changed since the last run" in capsys.readouterr().out
    photos.rename(tmp_path / "moved")
    assert run("moved", "-p", "dog") == 0
    assert "2 photos were moved or deleted" in capsys.readouterr().out


@pytest.mark.parametrize("error, code", [(KeyboardInterrupt, 130), (OSError, 2)])
def test_old_results_stay_until_the_model_is_loaded(photos, monkeypatch, error, code):
    assert run(photos, "-p", "dog") == 0
    before = results()
    Image.new("RGB", (W + 9, H), PHOTO).save(photos / "a.jpg")

    def load(name, **options):
        raise error

    monkeypatch.setattr(FakeProcessor, "from_pretrained", load)
    assert run(photos, "-p", "dog") == code
    assert results() == before
    for photo in before["photos"]:
        assert all(Path("recognize-out", f).exists() for f in recognize.files_of(photo))
