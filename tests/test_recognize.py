"""Run the recognize command on CPU with a fake SAM 3, so no GPU or weights are needed."""

import csv
import json
import os
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image, ImageOps

import recognize

W, H = 80, 40
PHOTO = (200, 50, 50)

# Boxes as fractions of the photo, with their raw score. The third is under the cutoff.
FOUND = [((0.1, 0.1, 0.3, 0.9), 0.6), ((0.6, 0.2, 0.9, 0.8), 0.9), ((0, 0, 1, 1), 0.3)]


class Inputs(dict):
    def to(self, device):
        return self


class FakeProcessor:
    @classmethod
    def from_pretrained(cls, name):
        return cls()

    def __call__(self, images=None, text=None, return_tensors=None):
        if images is not None:
            return Inputs(pixel_values=torch.zeros(1, 3, 8, 8))
        length = max(32, len(text.split()))
        return Inputs(input_ids=torch.zeros(1, length), word=text)


class FakeModel:
    loads = 0
    photos = 0

    @classmethod
    def from_pretrained(cls, name):
        FakeModel.loads += 1
        return cls()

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
    def denied(name):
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
