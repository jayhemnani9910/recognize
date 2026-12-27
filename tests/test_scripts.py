"""Run both scripts on CPU against a fake sam3, so no GPU or weights are needed."""

import runpy
import sys
import types
from pathlib import Path

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
W, H = 40, 20
PHOTO = (200, 50, 50)

# Two people: left box and right box.
BOXES = [(2, 2, 12, 18), (25, 4, 35, 16)]


class FakeModel:
    def to(self, device):
        return self


class FakeProcessor:
    def __init__(self, model, *args, **kwargs):
        pass

    def set_image(self, image):
        return {"size": image.size}

    def set_text_prompt(self, prompt, state):
        w, h = state["size"]
        masks = torch.zeros(len(BOXES), 1, h, w, dtype=torch.bool)
        for i, (x0, y0, x1, y1) in enumerate(BOXES):
            masks[i, 0, y0:y1, x0:x1] = True
        boxes = torch.tensor(BOXES, dtype=torch.float32)
        scores = torch.tensor([0.9, 0.8])
        return {"masks": masks, "boxes": boxes, "scores": scores}


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    builder = types.ModuleType("sam3.model_builder")
    builder.build_sam3_image_model = lambda *a, **k: FakeModel()
    processor = types.ModuleType("sam3.model.sam3_image_processor")
    processor.Sam3Processor = FakeProcessor
    for name, mod in {
        "sam3": types.ModuleType("sam3"),
        "sam3.model": types.ModuleType("sam3.model"),
        "sam3.model_builder": builder,
        "sam3.model.sam3_image_processor": processor,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    (tmp_path / "data").mkdir()
    Image.new("RGB", (W, H), PHOTO).save(tmp_path / "data" / "image.jpeg", quality=100)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    return tmp_path


def run(script, *args):
    sys.argv = [script, *args]
    runpy.run_path(str(ROOT / script), run_name="__main__")


def test_run_prints_counts(workdir, capsys):
    run("run_sam3_image.py")
    out = capsys.readouterr().out
    assert "masks: 2" in out
    assert "boxes: torch.Size([2, 4])" in out
    assert "0: score 0.90  box (2, 2, 12, 18)" in out
    assert "1: score 0.80  box (25, 4, 35, 16)" in out


def test_run_takes_image_and_prompt(workdir, capsys, monkeypatch):
    prompts = []
    real = FakeProcessor.set_text_prompt

    def spy(self, prompt, state):
        prompts.append(prompt)
        return real(self, prompt, state)

    monkeypatch.setattr(FakeProcessor, "set_text_prompt", spy)
    other = workdir / "other.png"
    Image.new("RGB", (W, H), PHOTO).save(other)
    run("run_sam3_image.py", "--image", str(other), "--prompt", "dog")
    assert prompts == ["dog"]
    assert "masks: 2" in capsys.readouterr().out


def test_viz_colors_only_the_masks(workdir):
    pytest.importorskip("matplotlib").use("Agg")
    run("viz_sam3_image.py")

    out = Image.open(workdir / "data" / "output_masks.png").convert("RGB")
    assert out.size == (W, H)

    def close(a, b):
        return all(abs(x - y) <= 6 for x, y in zip(a, b))

    # Outside every mask the photo shows through unchanged.
    assert close(out.getpixel((20, 10)), PHOTO)
    # Inside a mask the color changes.
    assert not close(out.getpixel((7, 10)), PHOTO)
    assert not close(out.getpixel((30, 10)), PHOTO)


def test_viz_makes_the_output_folder(workdir):
    pytest.importorskip("matplotlib").use("Agg")
    image = workdir / "elsewhere.jpeg"
    (workdir / "data" / "image.jpeg").rename(image)
    (workdir / "data").rmdir()
    run("viz_sam3_image.py", "--image", str(image))
    assert (workdir / "data" / "output_masks.png").exists()


class FakeHFModel(FakeModel):
    def eval(self):
        return self

    def __call__(self, **inputs):
        return inputs


class FakeInputs(dict):
    def to(self, device):
        return self


class FakeHFProcessor:
    def __call__(self, images, text, return_tensors):
        return FakeInputs(size=images.size, original_sizes=torch.tensor([[H, W]]))

    def post_process_instance_segmentation(self, outputs, **kwargs):
        out = FakeProcessor(None).set_text_prompt("", outputs)
        return [out]


def test_transformers_prints_detections(tmp_path, monkeypatch, capsys):
    fake = types.ModuleType("transformers")
    fake.Sam3Model = types.SimpleNamespace(from_pretrained=lambda name: FakeHFModel())
    fake.Sam3Processor = types.SimpleNamespace(
        from_pretrained=lambda name: FakeHFProcessor()
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)
    image = tmp_path / "image.jpeg"
    Image.new("RGB", (W, H), PHOTO).save(image)
    monkeypatch.setattr(
        sys, "argv", ["run_sam3_transformers.py", "--image", str(image)]
    )

    run("run_sam3_transformers.py")
    out = capsys.readouterr().out
    assert "masks: 2" in out
    assert "0: score 0.90  box (2, 2, 12, 18)" in out
