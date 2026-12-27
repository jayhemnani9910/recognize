"""Run the detector through the real transformers SAM 3 class, shrunk and with random weights.

The matches mean nothing. This fails when a transformers release changes what we rely on.
"""

import pytest
import torch
from PIL import Image

import recognize

transformers = pytest.importorskip("transformers")


def small_model():
    small = {"hidden_size": 32, "intermediate_size": 32, "num_attention_heads": 2}
    layers = {**small, "num_layers": 1}
    config = transformers.Sam3Config(
        vision_config={
            "backbone_config": {
                "model_type": "sam3_vit_model",
                **small,
                "num_hidden_layers": 1,
                "global_attn_indexes": [0],
                "image_size": 224,
            },
            "fpn_hidden_size": 32,
            "backbone_feature_sizes": [[64, 64], [32, 32], [16, 16]],
        },
        text_config={**small, "num_hidden_layers": 1, "projection_dim": 32},
        geometry_encoder_config=layers,
        detr_encoder_config=layers,
        detr_decoder_config={**layers, "num_queries": 5},
        mask_decoder_config={"hidden_size": 32, "num_attention_heads": 2},
    )
    return transformers.Sam3Model(config).eval()


class Processor:
    def __call__(self, images=None, text=None, return_tensors=None):
        if images is not None:
            pixels = torch.rand(1, 3, 224, 224) * 2 - 1
            return transformers.BatchFeature({"pixel_values": pixels})
        ids = torch.full((1, 32), 49407)
        mask = torch.zeros(1, 32, dtype=torch.long)
        ids[0, :3] = torch.tensor([49406, 2533, 49407])
        mask[0, :3] = 1
        return transformers.BatchFeature({"input_ids": ids, "attention_mask": mask})


def test_detector_with_the_real_class():
    detector = recognize.Detector.__new__(recognize.Detector)
    detector.torch, detector.device, detector.half = torch, "cpu", False
    detector.model, detector.processor = small_model(), Processor()
    found = list(detector.find(Image.new("RGB", (60, 30)), ["a", "b"], 0))
    assert [word for word, *_ in found] == ["a"] * 5 + ["b"] * 5
    for _, score, (x0, y0, x1, y1), mask in found:
        assert 0 < score <= 1
        assert 0 <= x0 <= x1 <= 60 and 0 <= y0 <= y1 <= 30
        assert mask.shape == (30, 60) and mask.dtype == bool
