"""Same as run_sam3_image.py, but through Hugging Face transformers.

No sam3 submodule and no CUDA needed: it runs on CPU too, just slower.
"""

import argparse

import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

parser = argparse.ArgumentParser(
    description="Print SAM 3 detections for a text prompt."
)
parser.add_argument("--image", default="data/image.jpeg", help="image to segment")
parser.add_argument("--prompt", default="person", help="what to find, like dog")
parser.add_argument(
    "--model", default="facebook/sam3", help="HF model id or local folder"
)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"

model = Sam3Model.from_pretrained(args.model).to(device).eval()
processor = Sam3Processor.from_pretrained(args.model)

img = Image.open(args.image).convert("RGB")
inputs = processor(images=img, text=args.prompt, return_tensors="pt").to(device)

with torch.no_grad():
    outputs = model(**inputs)

# drop detections under 0.5, like the sam3 processor does
result = processor.post_process_instance_segmentation(
    outputs,
    threshold=0.5,
    mask_threshold=0.5,
    target_sizes=inputs.get("original_sizes").tolist(),
)[0]

masks = result["masks"]
boxes = result["boxes"]
scores = result["scores"]

print("device:", device)
print("masks:", len(masks))

# one line per detection: score and box (x0, y0, x1, y1 in pixels)
for i, (score, box) in enumerate(zip(scores, boxes)):
    x0, y0, x1, y1 = (round(v) for v in box.tolist())
    print(f"{i}: score {score.item():.2f}  box ({x0}, {y0}, {x1}, {y1})")
