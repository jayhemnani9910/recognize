import argparse

import torch
from PIL import Image, ImageOps
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

parser = argparse.ArgumentParser(
    description="Print SAM 3 detections for a text prompt."
)
parser.add_argument("--image", default="data/image.jpeg", help="image to segment")
parser.add_argument("--prompt", default="person", help="what to find, like dog")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"

# build model
model = build_sam3_image_model()
model.to(device)

# build processor
processor = Sam3Processor(model, device=device)

# load image
# phones save photos sideways with a tag that says how to turn them
img = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")

# set image state
state = processor.set_image(img)

# text prompt
output = processor.set_text_prompt(
    state=state,
    prompt=args.prompt,
)

masks = output["masks"]
boxes = output["boxes"]
scores = output["scores"]

print("masks:", len(masks))
print("boxes:", boxes.shape)

# one line per detection: score and box (x0, y0, x1, y1 in pixels)
for i, (score, box) in enumerate(zip(scores, boxes)):
    x0, y0, x1, y1 = (round(v) for v in box.tolist())
    print(f"{i}: score {score.item():.2f}  box ({x0}, {y0}, {x1}, {y1})")
