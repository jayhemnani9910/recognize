import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

parser = argparse.ArgumentParser(description="Overlay SAM 3 masks for a text prompt.")
parser.add_argument("--image", default="data/image.jpeg", help="image to segment")
parser.add_argument("--prompt", default="person", help="what to find, like dog")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"

model = build_sam3_image_model().to(device)
processor = Sam3Processor(model, device=device)

# phones save photos sideways with a tag that says how to turn them
img = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")

state = processor.set_image(image=img)

out = processor.set_text_prompt(state=state, prompt=args.prompt)

masks = out["masks"]
boxes = out["boxes"]
scores = out["scores"]

# One figure pixel per image pixel, axes filling the figure, so the PNG keeps the image's size.
w, h = img.size
fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
ax = fig.add_axes((0, 0, 1, 1))
pixels = np.array(img)

# Color only the masked pixels, so the photo stays visible around each mask.
# Each mask gets its box and score in the same color.
colors = plt.cm.tab10.colors
for i, (m, box, score) in enumerate(zip(masks, boxes, scores)):
    color = colors[i % len(colors)]
    mask = m.squeeze().cpu().numpy()  # (H, W) bool
    pixels[mask] = pixels[mask] * 0.6 + np.array(color) * 255 * 0.4

    x0, y0, x1, y1 = box.tolist()
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color=color))
    ax.text(
        x0,
        y0,
        f"{score.item():.2f}",
        color="white",
        fontsize=8,
        va="bottom",
        bbox={"facecolor": color, "edgecolor": "none", "pad": 1},
    )

ax.imshow(pixels)
ax.axis("off")
os.makedirs("data", exist_ok=True)
plt.savefig("data/output_masks.png", dpi=100)
print("saved -> data/output_masks.png")
