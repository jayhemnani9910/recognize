import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

parser = argparse.ArgumentParser(description="Overlay SAM 3 masks for a text prompt.")
parser.add_argument("--image", default="data/image.jpeg", help="image to segment")
parser.add_argument("--prompt", default="person", help="what to find, like dog")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"

model = build_sam3_image_model().to(device)
processor = Sam3Processor(model, device=device)

img = Image.open(args.image).convert("RGB")

state = processor.set_image(image=img)

out = processor.set_text_prompt(state=state, prompt=args.prompt)

masks = out["masks"]

# One figure pixel per image pixel, axes filling the figure, so the PNG keeps the image's size.
w, h = img.size
fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
ax = fig.add_axes((0, 0, 1, 1))
ax.imshow(img)

# Color only the masked pixels, so the photo stays visible around each mask.
colors = plt.cm.tab10.colors
for i, m in enumerate(masks):
    mask = m.squeeze().cpu().numpy()  # (H, W) bool
    overlay = np.zeros((*mask.shape, 4))
    overlay[mask] = (*colors[i % len(colors)], 0.4)
    ax.imshow(overlay)

ax.axis("off")
os.makedirs("data", exist_ok=True)
plt.savefig("data/output_masks.png", dpi=100)
print("saved -> data/output_masks.png")
