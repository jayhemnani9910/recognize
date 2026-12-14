import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

device = "cuda" if torch.cuda.is_available() else "cpu"

model = build_sam3_image_model().to(device)
processor = Sam3Processor(model)

img = Image.open("data/image.jpeg").convert("RGB")

state = processor.set_image(image=img)

out = processor.set_text_prompt(state=state, prompt="person")

masks = out["masks"]

fig, ax = plt.subplots()
ax.imshow(img)

# Color only the masked pixels, so the photo stays visible around each mask.
colors = plt.cm.tab10.colors
for i, m in enumerate(masks):
    mask = m.squeeze().cpu().numpy()  # (H, W) bool
    overlay = np.zeros((*mask.shape, 4))
    overlay[mask] = (*colors[i % len(colors)], 0.4)
    ax.imshow(overlay)

ax.axis("off")
plt.tight_layout()
plt.savefig("data/output_masks.png")
print("saved → data/output_masks.png")
