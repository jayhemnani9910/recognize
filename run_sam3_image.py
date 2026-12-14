import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

device = "cuda" if torch.cuda.is_available() else "cpu"

# build model
model = build_sam3_image_model()
model.to(device)

# build processor
processor = Sam3Processor(model, device=device)

# load image
img = Image.open("data/image.jpeg").convert("RGB")

# set image state
state = processor.set_image(img)

# text prompt
output = processor.set_text_prompt(
    state=state,
    prompt="person",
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
