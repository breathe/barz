"""Local CPU reference for sam3_check. Run with MODEL_DIR coffee.png OUT.safetensors.

Meta facebook/sam3 at 3c879f39826c281e95690f02c7821c4de09afae7 (SAM License,
https://huggingface.co/facebook/sam3/blob/main/LICENSE). Keep the gated checkpoint
and derived outputs local. Use the CC0 coffee image credited in vision_images.py.
Reference code: Hugging Face transformers 5.22.1 (Apache-2.0), Sam3Model and
CLIPTokenizer. Resize explicitly to match barz's bilinear input convention.
"""

import sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import CLIPTokenizer, Sam3Model

directory, image, output = sys.argv[1:]
tokenizer = CLIPTokenizer.from_pretrained(directory, local_files_only=True)
model = Sam3Model.from_pretrained(directory, local_files_only=True, dtype=torch.float32).eval()
rgb = torch.from_numpy(np.array(Image.open(image).convert("RGB"))).permute(2, 0, 1)
pixels = torch.nn.functional.interpolate(
    rgb[None].float(), size=(1008, 1008), mode="bilinear", align_corners=False
)
reference = {}
with torch.inference_mode():
    vision = model.get_vision_features(pixel_values=(pixels / 255 - 0.5) / 0.5)
    for i, prompt in enumerate(("coffee cup", "saucer", "chandelier")):
        tokens = tokenizer(prompt, padding="max_length", max_length=32, truncation=True, return_tensors="pt")
        ids = tokens["input_ids"]
        result = model(vision_embeds=vision, input_ids=ids, attention_mask=tokens["attention_mask"])
        reference[f"p{i}_input_ids"] = ids[0].int()
        for name in ("pred_logits", "presence_logits", "pred_boxes", "pred_masks", "semantic_seg"):
            reference[f"p{i}_{name}"] = getattr(result, name).flatten().contiguous()
save_file(reference, output)
