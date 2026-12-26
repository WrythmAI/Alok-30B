"""Alok-30B Native 1.8B ViT-G/14 Multimodal Vision Quickstart."""
import argparse
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "WrythmAI/Alok-30B"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Alok-30B vision inference on an image.")
    parser.add_argument("--image", required=True, help="Path to PNG/JPG document, chart, or desktop screenshot")
    parser.add_argument("--prompt", default="Read the table and footnotes carefully and extract the exact totals.")
    parser.add_argument("--effort", choices=["off", "low", "medium", "high"], default="low")
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")
    image = Image.open(args.image).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": args.prompt}]}]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, reasoning_effort=args.effort
    )
    inputs = processor(text=prompt, images=[image], return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
    print(processor.decode(outputs[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
