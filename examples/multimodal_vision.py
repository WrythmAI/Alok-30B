"""Wrythm AI :: Alok-30B v2.0 Multimodal Image & Video Inference (1.8B ViT-G/14)."""
import argparse
import base64
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL_ID = "WrythmAI/Alok-30B"
EOS_IDS = [200001, 200008]


def run_local(media_path: Path, is_video: bool, prompt: str, effort: str, max_tokens: int) -> None:
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    ).eval()

    content = (
        [{"type": "video", "path": str(media_path)}, {"type": "text", "text": prompt}]
        if is_video
        else [{"type": "image", "image": Image.open(media_path).convert("RGB")}, {"type": "text", "text": prompt}]
    )
    inputs = proc.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        reasoning_effort=effort,
    ).to(model.device)
    pl = inputs["input_ids"].shape[1]

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
            repetition_penalty=1.0,
            eos_token_id=EOS_IDS,
        )
    print(proc.decode(out[0, pl:], skip_special_tokens=True).strip())


def run_server(media_path: Path, prompt: str, effort: str, base_url: str, max_tokens: int) -> None:
    from openai import OpenAI

    mime = "image/png" if media_path.suffix.lower() == ".png" else "image/jpeg"
    uri = f"data:{mime};base64," + base64.b64encode(media_path.read_bytes()).decode("ascii")
    client = OpenAI(base_url=base_url, api_key="EMPTY")
    resp = client.chat.completions.create(
        model="Alok-30B",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": uri}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        temperature=1.0,
        top_p=0.95,
        max_tokens=max_tokens,
        extra_body={"top_k": 64, "repeat_penalty": 1.0, "chat_template_kwargs": {"reasoning_effort": effort}},
    )
    print(resp.choices[0].message.content)


def main() -> None:
    ap = argparse.ArgumentParser(description="Alok-30B v2.0 Image & Video Multimodal Example.")
    ap.add_argument("media", type=Path, help="Path to image (.png/.jpg) or video (.mp4/.webm)")
    ap.add_argument("--prompt", default="Describe the visual details accurately and extract any chart values or text.")
    ap.add_argument("--effort", choices=["off", "low", "medium", "high"], default="medium")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--server-url", default=None, help="Optional OpenAI-compatible llama-server/vLLM base URL")
    args = ap.parse_args()

    is_video = args.media.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm", ".avi"}
    if args.server_url and not is_video:
        run_server(args.media, args.prompt, args.effort, args.server_url, args.max_tokens)
    else:
        run_local(args.media, is_video, args.prompt, args.effort, args.max_tokens)


if __name__ == "__main__":
    main()
