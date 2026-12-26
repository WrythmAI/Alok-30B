"""Alok-30B Native Tool-Calling Example via Hugging Face chat_template."""
import torch
from transformers import AutoTokenizer, AutoModelForMultimodalLM

MODEL_ID = "WrythmAI/Alok-30B"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_metrics",
            "description": "Retrieve latency and throughput telemetry for a compute cluster.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cluster_id": {"type": "string", "description": "Cluster identifier, e.g. ap-south-1"},
                    "window_minutes": {"type": "integer", "description": "Lookback window in minutes"},
                },
                "required": ["cluster_id", "window_minutes"],
            },
        },
    }
]


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")
    messages = [{"role": "user", "content": "Check the last 15 minutes of telemetry for cluster ap-south-1."}]
    prompt = tokenizer.apply_chat_template(
        messages, tools=TOOLS, tokenize=False, add_generation_prompt=True, reasoning_effort="low"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.2)
    print(tokenizer.decode(outputs[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False))


if __name__ == "__main__":
    main()
