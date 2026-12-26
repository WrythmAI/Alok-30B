"""Query a local or hosted Alok-30B OpenAI-compatible endpoint (vLLM / SGLang / llama-server)."""
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="wrythm-local")


def main() -> None:
    response = client.chat.completions.create(
        model="WrythmAI/Alok-30B",
        messages=[
            {
                "role": "user",
                "content": "Explain why 2-KV-head 3:1 hybrid attention shrinks 1M-token KV cache by 15.5x.",
            }
        ],
        temperature=0.6,
        top_p=0.95,
        max_tokens=2048,
        extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
    )
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
