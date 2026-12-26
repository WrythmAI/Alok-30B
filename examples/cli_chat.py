"""Interactive streaming terminal chat client for a running Alok-30B OpenAI-compatible server."""
import argparse
from openai import OpenAI


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive streaming CLI for Alok-30B.")
    parser.add_argument("--base-url", default="http://localhost:8080/v1")
    parser.add_argument("--effort", choices=["off", "low", "medium", "high"], default="low")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="wrythm-local")
    history = []
    print(f"Alok-30B CLI connected to {args.base_url} (reasoning_effort={args.effort}). Type 'exit' to quit.\n")
    while True:
        try:
            user_msg = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_msg or user_msg.lower() in {"exit", "quit"}:
            break
        history.append({"role": "user", "content": user_msg})
        stream = client.chat.completions.create(
            model="WrythmAI/Alok-30B",
            messages=history,
            temperature=0.6,
            top_p=0.95,
            stream=True,
            extra_body={"chat_template_kwargs": {"reasoning_effort": args.effort}},
        )
        print("Alok > ", end="", flush=True)
        chunks = []
        for ev in stream:
            delta = ev.choices[0].delta.content or ""
            if delta:
                print(delta, end="", flush=True)
                chunks.append(delta)
        print("\n")
        history.append({"role": "assistant", "content": "".join(chunks)})


if __name__ == "__main__":
    main()
