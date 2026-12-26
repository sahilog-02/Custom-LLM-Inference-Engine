import traceback

from fast_llm import FastLLM

CONTEXT_LENGTH = 4096
MAX_NEW_TOKENS = 512


def trim_history(model, history):
    """Drop the oldest exchanges until a full reply fits."""
    while len(history) > 1 and len(model.encode(history, chat=True)) > CONTEXT_LENGTH - MAX_NEW_TOKENS:
        del history[:2]


def main():
    try:
        model = FastLLM(context_length=CONTEXT_LENGTH)
    except Exception:
        print("\nFastLM failed while loading:\n")
        traceback.print_exc()
        return

    print("\nFastLM ready. Type a prompt, or type /exit to quit.\n")
    history = []

    while True:
        try:
            prompt = input("Prompt: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt:
            continue
        if prompt.lower() in {"/exit", "exit", "quit"}:
            break

        history.append({"role": "user", "content": prompt})
        trim_history(model, history)
        reply = ""
        print("FastLM: ", end="", flush=True)
        try:
            for token in model.generate(history, max_new_tokens=MAX_NEW_TOKENS, temperature=0.7,
                                        top_k=40, chat=True):
                reply += token
                print(token, end="", flush=True)
        except ValueError as e:  # prompt too long
            print(e, end="")
            history.pop()
        else:
            history.append({"role": "assistant", "content": reply})
        print("\n")


if __name__ == "__main__":
    main()
