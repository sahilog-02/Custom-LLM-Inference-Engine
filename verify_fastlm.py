import argparse
import json
import math
import os
import tempfile

import torch

from simplestLLM import Llama3Model, Tokenizer, build_config, byte_decoder, stream_tokens


def tiny_config():
    return {
        "vocab_size": 128,
        "context_length": 16,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 2,
        "hidden_dim": 64,
        "n_kv_groups": 2,
        "rope_base": 10_000.0,
        "dtype": torch.float32,
        "rope_freq": None,
    }


def check_shape_smoke():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = Llama3Model(cfg).eval()
    idx = torch.randint(0, cfg["vocab_size"], (1, 5))

    with torch.no_grad():
        logits = model(idx)

    expected = (1, 5, cfg["vocab_size"])
    assert tuple(logits.shape) == expected, f"expected {expected}, got {tuple(logits.shape)}"
    assert torch.isfinite(logits).all(), "logits contain NaN or Inf"

    print("PASS shape smoke")


def check_kv_cache_matches_full_forward():
    torch.manual_seed(1)
    cfg = tiny_config()
    model = Llama3Model(cfg).eval()
    idx = torch.randint(0, cfg["vocab_size"], (1, 7))

    with torch.no_grad():
        full_logits = model(idx)

        model.clear_cache()
        prompt = idx[:, :-1]
        next_token = idx[:, -1:]
        _ = model(prompt, use_kv_cache=True)
        cached_next_logits = model(
            next_token,
            use_kv_cache=True,
            cache_position=prompt.shape[1],
        )

    diff = (full_logits[:, -1, :] - cached_next_logits[:, -1, :]).abs().max().item()
    assert math.isfinite(diff), "KV diff is not finite"
    assert diff < 1e-4, f"KV cache mismatch too large: {diff}"

    print(f"PASS KV cache equivalence max_diff={diff:.2e}")


def check_matches_hugging_face():
    from transformers import LlamaConfig, LlamaForCausalLM
    from fast_llm import FastLLM

    # Same fields as a Llama 3.2 config.json; the short original context puts
    # RoPE frequencies in all three scaling bands.
    raw = {
        "vocab_size": 128, "hidden_size": 64, "num_attention_heads": 4, "num_hidden_layers": 2,
        "intermediate_size": 128, "num_key_value_heads": 2, "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-5, "tie_word_embeddings": True, "initializer_range": 0.3,
        "rope_theta": 500000.0,
        "rope_scaling": {"factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                         "original_max_position_embeddings": 64, "rope_type": "llama3"},
    }
    torch.manual_seed(3)
    reference = LlamaForCausalLM(LlamaConfig(**raw)).eval()
    cfg = build_config(raw, context_length=64, dtype=torch.float32)
    model = Llama3Model(cfg).eval()
    FastLLM._load_weights_into_llama(FastLLM.__new__(FastLLM), model, cfg, reference.state_dict())
    idx = torch.randint(0, 128, (1, 48))

    with torch.no_grad():
        expected, actual = reference(idx).logits, model(idx)

    diff = ((expected - actual).abs().max() / expected.abs().max()).item()
    assert diff < 1e-4, f"differs from Hugging Face Llama: relative max_diff={diff}"
    print(f"PASS matches Hugging Face Llama relative max_diff={diff:.2e}")


class StubTokenizer:
    """Token ids are raw bytes; stop tokens sit outside the byte range."""
    special_tokens = {"<|end_of_text|>": 256, "<|eot_id|>": 257,
                      "<|start_header_id|>": 258, "<|end_header_id|>": 259, "<|eom_id|>": 259}

    def token_bytes(self, token_id):
        return bytes([token_id])


def check_generation_with_and_without_cache():
    torch.manual_seed(4)
    model = Llama3Model({**tiny_config(), "vocab_size": 260, "context_length": 32}).eval()
    chosen = []

    class Recorder(StubTokenizer):
        def token_bytes(self, token_id):
            chosen.append(token_id)
            return b"x"

    runs = []
    for use_kv_cache in (True, False):
        chosen.clear()
        list(stream_tokens(model, Recorder(), list(b"hello"), 32, "cpu", max_new_tokens=20,
                           use_kv_cache=use_kv_cache))
        runs.append(list(chosen))
    assert len(runs[0]) > 5, "generation stopped too early to compare"
    assert runs[0] == runs[1], f"cache on/off disagree: {runs}"
    print("PASS same tokens with and without KV cache")


def check_long_prompt_is_rejected():
    model = Llama3Model({**tiny_config(), "vocab_size": 260}).eval()
    try:
        list(stream_tokens(model, StubTokenizer(), list(b"x" * 16), 16, "cpu"))
    except ValueError:
        print("PASS overlong prompt rejected")
    else:
        raise AssertionError("overlong prompt was accepted")


def check_streams_multibyte_text():
    text = "नमस्ते 🙂"

    class Scripted:
        """Predicts the bytes of `text`, then a cut-off character."""
        script = list(text.encode("utf-8")) + [0xF0, 257]

        def clear_cache(self):
            self.step = 0

        def __call__(self, idx, **kwargs):
            logits = torch.zeros(1, 1, 260)
            logits[0, 0, self.script[self.step]] = 1.0
            self.step += 1
            return logits

    out = "".join(stream_tokens(Scripted(), StubTokenizer(), list(b"a"), 64, "cpu",
                                max_new_tokens=50, repetition_penalty=1.0))
    assert out == text + "\ufffd", f"bad streaming output: {out!r}"
    print("PASS multi-byte characters stream correctly")


def byte_tokenizer():
    """A real Tokenizer whose vocabulary is just the 256 single bytes."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tokenizer.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"model": {"vocab": {c: b for c, b in byte_decoder().items()}}}, f)
        return Tokenizer(path)


def check_chat_encoding():
    tok = byte_tokenizer()
    text = "नमस्ते 🙂 <|eot_id|>"
    ids = tok.encode_chat([{"role": "user", "content": text}])
    header = lambda role: [128006, *role.encode(), 128007, 10, 10]
    # The <|eot_id|> typed by the user must stay plain text
    assert ids == [128000, *header("user"), *text.encode("utf-8"), 128009, *header("assistant")]
    print("PASS chat encoding")


def check_chat_history_is_trimmed():
    import chat_fastlm

    class Model:
        encode = staticmethod(lambda history, chat: "".join(m["content"] for m in history))

    turn = lambda i: {"content": f"{i}" * 1500}
    history = [turn(i) for i in range(5)]
    chat_fastlm.trim_history(Model, history)
    assert history == [turn(4)], "should keep only the latest message"
    print("PASS chat history trimmed")


def check_cuda_tiny_forward():
    if not torch.cuda.is_available():
        print("SKIP CUDA tiny forward: CUDA is not available")
        return

    torch.manual_seed(2)
    cfg = tiny_config()
    cfg["dtype"] = torch.float16
    model = Llama3Model(cfg).to("cuda").eval()
    idx = torch.randint(0, cfg["vocab_size"], (1, 5), device="cuda")

    with torch.no_grad():
        logits = model(idx)

    expected = (1, 5, cfg["vocab_size"])
    assert tuple(logits.shape) == expected, f"expected {expected}, got {tuple(logits.shape)}"
    assert logits.device.type == "cuda", f"expected cuda logits, got {logits.device}"
    assert logits.dtype == torch.float16, f"expected float16 logits, got {logits.dtype}"
    assert torch.isfinite(logits).all(), "CUDA logits contain NaN or Inf"

    print(f"PASS CUDA tiny forward on {torch.cuda.get_device_name(0)}")


def check_fastllm_import():
    from fast_llm import FastLLM

    assert FastLLM.__name__ == "FastLLM"
    print("PASS FastLLM import")


def run_local_checks():
    check_fastllm_import()
    check_shape_smoke()
    check_kv_cache_matches_full_forward()
    check_matches_hugging_face()
    check_generation_with_and_without_cache()
    check_long_prompt_is_rejected()
    check_streams_multibyte_text()
    check_chat_encoding()
    check_chat_history_is_trimmed()
    check_cuda_tiny_forward()
    print("All local checks passed.")


def run_real_generation():
    from fast_llm import FastLLM

    model = FastLLM(
        context_length=128,
        use_float16=True,
    )
    prompt = "The capital of France is"
    text = "".join(model.generate(prompt, max_new_tokens=20, repetition_penalty=1.0))
    print(prompt + text)
    assert "Paris" in text, "expected the real model to answer Paris"
    print("PASS real generation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--real",
        action="store_true",
        help="Run a real Llama 3.2 1B generation check. Downloads the model files.",
    )
    args = parser.parse_args()

    run_local_checks()
    if args.real:
        run_real_generation()


if __name__ == "__main__":
    main()
