# FastLM

**A small Llama 3.2 inference engine in plain PyTorch.**

No `transformers.AutoModel` and no `llama.cpp`: grouped-query attention, rotary embeddings, SwiGLU, and the KV cache are written out as readable PyTorch modules, and checked against Hugging Face's Llama implementation. Tokenization uses `tiktoken`, and normalization uses PyTorch's `nn.RMSNorm`. On top of the model sits a lightweight runtime that loads official Meta weights, streams tokens, and keeps the model in memory for fast warm restarts.

---

## Highlights

- **Readable** — the Llama 3.2 architecture in plain PyTorch modules ([simplestLLM.py](simplestLLM.py)).
- **Tested against a reference** — logits match Hugging Face's `LlamaForCausalLM` on a small random-weight model ([verify_fastlm.py](verify_fastlm.py)), and on the real 1B weights in a one-off 362-token check (relative max difference `5.1e-7`, fp32 on CPU).
- **Runs on consumer hardware** — **~23 tokens/sec** with a **437 ms** time-to-first-token on a 4 GB laptop GPU, using 2.64 GB of its memory.
- **Instant warm start** — in-memory model caching cuts repeat startup within a process from **6 s → <1 ms**.
- **Real Meta weights** — loads official `Llama-3.2-1B/3B-Instruct` safetensors, including sharded 3B checkpoints.
- **Hardware-aware** — auto-selects CUDA → Apple MPS → CPU, with fp16 mixed precision for ~50% memory savings.

---

## Benchmarks

Median of three runs on an **NVIDIA RTX 3050 Ti Laptop GPU (4 GB)** in the laptop's Silent power mode: `Llama-3.2-1B-Instruct`, fp16, greedy decode, 200 tokens, PyTorch 2.14.1 (CUDA 12.6).

| Metric | Value |
| --- | --- |
| Parameters | 1.24 B (1,235,814,400) |
| Transformer layers | 16 |
| Decode throughput | **23.4 tok/s** |
| Time to first token | **437 ms** |
| Cold load (download cached on disk) | 6.2 s |
| Warm load (in-memory cache) | **< 1 ms** |
| Peak GPU memory (fp16) | 2.64 GB |

Reproduce with:

```bash
python benchmark.py
```

---

## Install

```bash
pip install -r requirements.txt
```

The default PyTorch package for Windows is CPU-only. For an NVIDIA GPU, first install the CUDA build using the command from [pytorch.org](https://pytorch.org/get-started/locally/).

Weights (about 2.5 GB for 1B) download automatically on first run into the project folder. There are two sources:

- **Meta's official repo (default).** Request access on the [model page](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), then run `hf auth login` once.
- **A public copy, no login.** Set `FASTLM_MODEL` to use [Unsloth's upload](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct). The same Llama 3.2 license applies.

```bash
export FASTLM_MODEL=unsloth/Llama-3.2-1B-Instruct      # macOS / Linux
$env:FASTLM_MODEL = "unsloth/Llama-3.2-1B-Instruct"    # Windows PowerShell
```

---

## Quick start

### Chat REPL

```bash
python chat_fastlm.py
```

```
FastLM ready. Type a prompt, or type /exit to quit.

Prompt: Hello Llama, how are you?
FastLM: I'm doing well, thanks for asking! ...
```

The chat remembers the conversation and drops the oldest messages when the context window fills up.

### Python API

```python
from fast_llm import FastLLM

# First call loads + caches the model; every later call in the same
# process is instant.
model = FastLLM()

prompt = "Explain how a transformer works."
print(prompt, end="")

for token in model.generate(
    prompt,
    max_new_tokens=200,
    temperature=0.7,
    top_k=40,
    repetition_penalty=1.1,
    use_kv_cache=True,
    chat=True,          # wrap prompt in the Llama 3 chat template
):
    print(token, end="", flush=True)
```

With `chat=True`, `prompt` can also be a list of `{"role": ..., "content": ...}` messages.

`generate()` is a streaming generator — it yields decoded token strings one at a time and stops on any end-of-turn special token. A string is empty while a multi-byte character such as an emoji is still incomplete. A prompt that doesn't fit in `context_length` raises `ValueError`.

---

## Architecture

The Llama 3.2 decoder stack:

| Component | Implementation |
| --- | --- |
| Attention | Grouped-Query Attention (GQA) with a built-in KV cache |
| Positional encoding | Rotary Position Embeddings (RoPE) with Llama 3.2 frequency scaling/smoothing |
| Feed-forward | SwiGLU (`silu(gate) * up → down`) |
| Normalization | `nn.RMSNorm` (pre-norm), with weight tying on the output head |
| Tokenizer | tiktoken BPE built from the model's `tokenizer.json` + Llama 3 special tokens |
| Precision | fp16 on GPU, fp32 on CPU |

Inference uses the standard two-phase loop: a **prefill** pass over the full prompt, then single-token **decode** steps that read and append to the KV cache. RoPE tables are computed once at startup, and the causal mask is built per forward pass at the size it needs.

### Project layout

```
fastLM/
├── simplestLLM.py        # The model: GQA, RoPE, SwiGLU, RMSNorm, tokenizer, KV cache
├── fast_llm.py           # FastLLM runtime: weight loading, in-memory cache, streaming, chat
├── chat_fastlm.py        # Interactive chat REPL
├── verify_fastlm.py      # Correctness suite (Hugging Face comparison, KV cache, streaming, chat, CUDA)
├── benchmark.py          # Performance benchmark
└── requirements.txt
```

---

## Verifying correctness

```bash
python verify_fastlm.py            # fast local checks, no model download
python verify_fastlm.py --real     # + a real Llama 3.2 generation (downloads weights)
```

The suite checks:

- **Shape & finiteness** of logits on a tiny config.
- **KV-cache equivalence** — cached single-token decode reproduces a full forward pass (`max_diff < 1e-4`).
- **Hugging Face equivalence** — logits match `LlamaForCausalLM` with the same random weights (relative `max_diff < 1e-4`; observed `9.3e-7` on CPU).
- **Generation** — same greedy tokens with and without the KV cache, overlong prompts rejected, and multi-byte characters streamed intact.
- **Chat** — message encoding, and trimming of long conversations.
- **CUDA forward** in fp16 (skipped automatically if no GPU is present).

---

## Design notes

- **Why two files?** `simplestLLM.py` holds the readable architecture, tokenizer, and generation loop; `fast_llm.py` (`FastLLM`) wraps it with the caching, sharded-weight, streaming, and chat-template machinery that makes it pleasant to actually use.
- **In-memory caching** is keyed on `(model_name, context_length, dtype)`, so switching configs loads a fresh model while identical configs return instantly.
- **RoPE theta** stays at the trained value for every `context_length`, because the weights depend on it.

---

## Acknowledgements

The model code in `simplestLLM.py` is adapted from [`standalone-llama32.ipynb`](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/standalone-llama32.ipynb) by Sebastian Raschka (Copyright 2023-2026 Sebastian Raschka, Apache 2.0). This project adds the KV cache, streaming generation, model loading and caching runtime, chat REPL, tests, and benchmark.

- [Build a Large Language Model From Scratch](http://mng.bz/orYv) — Sebastian Raschka
- [Llama 3.2 Model Card](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)
- [RoFormer: Rotary Position Embedding](https://arxiv.org/abs/2104.09864)

## License

Apache 2.0, see [LICENSE](LICENSE). Llama 3.2 weights are subject to Meta's [Llama 3.2 Community License](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/blob/main/LICENSE).
