import os
import time

import torch

from simplestLLM import Llama3Model, Tokenizer, build_config, load_hf_config, stream_tokens

DEFAULT_MODEL = os.environ.get("FASTLM_MODEL", "meta-llama/Llama-3.2-1B-Instruct")
SYSTEM_PROMPT = {"role": "system", "content": "You are a helpful assistant. Answer clearly and concisely."}

class FastLLM:
    """
    Optimized LLM with fast startup times - similar to Ollama's approach
    """
    _cached_models = {}  # Class-level cache for loaded models

    @staticmethod
    def _select_device():
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"Using CUDA for acceleration: {torch.cuda.get_device_name(0)}")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
            print("Using Apple MPS for acceleration")
        else:
            device = torch.device("cpu")
            print("Using CPU")
        return device
    
    def __init__(self, model_name=DEFAULT_MODEL, context_length=4096, use_float16=True, force_reload=False):
        self.model_name = model_name
        self.context_length = context_length
        self.use_float16 = use_float16
        
        # Create a cache key based on model configuration
        cache_key = f"{model_name}_{context_length}_{use_float16}"
        
        # Check if model is already loaded in memory
        if cache_key in FastLLM._cached_models and not force_reload:
            print("Using cached model - instant startup!")
            cached_data = FastLLM._cached_models[cache_key]
            self.model = cached_data['model']
            self.tokenizer = cached_data['tokenizer']
            self.config = cached_data['config']
            self.device = cached_data['device']
            self.dtype = cached_data['dtype']
            return
        
        print("Loading model for the first time (this will be cached)...")
        start_time = time.time()
        
        # Set up device
        self.device = self._select_device()
        
        self.dtype = torch.float16 if use_float16 and self.device.type != 'cpu' else torch.float32
        
        if use_float16 and self.device.type != 'cpu':
            print("Using float16 for memory efficiency and speed")
        else:
            print("Using float32 for maximum precision")
        
        # Load model configuration and weights
        self._load_model_and_tokenizer()
        
        # Cache the loaded model
        FastLLM._cached_models[cache_key] = {
            'model': self.model,
            'tokenizer': self.tokenizer,
            'config': self.config,
            'device': self.device,
            'dtype': self.dtype
        }
        
        load_time = time.time() - start_time
        print(f"Model loaded and cached in {load_time:.2f}s (next startup will be instant!)")
    
    def _load_model_and_tokenizer(self):
        """Load model and tokenizer (only called on first load)"""
        print("Loading Hugging Face config...", flush=True)
        self.config = build_config(load_hf_config(self.model_name), self.context_length, self.dtype)
        
        # "meta" skips random initialization; _load_weights replaces every parameter.
        print("Building model skeleton...", flush=True)
        with torch.device("meta"):
            self.model = Llama3Model(self.config)
        
        # Load weights efficiently
        print("Loading model weights...", flush=True)
        self._load_weights()
        
        # Setup tokenizer
        print("Loading tokenizer...", flush=True)
        self._setup_tokenizer()
        
        self.model.eval()
    
    def _load_weights(self):
        """Efficiently load model weights"""
        from safetensors.torch import load_file
        from huggingface_hub import hf_hub_download
        
        # Determine model size from embedding dimension
        model_size = "1B" if self.config["emb_dim"] == 2048 else "3B"
        
        if model_size == "1B":
            # 1B model has a single safetensors file
            weights_file = hf_hub_download(
                repo_id=self.model_name,
                filename="model.safetensors",
                local_dir=f"./{self.model_name.replace('/', '_')}"
            )
            combined_weights = load_file(weights_file, device="cpu")
        else:
            # 3B model has multiple safetensors files
            combined_weights = {}
            for i in range(1, 3):  # Files are numbered 1 and 2
                weights_file = hf_hub_download(
                    repo_id=self.model_name,
                    filename=f"model-0000{i}-of-00002.safetensors",
                    local_dir=f"./{self.model_name.replace('/', '_')}"
                )
                current_weights = load_file(weights_file, device="cpu")
                combined_weights.update(current_weights)
        
        # Apply weights to model
        self._load_weights_into_llama(self.model, self.config, combined_weights)
        del combined_weights  # Free memory

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        self.model.to(self.device)
    
    def _setup_tokenizer(self):
        """Setup tokenizer"""
        from huggingface_hub import hf_hub_download
        
        tokenizer_file_path = hf_hub_download(
            repo_id=self.model_name, 
            filename="tokenizer.json",
            local_dir=f"./{self.model_name.replace('/', '_')}"
        )
        self.tokenizer = Tokenizer(tokenizer_file_path)
    
    def _assign(self, left, right, tensor_name="unknown"):
        """Helper method for weight assignment"""
        if left.shape != right.shape:
            raise ValueError(f"Shape mismatch in tensor '{tensor_name}'. Left: {left.shape}, Right: {right.shape}")
        
        target_dtype = left.dtype if left.is_floating_point() else None
        if isinstance(right, torch.Tensor):
            tensor = right.detach()
        else:
            tensor = torch.tensor(right)

        if target_dtype is not None:
            tensor = tensor.to(dtype=target_dtype)
        return torch.nn.Parameter(tensor, requires_grad=False)
    
    def _load_weights_into_llama(self, model, param_config, params):
        """Load weights into the model"""
        model.tok_emb.weight = self._assign(model.tok_emb.weight, params["model.embed_tokens.weight"], "model.embed_tokens.weight")

        for l in range(param_config["n_layers"]):
            # Load attention weights
            model.trf_blocks[l].att.W_query.weight = self._assign(
                model.trf_blocks[l].att.W_query.weight,
                params[f"model.layers.{l}.self_attn.q_proj.weight"],
                f"model.layers.{l}.self_attn.q_proj.weight"
            )
            model.trf_blocks[l].att.W_key.weight = self._assign(
                model.trf_blocks[l].att.W_key.weight,
                params[f"model.layers.{l}.self_attn.k_proj.weight"],
                f"model.layers.{l}.self_attn.k_proj.weight"
            )
            model.trf_blocks[l].att.W_value.weight = self._assign(
                model.trf_blocks[l].att.W_value.weight,
                params[f"model.layers.{l}.self_attn.v_proj.weight"],
                f"model.layers.{l}.self_attn.v_proj.weight"
            )
            model.trf_blocks[l].att.out_proj.weight = self._assign(
                model.trf_blocks[l].att.out_proj.weight,
                params[f"model.layers.{l}.self_attn.o_proj.weight"],
                f"model.layers.{l}.self_attn.o_proj.weight"
            )
            model.trf_blocks[l].norm1.weight = self._assign(
                model.trf_blocks[l].norm1.weight,
                params[f"model.layers.{l}.input_layernorm.weight"],
                f"model.layers.{l}.input_layernorm.weight"
            )

            # Load FeedForward weights
            model.trf_blocks[l].ff.fc1.weight = self._assign(
                model.trf_blocks[l].ff.fc1.weight,
                params[f"model.layers.{l}.mlp.gate_proj.weight"],
                f"model.layers.{l}.mlp.gate_proj.weight"
            )
            model.trf_blocks[l].ff.fc2.weight = self._assign(
                model.trf_blocks[l].ff.fc2.weight,
                params[f"model.layers.{l}.mlp.up_proj.weight"],
                f"model.layers.{l}.mlp.up_proj.weight"
            )
            model.trf_blocks[l].ff.fc3.weight = self._assign(
                model.trf_blocks[l].ff.fc3.weight,
                params[f"model.layers.{l}.mlp.down_proj.weight"],
                f"model.layers.{l}.mlp.down_proj.weight"
            )
            model.trf_blocks[l].norm2.weight = self._assign(
                model.trf_blocks[l].norm2.weight,
                params[f"model.layers.{l}.post_attention_layernorm.weight"],
                f"model.layers.{l}.post_attention_layernorm.weight"
            )

        # Load output layer weights
        model.final_norm.weight = self._assign(model.final_norm.weight, params["model.norm.weight"], "model.norm.weight")

        if "lm_head.weight" in params.keys():
            model.out_head.weight = self._assign(model.out_head.weight, params["lm_head.weight"], "lm_head.weight")
        else:
            model.out_head.weight = model.tok_emb.weight
    
    def encode(self, prompt, chat=False):
        """Token ids for a plain prompt, or for a chat given as a string or message list."""
        if not chat:
            return self.tokenizer.encode_prompt(prompt)
        if isinstance(prompt, str):
            prompt = [{"role": "user", "content": prompt}]
        return self.tokenizer.encode_chat([SYSTEM_PROMPT, *prompt])

    def generate(self, prompt, max_new_tokens=50, temperature=0.0, top_k=None, repetition_penalty=1.1, use_kv_cache=True, chat=False):
        """Generate text with the cached model - instant startup!"""
        yield from stream_tokens(
            self.model, self.tokenizer, self.encode(prompt, chat), self.config["context_length"], self.device,
            max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k,
            repetition_penalty=repetition_penalty, use_kv_cache=use_kv_cache,
        )

    @classmethod
    def clear_cache(cls):
        """Clear all cached models to free memory"""
        cls._cached_models.clear()
        print("Model cache cleared")
    
    @classmethod
    def list_cached_models(cls):
        """List all cached models"""
        if not cls._cached_models:
            print("No models currently cached")
        else:
            print("Cached models:")
            for key in cls._cached_models.keys():
                print(f"  - {key}")

# Convenience function for quick usage
def quick_generate(prompt, max_tokens=100, temperature=0.8):
    """Quick generation function - model stays loaded between calls"""
    model = FastLLM()
    
    print(prompt, end="", flush=True)
    for token in model.generate(prompt, max_new_tokens=max_tokens, temperature=temperature):
        print(token, end="", flush=True)
    print()  # New line at end 
