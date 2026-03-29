#!/usr/bin/env python3
"""
MLX inference engine with KV cache access.
Drop-in replacement for llama.cpp with persistent context support.

Usage:
    python3 mlx_engine.py                    # Start server on :8000
    python3 mlx_engine.py --model 35b        # Use 35B MoE
    python3 mlx_engine.py --save-context foo  # Save KV after processing
    python3 mlx_engine.py --load-context foo  # Load KV before serving
"""

import argparse
import json
import sys
import os
import time
import re
import hashlib
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
import threading

# Model registry
MODELS = {
    "9b": "mlx-community/Qwen3.5-9B-MLX-4bit",
    "35b": "mlx-community/Qwen3.5-35B-A3B-4bit",
}

# Global state
model = None
tokenizer = None
model_name = None
THREAD_CACHE_DIR = Path.home() / ".mac-code" / "orbit-threads"
THREAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
THREAD_CACHE_LOCK = threading.Lock()


def load_model(model_key="9b"):
    """Load an MLX model."""
    global model, tokenizer, model_name

    try:
        from mlx_lm import load
    except ImportError:
        print("MLX not installed. Run: pip3 install mlx-lm")
        sys.exit(1)

    model_id = MODELS.get(model_key, model_key)
    print(f"  Loading {model_id}...")

    model, tokenizer = load(model_id)
    model_name = model_key

    print(f"  Model loaded: {model_id}")
    return model, tokenizer


def sanitize_response_text(response):
    """Remove model reasoning blocks from the visible assistant reply."""
    if not response:
        return ""
    for stop in ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]:
        if stop in response:
            response = response[:response.index(stop)]
    if "<think>" in response:
        response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)
    return response.strip()


def safe_thread_id(thread_id):
    text = re.sub(r"[^a-zA-Z0-9_-]+", "-", thread_id or "").strip("-")
    if text:
        return text[:80]
    digest = hashlib.sha1((thread_id or "thread").encode()).hexdigest()[:12]
    return f"thread-{digest}"


def thread_paths(thread_id):
    base = THREAD_CACHE_DIR / safe_thread_id(thread_id)
    return {
        "dir": base,
        "meta": base / "meta.json",
        "native": base / "cache.safetensors",
        "turbo": base / "cache.turbo.npz",
    }


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def read_json(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def prompt_token_count(prompt):
    return len(tokenizer.encode(prompt)) if prompt else 0


def format_chat(messages, add_generation_prompt=True):
    """Format chat messages into a prompt string."""
    parts = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role in {"system", "user", "assistant"}:
            if role == "assistant":
                parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "\n".join(parts)


def normalize_cache_state(state):
    if state is None:
        return "empty", []
    if isinstance(state, tuple):
        return "tuple", list(state)
    if isinstance(state, list):
        return "list", list(state)
    return "single", [state]


def restore_cache_state(kind, tensors):
    if kind == "tuple":
        return tuple(tensors)
    if kind == "list":
        return list(tensors)
    if kind == "single":
        return tensors[0] if tensors else None
    return None


def compress_prompt_cache_turbo(cache, path):
    import numpy as np
    import mlx_lm.models.cache as cache_mod
    from turboquant import quantize_tensor

    arrays = {}
    metadata = {"layers": []}
    original_bytes = 0
    compressed_bytes = 0

    for layer_idx, entry in enumerate(cache):
        kind, tensors = normalize_cache_state(entry.state)
        layer_meta = {
            "class": type(entry).__name__,
            "meta_state": entry.meta_state,
            "kind": kind,
            "tensors": [],
        }

        for tensor_idx, tensor in enumerate(tensors):
            if tensor is None:
                layer_meta["tensors"].append({"none": True})
                continue
            prefix = f"l{layer_idx}_t{tensor_idx}"
            ct = quantize_tensor(tensor, bits=4, group_size=64)
            arrays[f"{prefix}_data"] = np.array(ct.data)
            arrays[f"{prefix}_scales"] = np.array(ct.scales)
            arrays[f"{prefix}_zeros"] = np.array(ct.zeros)
            layer_meta["tensors"].append({
                "shape": list(ct.shape),
                "dtype": ct.dtype,
                "bits": ct.bits,
                "group_size": ct.group_size,
                "prefix": prefix,
            })
            original_bytes += tensor.nbytes
            compressed_bytes += ct.data.nbytes + ct.scales.nbytes + ct.zeros.nbytes

        metadata["layers"].append(layer_meta)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), **arrays)
    meta_path = Path(str(path).replace(".npz", ".meta.json"))
    write_json(meta_path, metadata)

    return {
        "original_mb": original_bytes / (1024 * 1024),
        "compressed_mb": compressed_bytes / (1024 * 1024),
        "ratio": (original_bytes / compressed_bytes) if compressed_bytes else 0,
        "path": str(path),
    }


def load_prompt_cache_turbo(path):
    import numpy as np
    import mlx.core as mx
    import mlx_lm.models.cache as cache_mod
    from turboquant import CompressedTensor, dequantize_tensor

    meta_path = Path(str(path).replace(".npz", ".meta.json"))
    metadata = read_json(meta_path) or {"layers": []}
    raw = np.load(str(path), allow_pickle=True)

    cache = []
    for layer in metadata.get("layers", []):
        restored = []
        for tensor_meta in layer.get("tensors", []):
            if tensor_meta.get("none"):
                restored.append(None)
                continue
            prefix = tensor_meta["prefix"]
            ct = CompressedTensor(
                data=mx.array(raw[f"{prefix}_data"]),
                scales=mx.array(raw[f"{prefix}_scales"]),
                zeros=mx.array(raw[f"{prefix}_zeros"]),
                shape=tuple(tensor_meta["shape"]),
                dtype=tensor_meta["dtype"],
                bits=tensor_meta["bits"],
                group_size=tensor_meta["group_size"],
            )
            restored.append(dequantize_tensor(ct))

        state = restore_cache_state(layer.get("kind", "single"), restored)
        cls = getattr(cache_mod, layer["class"])
        cache.append(cls.from_state(state, layer.get("meta_state", "")))

    return cache


def prepare_thread_cache(thread_id, full_prompt):
    from mlx_lm.models.cache import load_prompt_cache

    stats = {
        "thread_id": thread_id,
        "resumed": False,
        "source": "cold",
        "full_prompt_tokens": prompt_token_count(full_prompt),
        "prompt_tokens": prompt_token_count(full_prompt),
        "cached_tokens": 0,
        "load_ms": 0,
        "estimated_saved_ms": 0,
        "resume_factor": 1.0,
        "turbo_ratio": 0,
    }
    if not thread_id:
        return None, full_prompt, stats

    paths = thread_paths(thread_id)
    meta = read_json(paths["meta"])
    if not meta or meta.get("model") != model_name:
        return None, full_prompt, stats

    prefix = meta.get("prompt_prefix", "")
    if not prefix or not full_prompt.startswith(prefix):
        return None, full_prompt, stats

    delta_prompt = full_prompt[len(prefix):]
    if not delta_prompt:
        return None, full_prompt, stats

    t0 = time.time()
    cache = None
    source = "cold"
    if paths["native"].exists():
        cache = load_prompt_cache(str(paths["native"]))
        source = "native"
    elif paths["turbo"].exists():
        cache = load_prompt_cache_turbo(paths["turbo"])
        source = "turbo"
    if cache is None:
        return None, full_prompt, stats

    load_ms = (time.time() - t0) * 1000
    prompt_tokens = prompt_token_count(delta_prompt)
    cached_tokens = meta.get("prompt_tokens", 0)
    estimated_saved_ms = 0
    if cached_tokens and max(prompt_tokens, 1):
        estimated_saved_ms = load_ms * max((cached_tokens / max(prompt_tokens, 1)) - 1, 0)

    stats.update({
        "resumed": True,
        "source": source,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "load_ms": load_ms,
        "estimated_saved_ms": estimated_saved_ms,
        "resume_factor": (stats["full_prompt_tokens"] / max(prompt_tokens, 1)) if prompt_tokens else 1.0,
        "turbo_ratio": meta.get("turbo", {}).get("ratio", 0),
    })
    return cache, delta_prompt, stats


def save_thread_cache(thread_id, messages, assistant_text, prompt_cache):
    from mlx_lm.models.cache import save_prompt_cache

    if not thread_id or prompt_cache is None:
        return None

    paths = thread_paths(thread_id)
    paths["dir"].mkdir(parents=True, exist_ok=True)

    completed_messages = [*messages, {"role": "assistant", "content": assistant_text}]
    prompt_prefix = format_chat(completed_messages, add_generation_prompt=False)
    prompt_tokens = prompt_token_count(prompt_prefix)

    save_prompt_cache(str(paths["native"]), prompt_cache, metadata={
        "thread_id": safe_thread_id(thread_id),
        "model": str(model_name),
        "prompt_tokens": str(prompt_tokens),
    })

    native_bytes = paths["native"].stat().st_size if paths["native"].exists() else 0
    meta = read_json(paths["meta"]) or {}
    meta.update({
        "thread_id": safe_thread_id(thread_id),
        "model": model_name,
        "prompt_prefix": prompt_prefix,
        "prompt_tokens": prompt_tokens,
        "updated_at": time.time(),
        "native": {
            "path": str(paths["native"]),
            "size_mb": native_bytes / (1024 * 1024),
        },
    })
    write_json(paths["meta"], meta)
    return meta


def compress_inactive_thread_caches(active_thread_id):
    from mlx_lm.models.cache import load_prompt_cache

    active_safe_id = safe_thread_id(active_thread_id) if active_thread_id else None
    for meta_path in THREAD_CACHE_DIR.glob("*/meta.json"):
        meta = read_json(meta_path)
        if not meta or meta.get("model") != model_name:
            continue
        if meta.get("thread_id") == active_safe_id:
            continue
        paths = thread_paths(meta.get("thread_id"))
        if not paths["native"].exists():
            continue
        try:
            cache = load_prompt_cache(str(paths["native"]))
            turbo = compress_prompt_cache_turbo(cache, paths["turbo"])
            meta["turbo"] = turbo
            meta["compressed_at"] = time.time()
            write_json(paths["meta"], meta)
            paths["native"].unlink(missing_ok=True)
        except Exception:
            continue


def generate(prompt, max_tokens=2000, temperature=0.7, prompt_cache=None):
    """Generate a response from the model."""
    from mlx_lm import generate as mlx_generate

    t0 = time.time()
    response = mlx_generate(
        model, tokenizer, prompt=prompt,
        max_tokens=max_tokens,
        prompt_cache=prompt_cache,
    )
    elapsed = time.time() - t0

    response = sanitize_response_text(response)

    tokens = len(tokenizer.encode(response)) if response else 0
    speed = tokens / elapsed if elapsed > 0 else 0

    return {
        "content": response,
        "tokens": tokens,
        "elapsed": elapsed,
        "speed": speed,
    }


def stream_visible_text(prompt, max_tokens=2000, temperature=0.7, prompt_cache=None):
    """Yield visible assistant text while keeping reasoning blocks internal."""
    from mlx_lm import stream_generate

    state = {
        "buffer": "",
        "in_think": False,
        "started_think": False,
        "ended_think": False,
    }

    def consume(segment, final=False):
        state["buffer"] += segment or ""
        visible = []
        statuses = []
        open_tag = "<think>"
        close_tag = "</think>"

        while state["buffer"]:
            if state["in_think"]:
                end_idx = state["buffer"].find(close_tag)
                if end_idx == -1:
                    if final:
                        state["buffer"] = ""
                    else:
                        keep = len(close_tag) - 1
                        if len(state["buffer"]) > keep:
                            state["buffer"] = state["buffer"][-keep:]
                        break
                else:
                    state["buffer"] = state["buffer"][end_idx + len(close_tag):]
                    state["in_think"] = False
                    state["ended_think"] = True
                    statuses.append("Finalizing")
            else:
                start_idx = state["buffer"].find(open_tag)
                if start_idx == -1:
                    if final:
                        visible.append(state["buffer"])
                        state["buffer"] = ""
                    else:
                        keep = len(open_tag) - 1
                        safe = max(0, len(state["buffer"]) - keep)
                        if safe:
                            visible.append(state["buffer"][:safe])
                            state["buffer"] = state["buffer"][safe:]
                        break
                else:
                    if start_idx:
                        visible.append(state["buffer"][:start_idx])
                    state["buffer"] = state["buffer"][start_idx + len(open_tag):]
                    state["in_think"] = True
                    if not state["started_think"]:
                        statuses.append("Thinking")
                        state["started_think"] = True

        return "".join(visible), statuses

    for chunk in stream_generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        prompt_cache=prompt_cache,
    ):
        visible, statuses = consume(chunk.text, final=bool(chunk.finish_reason))
        yield {
            "text": visible,
            "statuses": statuses,
            "tokens": chunk.generation_tokens,
            "speed": chunk.generation_tps,
            "prompt_tps": chunk.prompt_tps,
            "prompt_tokens": chunk.prompt_tokens,
            "finish_reason": chunk.finish_reason,
        }


def save_context(name, prompt_tokens=None, metadata=None):
    """Save current KV cache to disk (and optionally R2)."""
    from mlx_lm.models.cache import make_prompt_cache, save_prompt_cache
    from pathlib import Path
    import json as _json

    cache_dir = Path.home() / ".mac-code" / "kv-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = str(cache_dir / f"{name}.safetensors")

    # Create and fill cache
    cache = make_prompt_cache(model)

    if prompt_tokens is not None:
        import mlx.core as mx
        tokens = mx.array(prompt_tokens) if not isinstance(prompt_tokens, mx.array) else prompt_tokens
        logits = model(tokens[None], cache=cache)
        mx.eval(logits)

    # Save
    meta = {"name": name, "model": model_name, "saved": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if metadata:
        meta.update(metadata)

    save_prompt_cache(cache_path, cache, metadata={k: str(v) for k, v in meta.items()})

    # Save metadata separately for easy reading
    meta_path = cache_dir / f"{name}.meta.json"
    meta["size_mb"] = os.path.getsize(cache_path) / (1024 * 1024)
    with open(meta_path, "w") as f:
        _json.dump(meta, f, indent=2)

    return meta


def load_context(name):
    """Load KV cache from disk into the model."""
    from mlx_lm.models.cache import load_prompt_cache
    from pathlib import Path

    cache_dir = Path.home() / ".mac-code" / "kv-cache"
    cache_path = str(cache_dir / f"{name}.safetensors")

    if not os.path.exists(cache_path):
        return None

    t0 = time.time()
    cache, meta = load_prompt_cache(cache_path, return_metadata=True)
    load_time = time.time() - t0

    return {
        "cache": cache,
        "metadata": meta,
        "load_time": load_time,
    }


class APIHandler(BaseHTTPRequestHandler):
    """OpenAI-compatible API handler."""

    def do_POST(self):
        path = urlparse(self.path).path

        if path == "/v1/chat/completions":
            self._handle_chat()
        elif path == "/v1/context/save":
            self._handle_save_context()
        elif path == "/v1/context/load":
            self._handle_load_context()
        elif path == "/v1/context/upload":
            self._handle_upload_context()
        elif path == "/v1/context/download":
            self._handle_download_context()
        else:
            self.send_error(404)

    def do_GET(self):
        path = urlparse(self.path).path

        if path == "/health":
            self._send_json({"status": "ok", "model": model_name})
        elif path == "/props":
            self._send_json({
                "model_alias": f"Qwen3.5-{model_name}-MLX",
                "model_path": MODELS.get(model_name, ""),
            })
        elif path == "/v1/context/list":
            self._handle_list_contexts()
        else:
            self.send_error(404)

    def _handle_save_context(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        name = body.get("name", f"ctx-{int(time.time())}")
        prompt = body.get("prompt", "")

        tokens = tokenizer.encode(prompt) if prompt else None
        meta = save_context(name, prompt_tokens=tokens, metadata=body.get("metadata"))
        self._send_json({"ok": True, **meta})

    def _handle_load_context(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        name = body.get("name", "")

        result = load_context(name)
        if result:
            self._send_json({"ok": True, "load_time": result["load_time"], "metadata": result["metadata"]})
        else:
            self._send_json({"ok": False, "error": f"Context not found: {name}"}, status=404)

    def _handle_upload_context(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        name = body.get("name", "")

        from r2_store import upload_context
        result = upload_context(name)
        self._send_json(result)

    def _handle_download_context(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        name = body.get("name", "")

        from r2_store import download_context
        result = download_context(name)
        self._send_json(result)

    def _handle_list_contexts(self):
        from r2_store import list_local_contexts, list_remote_contexts, is_configured
        local = list_local_contexts()
        remote = list_remote_contexts() if is_configured() else []
        self._send_json({"local": local, "remote": remote, "r2_configured": is_configured()})

    def _handle_chat(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))

        messages = body.get("messages", [])
        max_tokens = body.get("max_tokens", 2000)
        temperature = body.get("temperature", 0.7)
        stream = bool(body.get("stream"))
        thread_id = body.get("thread_id")
        full_prompt = format_chat(messages, add_generation_prompt=True)

        try:
            with THREAD_CACHE_LOCK:
                prompt_cache, request_prompt, context_stats = prepare_thread_cache(thread_id, full_prompt)
                if prompt_cache is None and thread_id:
                    from mlx_lm.models.cache import make_prompt_cache
                    prompt_cache = make_prompt_cache(model)

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                last_speed = 0
                last_tokens = 0
                last_prompt_tps = 0
                visible_text = ""
                for chunk in stream_visible_text(request_prompt, max_tokens, temperature, prompt_cache=prompt_cache):
                    for status in chunk["statuses"]:
                        event = json.dumps({"type": "status", "phase": status})
                        self.wfile.write(f"data: {event}\n\n".encode())
                        self.wfile.flush()

                    if chunk["text"]:
                        visible_text += chunk["text"]
                        payload = {
                            "choices": [{
                                "delta": {"content": chunk["text"]},
                                "finish_reason": None,
                            }],
                            "timings": {
                                "predicted_per_second": chunk["speed"],
                            },
                        }
                        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
                        self.wfile.flush()

                    last_speed = chunk["speed"] or last_speed
                    last_tokens = chunk["tokens"] or last_tokens
                    last_prompt_tps = chunk["prompt_tps"] or last_prompt_tps

                if context_stats["resumed"] and last_prompt_tps > 0:
                    context_stats["estimated_saved_ms"] = (
                        context_stats["cached_tokens"] / last_prompt_tps
                    ) * 1000

                with THREAD_CACHE_LOCK:
                    save_thread_cache(thread_id, messages, visible_text, prompt_cache)
                    compress_inactive_thread_caches(thread_id)

                final_payload = {
                    "choices": [{
                        "delta": {},
                        "finish_reason": "stop",
                    }],
                    "usage": {
                        "completion_tokens": last_tokens,
                    },
                    "timings": {
                        "predicted_per_second": last_speed,
                    },
                    "context": context_stats,
                }
                self.wfile.write(f"data: {json.dumps(final_payload)}\n\n".encode())
                self.wfile.write("data: [DONE]\n\n".encode())
                self.wfile.flush()
                return

            result = generate(request_prompt, max_tokens, temperature, prompt_cache=prompt_cache)
            if context_stats["resumed"] and result["speed"] > 0:
                context_stats["estimated_saved_ms"] = (
                    context_stats["cached_tokens"] / max(result["speed"], 0.001)
                ) * 1000

            with THREAD_CACHE_LOCK:
                save_thread_cache(thread_id, messages, result["content"], prompt_cache)
                compress_inactive_thread_caches(thread_id)

            response = {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": result["content"],
                    },
                    "finish_reason": "stop",
                }],
                "usage": {
                    "completion_tokens": result["tokens"],
                },
                "timings": {
                    "predicted_per_second": result["speed"],
                    "predicted_ms": result["elapsed"] * 1000,
                },
                "context": context_stats,
            }

            self._send_json(response)

        except Exception as e:
            self._send_json({"error": {"message": str(e)}}, status=500)

    def _send_json(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, format, *args):
        msg = format % args
        if "favicon" not in msg:
            print(f"  {msg}")


def main():
    parser = argparse.ArgumentParser(description="MLX engine for mac code")
    parser.add_argument(
        "--model",
        default="9b",
        help="Model alias (9b, 35b) or a full MLX model id",
    )
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--save-context", help="Save KV cache after loading")
    parser.add_argument("--load-context", help="Load KV cache before serving")
    args = parser.parse_args()

    model_id = MODELS.get(args.model, args.model)

    print(f"\n  🍎 mac code MLX engine")
    print(f"  Model: {model_id}")
    print(f"  Port:  {args.port}")
    print()

    # Load model
    load_model(args.model)

    # Load context from disk if requested
    if args.load_context:
        from kv_cache import load_kv_cache
        tensors, meta = load_kv_cache(args.load_context)
        if tensors:
            set_kv_cache(tensors)
            print(f"  Loaded context: {args.load_context} ({meta.get('num_layers', '?')} layers)")
        else:
            print(f"  Context not found: {args.load_context}")

    # Start server
    print(f"  Server: http://localhost:{args.port}")
    print(f"  KV cache: persistent context enabled")
    print()

    server = HTTPServer(("127.0.0.1", args.port), APIHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()
