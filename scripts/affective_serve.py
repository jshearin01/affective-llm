#!/usr/bin/env python3
"""CLI entrypoint (`affective-serve`) for the Custom Affective Model Runner.

Examples:
  # Implementation #2: Custom Runner wrapping hook-based v0.3 AffectiveLLM
  python scripts/affective_serve.py --engine hooks --checkpoint colab_outputs/affective_weights_v03.pt --port 11435

  # Implementation #3 (Combo): Standalone LG-FWT Native Architecture + Thin Custom Runner
  python scripts/affective_serve.py --engine native --checkpoint colab_outputs/affective_weights_v03.pt --port 11435
"""

from __future__ import annotations

import argparse
import os
import uvicorn

from affective_llm.config import AffectiveConfig
from affective_llm.model import AffectiveLLM
from affective_llm.native_arch import AffectiveQwen3ForCausalLM
from affective_llm.runner import HooksRunnerEngine, NativeComboRunnerEngine, create_runner_app
from affective_llm.session_store import AffectiveSessionStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Affective Fast-Weight Qwen3-4B (OpenAI & Ollama API)")
    parser.add_argument("--engine", choices=["native", "hooks"], default="native")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint", default="colab_outputs/affective_weights_v03.pt")
    parser.add_argument("--kv-cache-mode", choices=["sticky", "recompute"], default="sticky")
    parser.add_argument("--db-path", default="affective_sessions.db")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11435)
    args = parser.parse_args()

    cfg = AffectiveConfig(model_name=args.model_name, kv_cache_mode=args.kv_cache_mode)
    store = AffectiveSessionStore(db_path=args.db_path)

    ckpt_arg = args.checkpoint if (args.checkpoint and os.path.exists(args.checkpoint)) else None
    if args.engine == "native":
        print(f"[affective-serve] Starting COMBO mode (Standalone Native LG-FWT + Thin Runner) from {ckpt_arg}")
        model = AffectiveQwen3ForCausalLM.from_pretrained_v03(cfg, checkpoint_path_or_dir=ckpt_arg)
        engine = NativeComboRunnerEngine(model, store)
    else:
        print(f"[affective-serve] Starting CUSTOM RUNNER mode (Hook-Based v0.3 AffectiveLLM) from {ckpt_arg}")
        agent = AffectiveLLM.from_pretrained(cfg, checkpoint_dir=ckpt_arg)
        engine = HooksRunnerEngine(agent, store)

    app = create_runner_app(engine, store)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
