#!/usr/bin/env python3
"""Deploy the Affective Fast-Weight Qwen3-4B 3D Manipulation Arena to Hugging Face Spaces.

Modes:
  --mode static  (FREE $0/mo for all HF accounts — hosts the photorealistic Three.js 52-blendshape
                  3D ARKit avatar + 4 scenarios + live GPU backend connector via ?api=URL)
  --mode docker  (Requires HF Pro for ZeroGPU/cpu-basic OR pre-paid credits for t4-small — hosts
                  the complete FastAPI + AffectiveQwen3ForCausalLM + Kokoro-82M CPU TTS + 3D UI!)
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import HfApi


STATIC_README = """---
title: Affective LLM 3D Arena
emoji: 🧠
colorFrom: indigo
colorTo: pink
sdk: static
pinned: false
license: apache-2.0
models:
  - Qwen/Qwen3-4B
  - jshearin01/affective-qwen3-4b-lg-fwt
short_description: 3D ARKit avatar game for Affective Fast-Weight Qwen3-4B.
---

# Affective Fast-Weight LLM — 3D Manipulation Arena

Live **$0/mo Static Space** hosting the photorealistic **Three.js 52-blendshape ARKit 3D Avatar** + **4 GTA/Sci-Fi/Social Manipulation Scenarios** + **Live 12D Limbic Brain Scanner**.

- **Standalone LG-FWT Model Weights (164 MB fp16):** [jshearin01/affective-qwen3-4b-lg-fwt](https://huggingface.co/jshearin01/affective-qwen3-4b-lg-fwt)
- **Connect a Live GPU Backend (Colab / Local):** Append `?api=https://your-backend-url` to this Space's direct URL.
- **Upgrade to Full Live GPU Space (Qwen3-4B + Kokoro-82M Voice):** Enable HF Pro (ZeroGPU) or pre-paid T4 credits and run `python scripts/deploy_hf_space.py --mode docker --hardware t4-small`.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="jshearin01/affective-llm-game")
    parser.add_argument("--mode", choices=["static", "docker"], default="static")
    parser.add_argument("--hardware", default="t4-small")
    parser.add_argument("--sleep-time", type=int, default=300)
    args = parser.parse_args()

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    api = HfApi(token=os.environ["HF_TOKEN"])

    if args.mode == "static":
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="space",
            space_sdk="static",
            exist_ok=True,
            private=False,
        )
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "static", "assets"), exist_ok=True)
            shutil.copy("hf_space/static/index.html", os.path.join(d, "index.html"))
            shutil.copy("hf_space/static/assets/facecap.glb", os.path.join(d, "static", "assets", "facecap.glb"))
            with open(os.path.join(d, "README.md"), "w", encoding="utf-8") as f:
                f.write(STATIC_README)
            api.upload_folder(
                folder_path=d,
                repo_id=args.repo_id,
                repo_type="space",
                commit_message="Deploy live $0 Static 3D ARKit Manipulation Arena Space",
            )
    else:
        dst_pkg = os.path.join("hf_space", "affective_llm")
        if os.path.exists(dst_pkg):
            shutil.rmtree(dst_pkg)
        shutil.copytree(
            "affective_llm",
            dst_pkg,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="space",
            space_sdk="docker",
            space_hardware=args.hardware,
            space_sleep_time=args.sleep_time,
            exist_ok=True,
            private=False,
        )
        api.upload_folder(
            folder_path="hf_space",
            repo_id=args.repo_id,
            repo_type="space",
            commit_message=f"Deploy full Docker GPU Space ({args.hardware}, auto-sleep={args.sleep_time}s)",
        )

    rt = api.get_space_runtime(repo_id=args.repo_id)
    print(f"LIVE SPACE URL: https://huggingface.co/spaces/{args.repo_id}")
    print(f"Runtime stage: {rt.stage} | hardware: {rt.hardware}")


if __name__ == "__main__":
    main()
