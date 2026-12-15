#!/usr/bin/env python3
"""Deploy the Affective Fast-Weight Qwen3-4B 3D Manipulation Arena to Hugging Face Spaces.

Default mode:
  --mode zerogpu (HF Pro ZeroGPU H200 `zero-a10g` = $0/hr extra! Hosts the full Gradio 5
                  + AffectiveQwen3ForCausalLM bfloat16 + Kokoro-82M/Neural HD TTS + realistic
                  clothed 3D avatars & grounded environments.)
  --mode docker  (Optional dedicated GPU container, e.g. --hardware t4-small --sleep-time 300.)
"""

from __future__ import annotations

import argparse
import os
import shutil
import urllib.request

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import HfApi


AVATAR_URLS = {
    "avatarsdk.glb": "https://raw.githubusercontent.com/met4citizen/TalkingHead/main/avatars/avatarsdk.glb",
    "avaturn.glb": "https://raw.githubusercontent.com/met4citizen/TalkingHead/main/avatars/avaturn.glb",
    "brunette.glb": "https://raw.githubusercontent.com/met4citizen/TalkingHead/main/avatars/brunette.glb",
}


def ensure_avatar_assets() -> None:
    asset_dir = os.path.join("hf_space", "static", "assets")
    os.makedirs(asset_dir, exist_ok=True)
    for fname, url in AVATAR_URLS.items():
        dst = os.path.join(asset_dir, fname)
        if not os.path.exists(dst):
            print(f"[Assets] Downloading {fname}...", flush=True)
            urllib.request.urlretrieve(url, dst)


def sync_affective_pkg() -> None:
    dst_pkg = os.path.join("hf_space", "affective_llm")
    if os.path.exists(dst_pkg):
        shutil.rmtree(dst_pkg)
    shutil.copytree(
        "affective_llm",
        dst_pkg,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="jshearin01/affective-llm-game")
    parser.add_argument("--mode", choices=["zerogpu", "docker"], default="zerogpu")
    parser.add_argument("--hardware", default=None)
    parser.add_argument("--sleep-time", type=int, default=300)
    args = parser.parse_args()

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    api = HfApi(token=os.environ["HF_TOKEN"])

    ensure_avatar_assets()
    sync_affective_pkg()

    target_sdk = "gradio" if args.mode == "zerogpu" else "docker"
    target_hw = args.hardware or ("zero-a10g" if args.mode == "zerogpu" else "t4-small")

    # Recreate cleanly if Space exists with a different SDK (e.g., migrating from static -> gradio)
    try:
        info = api.space_info(repo_id=args.repo_id)
        if info.sdk != target_sdk:
            print(f"[Space] Migrating SDK {info.sdk} -> {target_sdk} (recreating repo cleanly)...", flush=True)
            api.delete_repo(repo_id=args.repo_id, repo_type="space")
    except Exception:
        pass

    create_kwargs = dict(
        repo_id=args.repo_id,
        repo_type="space",
        space_sdk=target_sdk,
        space_hardware=target_hw,
        exist_ok=True,
        private=False,
    )
    if args.mode == "docker":
        create_kwargs["space_sleep_time"] = args.sleep_time

    api.create_repo(**create_kwargs)

    ignore_list = ["__pycache__", "*.pyc", "*.db", ".DS_Store"]
    if args.mode == "zerogpu":
        ignore_list.append("Dockerfile")

    api.upload_folder(
        folder_path="hf_space",
        repo_id=args.repo_id,
        repo_type="space",
        ignore_patterns=ignore_list,
        delete_patterns=["*"] if args.mode == "zerogpu" else None,
        commit_message=f"Deploy live {args.mode} Affective Qwen3-4B 3D Arena ({target_hw})",
    )

    rt = api.get_space_runtime(repo_id=args.repo_id)
    if rt.hardware != target_hw:
        api.request_space_hardware(repo_id=args.repo_id, hardware=target_hw)
        rt = api.get_space_runtime(repo_id=args.repo_id)

    print(f"LIVE SPACE URL: https://huggingface.co/spaces/{args.repo_id}")
    print(f"DIRECT APP URL: https://{args.repo_id.replace('/', '-').replace('_', '-')}.hf.space")
    print(f"Runtime stage: {rt.stage} | hardware: {rt.hardware} | requested: {rt.requested_hardware}")


if __name__ == "__main__":
    main()
