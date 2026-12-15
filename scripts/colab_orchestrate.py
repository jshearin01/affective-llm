#!/usr/bin/env python3
"""Colab CLI orchestration script: provision GPU, sync code, run Stages 0-3, download outputs, stop VM."""

from __future__ import annotations

import argparse
import os
import subprocess
import tarfile
import tempfile


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check)


def pack_project(project_dir: str, out_tar: str) -> None:
    with tarfile.open(out_tar, "w:gz") as tar:
        for item in ["pyproject.toml", "affective_llm", "scripts"]:
            full = os.path.join(project_dir, item)
            if os.path.exists(full):
                tar.add(full, arcname=item)


def ensure_adc_from_env() -> bool:
    """If COLAB_ADC_JSON is exported, write it securely (0600) to the standard gcloud ADC path."""
    raw = os.environ.get("COLAB_ADC_JSON", "").strip()
    if not raw:
        return False
    adc_dir = os.path.expanduser("~/.config/gcloud")
    adc_path = os.path.join(adc_dir, "application_default_credentials.json")
    os.makedirs(adc_dir, mode=0o700, exist_ok=True)
    with open(adc_path, "w", encoding="utf-8") as f:
        f.write(raw)
    os.chmod(adc_path, 0o600)
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = adc_path
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch AffectiveLLM training/eval on Google Colab GPU")
    parser.add_argument("--session", default="affective-llm", help="Colab session name")
    parser.add_argument("--gpu", default="L4", choices=["T4", "L4", "G4", "A100", "H100"])
    parser.add_argument("--auth", default="adc", choices=["oauth2", "adc"])
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--stages", default="0,1,2,3", help="Comma-separated stages to run")
    parser.add_argument("--keep-alive", action="store_true", help="Do not stop Colab VM on exit")
    parser.add_argument("--download-dir", default="colab_outputs")
    args = parser.parse_args()

    if args.auth == "adc":
        ensure_adc_from_env()

    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    base_colab = ["colab", f"--auth={args.auth}"]

    print(f"[Colab] Provisioning {args.gpu} session '{args.session}' ...")
    run_cmd(base_colab + ["new", "-s", args.session, "--gpu", args.gpu])

    try:
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
            tar_path = tmp.name
        pack_project(project_dir, tar_path)

        print("[Colab] Uploading affective-llm codebase ...")
        run_cmd(base_colab + ["upload", "-s", args.session, tar_path, "/content/affective_llm.tar.gz"])
        os.unlink(tar_path)

        setup_code = """
import os, subprocess, tarfile
os.makedirs("/content/affective-llm", exist_ok=True)
with tarfile.open("/content/affective_llm.tar.gz", "r:gz") as t:
    t.extractall("/content/affective-llm")
os.chdir("/content/affective-llm")
subprocess.run(["pip", "install", "-q", "-e", ".[qlora]"], check=True)
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
"""
        subprocess.run(
            base_colab + ["exec", "-s", args.session],
            input=setup_code.encode("utf-8"),
            check=True,
        )

        stage_commands = {
            "0": f"python scripts/stage0_probe.py --model-name {args.model_name} --output-dir checkpoints/stage0",
            "1": f"python scripts/stage1_train_appraisal.py --model-name {args.model_name} --stage0-dir checkpoints/stage0 --output-dir checkpoints/stage1",
            "2": f"python scripts/stage2_train_dynamic_lora.py --model-name {args.model_name} --stage1-dir checkpoints/stage1 --output-dir checkpoints/stage2",
            "3": f"python scripts/stage3_eval_and_chat.py --model-name {args.model_name} --checkpoint-dir checkpoints/stage2 --report-path checkpoints/eval_report.json",
        }

        for st in stages:
            if st not in stage_commands:
                continue
            print(f"[Colab] Running Stage {st} ...")
            py_runner = f"""
import os, subprocess
os.chdir("/content/affective-llm")
subprocess.run({stage_commands[st].split()!r}, check=True)
"""
            subprocess.run(
                base_colab + ["exec", "-s", args.session],
                input=py_runner.encode("utf-8"),
                check=True,
            )

        os.makedirs(args.download_dir, exist_ok=True)
        for remote, local in [
            ("/content/affective-llm/checkpoints/eval_report.json", os.path.join(args.download_dir, "eval_report.json")),
            ("/content/affective-llm/checkpoints/stage2/affective_weights.pt", os.path.join(args.download_dir, "affective_weights.pt")),
        ]:
            run_cmd(base_colab + ["download", "-s", args.session, remote, local], check=False)

    finally:
        if not args.keep_alive:
            print(f"[Colab] Stopping session '{args.session}' to avoid idle compute burn ...")
            run_cmd(base_colab + ["stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
