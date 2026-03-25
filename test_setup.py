#!/usr/bin/env python3
"""
Pre-flight check: verify that all dependencies are in place before running the app.
Run this once after setup to catch issues early.
"""

import sys
import shutil
import subprocess
import glob

RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RESET = "\033[0m"

ok = True


def check(label, condition, hint=""):
    global ok
    if condition:
        print(f"  {GREEN}✅{RESET} {label}")
    else:
        print(f"  {RED}❌{RESET} {label}")
        if hint:
            print(f"      ↳ {hint}")
        ok = False


def warn(label, condition, hint=""):
    if condition:
        print(f"  {GREEN}✅{RESET} {label}")
    else:
        print(f"  {YELLOW}⚠️{RESET}  {label}")
        if hint:
            print(f"      ↳ {hint}")


print("\n🔍 ASR Comparison Tool - Pre-flight Check\n")

# 1. Python version
print("[Python]")
check(
    f"Python {sys.version_info.major}.{sys.version_info.minor}",
    sys.version_info >= (3, 8),
    "Python 3.8+ required",
)

# 2. Key Python packages
print("\n[Python Packages]")
for pkg, import_name in [
    ("gradio", "gradio"),
    ("torch", "torch"),
    ("faster-whisper", "faster_whisper"),
    ("soundfile", "soundfile"),
    ("nvidia-ml-py3", "pynvml"),
    ("requests", "requests"),
]:
    try:
        __import__(import_name)
        check(pkg, True)
    except ImportError:
        check(pkg, False, f"pip install {pkg}")

# 3. CUDA / GPU
print("\n[GPU]")
try:
    import torch
    has_cuda = torch.cuda.is_available()
    check("CUDA available", has_cuda, "No GPU detected — both models need CUDA")
    if has_cuda:
        try:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            mem = getattr(props, 'total_memory', 0) or getattr(props, 'total_mem', 0)
            mem = mem / 1024**3
            check(f"GPU: {gpu_name} ({mem:.0f} GB)", mem >= 8, "At least 8 GB GPU memory recommended")
        except Exception as e:
            warn(f"GPU detail query failed: {e}", False, "GPU exists but could not read properties")
except Exception:
    check("CUDA check", False, "Could not query GPU")

# 4. Docker
print("\n[Docker]")
docker_ok = shutil.which("docker") is not None
check("docker binary found", docker_ok, "Install Docker: https://docs.docker.com/get-docker/")

if docker_ok:
    r = subprocess.run(
        ["docker", "images", "-q", "nvcr.io/nvidia/nemo:24.07"],
        capture_output=True, text=True,
    )
    has_image = bool(r.stdout.strip())
    check(
        "nvcr.io/nvidia/nemo:24.07 image",
        has_image,
        "Pull it: docker pull nvcr.io/nvidia/nemo:24.07 (~15 GB)",
    )

    r = subprocess.run(
        ["docker", "run", "--rm", "--gpus", "all", "nvcr.io/nvidia/nemo:24.07", "nvidia-smi"],
        capture_output=True, text=True, timeout=30,
    ) if has_image else None
    if r and r.returncode == 0:
        check("Docker GPU passthrough", True)
    else:
        warn(
            "Docker GPU passthrough",
            False,
            "Install NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html",
        )

# 5. Parakeet model
print("\n[Parakeet Model]")
from pathlib import Path
script_dir = Path(__file__).parent.resolve()
model_dir = script_dir / "parakeet-tdt-0.6b-v3"
nemo_files = glob.glob(str(model_dir / "**" / "*.nemo"), recursive=True)
check(
    f"Parakeet model directory ({model_dir.name}/)",
    model_dir.exists(),
    "See SETUP.md for download instructions",
)
check(
    f".nemo file found ({len(nemo_files)} file(s))",
    len(nemo_files) > 0,
    "Download: huggingface-cli download nvidia/parakeet-tdt-0.6b-v3 --local-dir ./parakeet-tdt-0.6b-v3",
)

# Summary
print()
if ok:
    print(f"{GREEN}All checks passed! Run ./start_gradio.sh to start.{RESET}\n")
else:
    print(f"{RED}Some checks failed. Fix the issues above before running.{RESET}\n")
    sys.exit(1)
