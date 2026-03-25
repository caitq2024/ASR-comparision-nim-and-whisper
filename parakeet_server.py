#!/usr/bin/env python3
"""
Parakeet ASR Server - Flask service that keeps the model in GPU memory.
Runs inside the NeMo Docker container, receives inference requests via HTTP.
"""

import glob
from flask import Flask, request, jsonify
import time
import wave
import torch
import nemo.collections.asr as nemo_asr
import pynvml

app = Flask(__name__)

# Global model (loaded once at startup)
MODEL = None
MODEL_LOAD_TIME = 0


def find_nemo_model(base_dir="/workspace/parakeet-tdt-0.6b-v3"):
    """Auto-discover the .nemo model file under base_dir."""
    patterns = [
        f"{base_dir}/**/*.nemo",
        f"{base_dir}/*.nemo",
    ]
    for pattern in patterns:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return matches[0]
    return None


def load_model():
    """Load model into GPU memory at startup."""
    global MODEL, MODEL_LOAD_TIME

    model_path = find_nemo_model()
    if model_path is None:
        print("❌ Could not find .nemo model file under /workspace/parakeet-tdt-0.6b-v3/")
        print("   Please ensure the Parakeet model is downloaded and mounted correctly.")
        print("   See SETUP.md for instructions.")
        return

    print(f"🔄 Loading Parakeet model from: {model_path}")
    load_start = time.time()

    device = torch.device('cuda')
    MODEL = nemo_asr.models.ASRModel.restore_from(model_path)
    MODEL = MODEL.to(device)

    MODEL_LOAD_TIME = time.time() - load_start
    print(f"✅ Model loaded in {MODEL_LOAD_TIME:.2f}s")


# Initialize NVML
pynvml.nvmlInit()
gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)


def get_gpu_memory():
    info = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle)
    return {
        'total': info.total / 1024**3,
        'used': info.used / 1024**3,
        'free': info.free / 1024**3,
    }


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "model_load_time": MODEL_LOAD_TIME,
    })


@app.route('/transcribe', methods=['POST'])
def transcribe():
    try:
        if MODEL is None:
            return jsonify({"success": False, "error": "Model not loaded"}), 500

        data = request.get_json()
        audio_path = data.get('audio_path')
        if not audio_path:
            return jsonify({"success": False, "error": "audio_path required"}), 400

        # Audio duration
        with wave.open(audio_path, 'rb') as wav:
            audio_duration = wav.getnframes() / wav.getframerate()

        gpu_mem_before = get_gpu_memory()

        # Pure inference (model already in memory)
        inference_start = time.time()
        result = MODEL.transcribe([audio_path])
        text = result[0] if isinstance(result[0], str) else str(result[0])
        inference_time = time.time() - inference_start

        gpu_mem_after = get_gpu_memory()
        inference_memory = gpu_mem_after['used'] - gpu_mem_before['used']

        rtf = inference_time / audio_duration
        speed = audio_duration / inference_time

        return jsonify({
            "success": True,
            "model": "Parakeet TDT-0.6B-v3",
            "implementation": "NeMo (persistent service)",
            "device": "cuda",
            "audio_duration": audio_duration,
            "load_time": 0,
            "inference_time": inference_time,
            "rtf": rtf,
            "speed": speed,
            "transcription": text,
            "gpu_memory_inference": max(0, inference_memory),
            "gpu_memory_allocated": gpu_mem_after['used'],
            "gpu_memory_peak": gpu_mem_after['used'],
            "gpu_memory_reserved": gpu_mem_after['total'],
        })

    except Exception as e:
        import traceback
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }), 500


if __name__ == '__main__':
    load_model()
    print("🚀 Starting Parakeet ASR Server on port 5000...")
    app.run(host='0.0.0.0', port=5000, threaded=True)
