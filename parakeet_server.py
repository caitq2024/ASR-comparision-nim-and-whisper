#!/usr/bin/env python3
"""
Parakeet ASR Server - 常驻服务，模型保持在内存中
在 Docker 容器内运行，通过 HTTP 接收推理请求
"""

from flask import Flask, request, jsonify
import time
import wave
import torch
import nemo.collections.asr as nemo_asr
import pynvml

app = Flask(__name__)

# 全局模型（启动时加载一次）
MODEL = None
MODEL_LOAD_TIME = 0

NEMO_MODEL_PATH = "/workspace/parakeet-tdt-0.6b-v3/models--nvidia--parakeet-tdt-0.6b-v3/snapshots/be0d803fd1970eca8627f5467c208118f0f6c171/parakeet-tdt-0.6b-v3.nemo"

def load_model():
    """启动时加载模型到内存"""
    global MODEL, MODEL_LOAD_TIME

    print("🔄 Loading Parakeet model...")
    load_start = time.time()

    device = torch.device('cuda')
    MODEL = nemo_asr.models.ASRModel.restore_from(NEMO_MODEL_PATH)
    MODEL = MODEL.to(device)

    # 注意：不使用流式推理配置，避免缓存问题
    # 流式配置会导致模型保留状态，对相同文件推理速度异常快
    # model.change_attention_model("rel_pos_local_attn", [128, 128])
    # model.change_subsampling_conv_chunking_factor(1)

    MODEL_LOAD_TIME = time.time() - load_start
    print(f"✅ Model loaded in {MODEL_LOAD_TIME:.2f}s")

# 初始化 NVML
pynvml.nvmlInit()
gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)

def get_gpu_memory():
    info = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle)
    return {
        'total': info.total / 1024**3,
        'used': info.used / 1024**3,
        'free': info.free / 1024**3
    }

@app.route('/health', methods=['GET'])
def health():
    """健康检查"""
    return jsonify({
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "model_load_time": MODEL_LOAD_TIME
    })

@app.route('/transcribe', methods=['POST'])
def transcribe():
    """推理接口"""
    try:
        if MODEL is None:
            return jsonify({
                "success": False,
                "error": "Model not loaded"
            }), 500

        # 获取音频文件路径
        data = request.get_json()
        audio_path = data.get('audio_path')

        if not audio_path:
            return jsonify({
                "success": False,
                "error": "audio_path required"
            }), 400

        # 获取音频时长
        with wave.open(audio_path, 'rb') as wav:
            audio_duration = wav.getnframes() / wav.getframerate()

        # GPU 内存（推理前）
        gpu_mem_before = get_gpu_memory()

        # 纯推理时间（模型已在内存中！）
        inference_start = time.time()
        result = MODEL.transcribe([audio_path])
        text = result[0] if isinstance(result[0], str) else str(result[0])
        inference_time = time.time() - inference_start

        # GPU 内存（推理后）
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
            "load_time": 0,  # 模型已在内存，无需加载
            "inference_time": inference_time,
            "rtf": rtf,
            "speed": speed,
            "transcription": text,
            "gpu_memory_inference": max(0, inference_memory),
            "gpu_memory_allocated": gpu_mem_after['used'],
            "gpu_memory_peak": gpu_mem_after['used'],
            "gpu_memory_reserved": gpu_mem_after['total']
        })

    except Exception as e:
        import traceback
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

if __name__ == '__main__':
    # 启动时加载模型
    load_model()

    # 启动 Flask 服务
    print("🚀 Starting Parakeet ASR Server on port 5000...")
    app.run(host='0.0.0.0', port=5000, threaded=True)
