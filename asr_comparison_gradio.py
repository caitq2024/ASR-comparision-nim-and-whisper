#!/usr/bin/env python3
"""
Gradio Web Interface for ASR Model Comparison
- Pre-loads Whisper model on startup
- Uses persistent Docker container for Parakeet (saves container startup time)
- Shows results as soon as each model finishes
- Measures both model loading and inference time separately
"""

import os
import json
import time
import wave
import subprocess
import shutil
import uuid
import threading
import atexit
import requests
from pathlib import Path
import gradio as gr
import torch
import pynvml

# Configuration
# Use script directory as working directory, or set custom path
WORK_DIR = Path(__file__).parent.resolve()  # Current script directory
# WORK_DIR = Path("/your/custom/path")  # Uncomment to use custom path

# Global models (loaded on startup)
WHISPER_MODEL = None
WHISPER_LOAD_TIME = 0
WHISPER_BASE_MEMORY = 0  # Whisper模型占用的基准显存

# Parakeet Docker container
PARAKEET_CONTAINER_NAME = "parakeet_asr_server"

# Initialize NVML for GPU monitoring
pynvml.nvmlInit()
GPU_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)

print("="*80)
print("🚀 Starting ASR Comparison Tool...")
print("="*80)

def get_gpu_memory():
    """Get GPU memory usage in GB"""
    try:
        info = pynvml.nvmlDeviceGetMemoryInfo(GPU_HANDLE)
        return {
            'total': info.total / 1024**3,
            'used': info.used / 1024**3,
            'free': info.free / 1024**3
        }
    except:
        return {'total': 0, 'used': 0, 'free': 0}

def get_audio_duration(audio_path):
    """Get audio file duration in seconds"""
    with wave.open(audio_path, 'rb') as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
        return frames / float(rate)

def convert_to_mono(audio_path):
    """Convert audio to mono if it's stereo"""
    import soundfile as sf
    data, samplerate = sf.read(audio_path)

    if data.ndim == 2 and data.shape[1] == 2:
        mono_data = data.mean(axis=1)
        mono_path = audio_path.rsplit('.', 1)[0] + '_mono.wav'
        sf.write(mono_path, mono_data, samplerate)
        return mono_path, True
    else:
        return audio_path, False

def start_parakeet_container():
    """Start persistent Parakeet Docker container with model service"""
    print("\n🐳 Starting Parakeet Docker container with model service...")

    try:
        # Check if container already exists
        check_cmd = ["docker", "ps", "-a", "-q", "-f", f"name={PARAKEET_CONTAINER_NAME}"]
        result = subprocess.run(check_cmd, capture_output=True, text=True)

        if result.stdout.strip():
            # Container exists, remove it first
            print(f"🗑️  Removing old container...")
            subprocess.run(["docker", "rm", "-f", PARAKEET_CONTAINER_NAME], capture_output=True)

        # Start container with Flask server
        start_cmd = [
            "docker", "run", "-d",
            "--name", PARAKEET_CONTAINER_NAME,
            "--gpus", "all",
            "-p", "5000:5000",  # 暴露 Flask 端口
            "-v", f"{WORK_DIR}:/workspace",
            "nvcr.io/nvidia/nemo:24.07",
            "bash", "-c", "pip install flask && python3 /workspace/parakeet_server.py"
        ]

        result = subprocess.run(start_cmd, capture_output=True, text=True, timeout=30)

        if result.returncode == 0:
            print(f"✅ Container started: {PARAKEET_CONTAINER_NAME}")
            print(f"⏳ Waiting for Parakeet service to load model (this takes ~19s)...")

            # Wait for service to be ready (model loading takes ~19s)
            import requests
            for i in range(60):  # Try for 60 seconds
                try:
                    time.sleep(1)
                    resp = requests.get("http://localhost:5000/health", timeout=2)
                    if resp.status_code == 200 and resp.json().get("model_loaded"):
                        print(f"✅ Parakeet service ready! Model loaded in {resp.json().get('model_load_time', 0):.2f}s")
                        return True
                except:
                    continue

            print(f"⚠️  Service didn't respond after 60s, but container is running")
            return True
        else:
            print(f"❌ Failed to start container: {result.stderr}")
            return False

    except Exception as e:
        print(f"❌ Error starting container: {e}")
        return False

def stop_parakeet_container():
    """Stop and remove Parakeet Docker container"""
    try:
        subprocess.run(["docker", "rm", "-f", PARAKEET_CONTAINER_NAME],
                      capture_output=True, timeout=10)
        print(f"🗑️  Cleaned up container: {PARAKEET_CONTAINER_NAME}")
    except:
        pass

def load_whisper_model():
    """Load Whisper model at startup"""
    global WHISPER_MODEL, WHISPER_LOAD_TIME, WHISPER_BASE_MEMORY

    print("\n📥 Loading Whisper Large-v3 model...")

    # Record GPU memory before loading
    gpu_before = get_gpu_memory()

    load_start = time.time()

    try:
        from faster_whisper import WhisperModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"

        WHISPER_MODEL = WhisperModel(
            "large-v3",
            device=device,
            compute_type=compute_type
        )
        WHISPER_LOAD_TIME = time.time() - load_start

        # Record GPU memory after loading
        gpu_after = get_gpu_memory()
        WHISPER_BASE_MEMORY = gpu_after['used'] - gpu_before['used']

        print(f"✅ Whisper loaded in {WHISPER_LOAD_TIME:.2f}s on {device}")
        print(f"🎮 Whisper base memory: {WHISPER_BASE_MEMORY:.2f} GB")
        return True
    except Exception as e:
        print(f"❌ Failed to load Whisper: {e}")
        return False

def test_whisper_inference_only(audio_path, result_dict, index):
    """Test Whisper inference (model already loaded)"""
    try:
        audio_duration = get_audio_duration(audio_path)

        # Get GPU memory before inference
        gpu_mem_before = get_gpu_memory()

        # Pure inference time (no loading)
        transcribe_start = time.time()
        segments, info = WHISPER_MODEL.transcribe(
            audio_path,
            beam_size=5,
            vad_filter=True
        )

        # Collect segments
        all_text = []
        for segment in segments:
            all_text.append(segment.text)

        full_text = " ".join(all_text)
        transcribe_time = time.time() - transcribe_start

        # Get GPU memory after inference
        gpu_mem_after = get_gpu_memory()

        # Calculate memory usage
        inference_memory = gpu_mem_after['used'] - gpu_mem_before['used']
        total_memory_used = WHISPER_BASE_MEMORY + max(0, inference_memory)

        # Calculate metrics
        rtf = transcribe_time / audio_duration
        speed = audio_duration / transcribe_time

        result_dict[index] = {
            "success": True,
            "model": "Whisper Large-v3",
            "implementation": "faster-whisper (CTranslate2)",
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "audio_duration": audio_duration,
            "load_time": WHISPER_LOAD_TIME,
            "inference_time": transcribe_time,
            "rtf": rtf,
            "speed": speed,
            "transcription": full_text,
            "language": info.language,
            "language_probability": info.language_probability,
            "gpu_memory_model": WHISPER_BASE_MEMORY,  # 模型本身占用
            "gpu_memory_inference": max(0, inference_memory),  # 推理额外占用
            "gpu_memory_allocated": total_memory_used,  # 总占用
            "gpu_memory_peak": total_memory_used,
            "gpu_memory_reserved": gpu_mem_after['total']
        }

    except Exception as e:
        import traceback
        result_dict[index] = {
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
            "model": "Whisper Large-v3"
        }

def test_parakeet_inference_only(audio_path, result_dict, index):
    """Test Parakeet inference via HTTP service (model pre-loaded in memory)"""
    try:
        # Convert to mono if needed
        mono_path, was_converted = convert_to_mono(audio_path)

        # Copy to work directory
        temp_audio_name = f"temp_upload_{uuid.uuid4().hex[:8]}.wav"
        temp_audio_path = WORK_DIR / temp_audio_name
        shutil.copy(mono_path, temp_audio_path)

        # Clean up temporary mono file
        if was_converted and mono_path != audio_path:
            try:
                os.unlink(mono_path)
            except:
                pass

        try:
            # Call HTTP service (model already loaded in memory!)
            resp = requests.post(
                "http://localhost:5000/transcribe",
                json={"audio_path": f"/workspace/{temp_audio_name}"},
                timeout=300
            )

            if resp.status_code == 200:
                json_output = resp.json()
                result_dict[index] = json_output
            else:
                result_dict[index] = {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                    "model": "Parakeet TDT-0.6B-v3"
                }

        finally:
            # Clean up temp audio
            if temp_audio_path.exists():
                temp_audio_path.unlink()

    except Exception as e:
        import traceback
        result_dict[index] = {
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc(),
            "model": "Parakeet TDT-0.6B-v3"
        }

def format_result(result):
    """Format result dictionary into readable text"""
    if not result.get("success"):
        return f"❌ **{result['model']}** - Error: {result.get('error', 'Unknown error')}"

    lines = [
        f"✅ **{result['model']}**",
        f"",
        f"**⏱️ Timing:**",
        f"- Model load time (startup): {result.get('load_time', 0):.2f}s",
        f"- Pure inference time: **{result.get('inference_time', 0):.2f}s**",
        f"",
        f"**📊 Performance:**",
        f"- Audio duration: {result['audio_duration']:.2f}s",
        f"- Real-time factor (RTF): {result['rtf']:.3f}x",
        f"- Speed: **{result['speed']:.1f}x** realtime",
        f"",
    ]

    if result.get('language'):
        lines.append(f"- Language: {result['language']} ({result['language_probability']:.1%})")
        lines.append("")

    lines.append(f"**📝 Transcription:**")
    lines.append(result['transcription'][:500] + ("..." if len(result['transcription']) > 500 else ""))

    return "\n".join(lines)

def compare_models_realtime(audio_file):
    """Compare models with real-time updates"""
    if audio_file is None:
        yield "⚠️ Please upload an audio file first!", "", ""
        return

    if WHISPER_MODEL is None:
        yield "❌ Whisper model not loaded. Please restart the application.", "", ""
        return

    # Initial state
    yield "🔄 Starting comparison...", "⏳ Waiting...", "⏳ Waiting..."

    # Run both models in parallel
    results = {}

    whisper_thread = threading.Thread(
        target=test_whisper_inference_only,
        args=(audio_file, results, 'whisper')
    )

    parakeet_thread = threading.Thread(
        target=test_parakeet_inference_only,
        args=(audio_file, results, 'parakeet')
    )

    whisper_thread.start()
    parakeet_thread.start()

    # Wait and update as results come in
    whisper_done = False
    parakeet_done = False

    while not (whisper_done and parakeet_done):
        time.sleep(0.5)

        whisper_output = ""
        parakeet_output = ""

        if 'whisper' in results and not whisper_done:
            whisper_output = format_result(results['whisper'])
            whisper_done = True
            yield "🔄 Whisper completed! Testing Parakeet...", whisper_output, "⏳ Processing..."

        if 'parakeet' in results and not parakeet_done:
            parakeet_output = format_result(results['parakeet'])
            parakeet_done = True
            if whisper_done:
                # Both done, show comparison
                break
            else:
                yield "🔄 Parakeet completed! Testing Whisper...", "⏳ Processing...", parakeet_output

    # Both complete, generate comparison
    whisper_result = results.get('whisper', {})
    parakeet_result = results.get('parakeet', {})

    if whisper_result.get("success") and parakeet_result.get("success"):
        w_time = whisper_result.get('inference_time', 0)
        p_time = parakeet_result.get('inference_time', 0)

        comparison = f"""
## 🎯 Performance Comparison (Pure Inference Time)

| Metric | Whisper Large-v3 | Parakeet TDT-0.6B-v3 | Winner |
|--------|------------------|----------------------|--------|
| Load time (startup) | {whisper_result.get('load_time', 0):.2f}s | {parakeet_result.get('load_time', 0):.2f}s | {'✨ Whisper' if whisper_result.get('load_time', 0) < parakeet_result.get('load_time', 0) else '✨ Parakeet'} |
| **Inference time** | **{w_time:.2f}s** | **{p_time:.2f}s** | {'✨ Whisper' if w_time < p_time else '✨ Parakeet'} |
| Speed multiplier | **{whisper_result['speed']:.1f}x** | **{parakeet_result['speed']:.1f}x** | {'✨ Whisper' if whisper_result['speed'] > parakeet_result['speed'] else '✨ Parakeet'} |
| Real-time factor | {whisper_result['rtf']:.3f}x | {parakeet_result['rtf']:.3f}x | {'✨ Whisper' if whisper_result['rtf'] < parakeet_result['rtf'] else '✨ Parakeet'} |

**⚡ Speed difference:** {('Parakeet is ' + f"{parakeet_result['speed'] / whisper_result['speed']:.2f}x faster" if parakeet_result['speed'] > whisper_result['speed'] else 'Whisper is ' + f"{whisper_result['speed'] / parakeet_result['speed']:.2f}x faster")}

**📝 Note:** Model load times measured at startup and excluded from inference time.
        """
    else:
        comparison = "⚠️ Could not generate comparison - one or both models failed"

    yield comparison, format_result(whisper_result), format_result(parakeet_result)

# Load Whisper model at startup
load_whisper_model()

# Start persistent Parakeet Docker container
start_parakeet_container()

# Register cleanup on exit
atexit.register(stop_parakeet_container)

# Create Gradio interface
with gr.Blocks(title="ASR Model Comparison", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎤 ASR Model Comparison: Whisper vs Parakeet

    Compare **Whisper Large-v3** vs **NVIDIA Parakeet TDT-0.6B-v3**

    """)

    with gr.Row():
        audio_input = gr.Audio(
            sources=["upload"],
            type="filepath",
            label="Upload Audio File"
        )

    run_button = gr.Button("🚀 Run Comparison", variant="primary", size="lg")

    gr.Markdown("---")

    comparison_output = gr.Markdown(label="Performance Comparison")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Whisper Large-v3")
            whisper_output = gr.Markdown()

        with gr.Column():
            gr.Markdown("### Parakeet TDT-0.6B-v3")
            parakeet_output = gr.Markdown()

    # Connect button with real-time updates
    run_button.click(
        fn=compare_models_realtime,
        inputs=[audio_input],
        outputs=[comparison_output, whisper_output, parakeet_output]
    )

    gr.Markdown("""
    ---
    ### 📝 Notes

    - Both models use GPU acceleration (CUDA)
    - Stereo audio automatically converted to mono
    - Results show as soon as each model completes
    """)

if __name__ == "__main__":
    print("\n" + "="*80)
    print("✅ Ready! Starting Gradio interface...")
    print("="*80)
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True
    )
