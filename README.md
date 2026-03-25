# ASR Model Comparison Tool

A web interface to compare **Whisper Large-v3** (1.5B) and **NVIDIA Parakeet TDT-0.6B-v3** (0.6B) ASR models side-by-side.

Parakeet is part of NVIDIA's NIM series — a smaller, faster ASR model that supports 25 languages (English and major European languages; Chinese not included). It also integrates SortFormer for ASR + speaker diarization without needing a separate pyannote pipeline.

## Prerequisites

### Hardware
- NVIDIA GPU with CUDA support (A10G / T4 / L4 / L40S or above)
- At least 8 GB GPU memory (16 GB+ recommended for running both models simultaneously)

### Recommended EC2 Instance
- **Instance type:** `g4dn.xlarge` (1x T4 16GB, 4 vCPU, 16 GB RAM) or `g4dn.2xlarge` (1x T4 16GB, 8 vCPU, 32 GB RAM)
- **AMI:** Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.8 (Amazon Linux 2023)
  - us-west-2: `ami-0e845da4903c28375`
- **Root volume:** 200 GB gp3 (Docker image ~15 GB + model ~2.4 GB)
- Alternatives: `g5.xlarge` (A10G 24GB), `g6e.xlarge` (L40S 48GB — faster but pricier)

### Software
- Python 3.9+ (pre-installed on the recommended AMI)
- Docker with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) (pre-installed on the recommended AMI)
- CUDA 11.8 or later

## Quick Start

```bash
# 1. Clone this repo
git clone <repo-url>
cd ASR-comparision-nim-and-whisper

# 2. Install Python dependencies (host side)
pip install -r requirements.txt

# 3. Pull the NeMo Docker image (~15 GB, one-time)
docker pull nvcr.io/nvidia/nemo:24.07

# 4. Download the Parakeet model (~600 MB)
pip install huggingface-hub
huggingface-cli download nvidia/parakeet-tdt-0.6b-v3 \
    --local-dir ./parakeet-tdt-0.6b-v3 \
    --token YOUR_HF_TOKEN

# 5. Run pre-flight check
python3 test_setup.py

# 6. Start the application
chmod +x start_gradio.sh
./start_gradio.sh
```

> **Note:** Replace `YOUR_HF_TOKEN` with your own [Hugging Face access token](https://huggingface.co/settings/tokens). The Parakeet model requires authentication.

## What Happens on Startup

```
🚀 Starting ASR Comparison Tool...
📥 Loading Whisper Large-v3 model... (first run downloads ~3 GB)
✅ Whisper loaded in 2.2s on cuda
🐳 Starting Parakeet Docker container...
⏳ Waiting for Parakeet service to load model...
✅ Parakeet service ready! Model loaded in 19.5s
✅ Ready! Starting Gradio interface...
Running on local URL: http://0.0.0.0:7860
```

## Access the Interface

- **Local:** http://localhost:7860
- **Remote:** http://YOUR_SERVER_IP:7860
- **Public link:** Gradio generates a temporary public URL (shown in startup logs)

### Using the Interface
1. Upload a WAV audio file
2. Click **🚀 Run Comparison**
3. Results appear in real-time as each model finishes

## Performance Expectations

| Model | Inference Time (247s audio) | Speed | Parameters |
|-------|---------------------------|-------|------------|
| Whisper Large-v3 | ~10-21s | 12-24x realtime | 1.5B |
| Parakeet TDT-0.6B-v3 | ~7-8s (cached) | 30-35x realtime | 0.6B |

> First Parakeet run may take ~26s due to model loading; subsequent runs use the cached model.

## File Structure

```
├── asr_comparison_gradio.py   # Main Gradio application
├── parakeet_server.py         # Parakeet Flask service (runs inside Docker)
├── start_gradio.sh            # Startup script
├── requirements.txt           # Python dependencies (host side)
├── test_setup.py              # Pre-flight checker
├── README.md                  # This file
└── parakeet-tdt-0.6b-v3/     # Model directory (you download this)
```

## Configuration

### Server Port
Default port is 7860. To change, edit the `server_port` value near the bottom of `asr_comparison_gradio.py`.

### Restricting Access
By default the server binds to `0.0.0.0` (all interfaces). To restrict to localhost only, change `server_name` to `"127.0.0.1"` in `asr_comparison_gradio.py`.

## Stopping the Application

Press `Ctrl+C`. The app will automatically clean up the Parakeet Docker container.

## Troubleshooting

### Port already in use
```bash
pkill -9 -f asr_comparison_gradio
netstat -tuln | grep 7860
```

### Docker container issues
```bash
docker rm -f parakeet_asr_server
docker ps
```

### GPU out of memory
- Close other GPU applications
- Use a GPU with more memory

### Whisper model download fails
- Check internet connectivity and disk space (~3 GB needed)
- Manual download: https://huggingface.co/Systran/faster-whisper-large-v3

### Parakeet model not found
The server auto-discovers any `.nemo` file under `parakeet-tdt-0.6b-v3/`. Make sure the model directory is in the same folder as `asr_comparison_gradio.py`.

## Technical Details

### Whisper
- **Model:** Whisper Large-v3 (1.5B parameters)
- **Framework:** faster-whisper (CTranslate2 backend)
- **Languages:** 99 languages including Chinese

### Parakeet
- **Model:** Parakeet TDT-0.6B-v3 (0.6B parameters)
- **Framework:** NVIDIA NeMo
- **Languages:** 25 languages (English + European; no Chinese)
- **Execution:** Persistent Docker container with Flask HTTP service

### Features
- Real-time result display (results appear as each model finishes)
- GPU memory monitoring
- Automatic stereo-to-mono conversion
- Pure inference time measurement (excludes model loading)

## License

Refer to the respective model licenses:
- [Whisper](https://github.com/openai/whisper) — MIT License
- [Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) — NVIDIA License
