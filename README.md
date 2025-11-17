# ASR Model Comparison Tool

Web interface to compare **Whisper Large-v3** and **NVIDIA Parakeet TDT-0.6B-v3** ASR models.

## Prerequisites

### 1. Hardware
- NVIDIA GPU with CUDA support
- At least 8GB GPU memory

### 2. Software
- Python 3.8+
- Docker with NVIDIA Container Toolkit
- CUDA 11.8 or later

### 3. Docker Image
Pull the required NeMo Docker image:
```bash
docker pull nvcr.io/nvidia/nemo:24.07
```

### 4. Parakeet Model Files
Download Parakeet TDT-0.6B-v3 model files and place them in the working directory:
```
parakeet-tdt-0.6b-v3/
├── models--nvidia--parakeet-tdt-0.6b-v3/
│   └── snapshots/
│       └── be0d803fd1970eca8627f5467c208118f0f6c171/
│           └── parakeet-tdt-0.6b-v3.nemo
```

**Note**: The Parakeet model path is hardcoded in `asr_comparison_gradio.py` line 247 and 360. Update if your model location is different.

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Verify GPU is available:
```bash
nvidia-smi
```

3. Verify Docker can access GPU:
```bash
docker run --rm --gpus all nvcr.io/nvidia/nemo:24.07 nvidia-smi
```

## Usage

### Start the Application
```bash
chmod +x start_gradio.sh
./start_gradio.sh
```

### What Happens on Startup
```
🚀 Starting ASR Comparison Tool...
📥 Loading Whisper Large-v3 model... (first time: downloads ~3GB, takes 1-2 min)
✅ Whisper loaded
🐳 Starting Parakeet Docker container...
✅ Container started
✅ Ready! Starting Gradio interface...
Running on local URL:  http://0.0.0.0:7860
```

### Access the Interface
- **Local**: http://localhost:7860
- **Remote**: http://YOUR_SERVER_IP:7860
- **Public link**: Gradio will generate a public URL (shown in startup logs)

### Using the Interface
1. Upload a WAV audio file
2. Click "🚀 Run Comparison"
3. Wait for results (displayed in real-time as each model completes)

### Performance Expectations
- **Whisper**: ~21s for 247s audio
- **Parakeet**:
  - First run: ~26s (loads model)
  - Subsequent runs: ~7s (model cached in container)

## Configuration

### Working Directory
Default: `/home/ec2-user/efs/whisper/nim`

To change, edit line 24 in `asr_comparison_gradio.py`:
```python
WORK_DIR = Path("/your/custom/path")
```

### Server Port
Default: 7860

To change, edit line 718 in `asr_comparison_gradio.py`:
```python
server_port=YOUR_PORT
```

### Server Access
Default: Accessible from all IPs (0.0.0.0)

To restrict, edit line 717:
```python
server_name="127.0.0.1"  # localhost only
```

## Stopping the Application

Press `Ctrl+C` in the terminal. The application will automatically:
- Stop the Gradio server
- Clean up the Parakeet Docker container

## Troubleshooting

### Port Already in Use
```bash
# Kill existing processes
pkill -9 -f asr_comparison_gradio

# Check port is free
netstat -tuln | grep 7860
```

### Docker Container Issues
```bash
# Remove old containers
docker rm -f parakeet_asr_server

# Verify Docker is running
docker ps
```

### GPU Out of Memory
- Reduce audio file length
- Close other GPU applications
- Use a GPU with more memory

### Model Download Issues (Whisper)
Whisper Large-v3 is downloaded automatically on first run from Hugging Face. If download fails:
- Check internet connection
- Check available disk space (~3GB needed)
- Manually download from: https://huggingface.co/Systran/faster-whisper-large-v3

### Parakeet Model Not Found
Ensure the model path in lines 247 and 360 matches your actual model location:
```python
NEMO_MODEL = "/workspace/parakeet-tdt-0.6b-v3/models--nvidia--parakeet-tdt-0.6b-v3/snapshots/.../parakeet-tdt-0.6b-v3.nemo"
```

## File Structure

```
asr_comparison_app/
├── asr_comparison_gradio.py    # Main application
├── start_gradio.sh             # Startup script
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Technical Details

### Whisper
- **Model**: Whisper Large-v3 (1.5B parameters)
- **Framework**: faster-whisper (CTranslate2 backend)
- **Loading**: Pre-loaded at startup
- **Memory**: ~3-6GB GPU

### Parakeet
- **Model**: Parakeet TDT-0.6B-v3 (600M parameters)
- **Framework**: NVIDIA NeMo
- **Execution**: Docker container (nvcr.io/nvidia/nemo:24.07)
- **Optimization**: Persistent container, model cached after first run
- **Memory**: ~3-4GB GPU

### Features
- Real-time result display
- Parallel model execution
- GPU memory monitoring
- Automatic stereo-to-mono conversion
- Pure inference time measurement (excludes model loading)

## License

Please refer to the respective model licenses:
- Whisper: MIT License
- Parakeet: NVIDIA License

## Support

For issues or questions, please check:
- Docker logs: `docker logs parakeet_asr_server`
- GPU status: `nvidia-smi`
- Process status: `ps aux | grep gradio`
