# Setup Instructions

## 1. Download the Parakeet Model

You need a [Hugging Face account](https://huggingface.co/) and an [access token](https://huggingface.co/settings/tokens).

```bash
pip install huggingface-hub

huggingface-cli download nvidia/parakeet-tdt-0.6b-v3 \
    --local-dir ./parakeet-tdt-0.6b-v3 \
    --token YOUR_HF_TOKEN
```

> **⚠️ Replace `YOUR_HF_TOKEN` with your own token.** Do not share tokens.

After downloading, verify:

```bash
find parakeet-tdt-0.6b-v3 -name "*.nemo"
# Should show: .../parakeet-tdt-0.6b-v3.nemo (~600 MB)
```

## 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

## 3. Pull Docker Image

```bash
docker pull nvcr.io/nvidia/nemo:24.07
```

This image is ~15 GB. Only needed once.

## 4. Verify Docker GPU Access

```bash
docker run --rm --gpus all nvcr.io/nvidia/nemo:24.07 nvidia-smi
```

You should see your GPU info.

## 5. Run Pre-flight Check

```bash
python3 test_setup.py
```

This checks Python packages, GPU, Docker, and model files.

## 6. Start the Application

```bash
chmod +x start_gradio.sh
./start_gradio.sh
```

## Directory Structure After Setup

```
ASR-comparision-nim-and-whisper/
├── asr_comparison_gradio.py
├── parakeet_server.py
├── start_gradio.sh
├── requirements.txt
├── test_setup.py
├── README.md
├── SETUP.md
└── parakeet-tdt-0.6b-v3/              ← Downloaded model
    └── models--nvidia--parakeet-tdt-0.6b-v3/
        └── snapshots/
            └── <hash>/
                └── parakeet-tdt-0.6b-v3.nemo
```

## Alternative: Symlink Existing Model

If you already have the model elsewhere:

```bash
ln -s /path/to/your/parakeet-tdt-0.6b-v3 ./parakeet-tdt-0.6b-v3
```

## Troubleshooting

### `huggingface-cli` authentication error
- Make sure your token has read access
- Try: `huggingface-cli login` then re-run the download

### Docker GPU not working
- Install [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- Verify: `nvidia-container-cli info`
