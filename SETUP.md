# Setup Instructions

## Quick Start

### 1. Required Directory Structure

Place the Parakeet model files in the same directory as this application:

```
asr_comparison_app/
├── asr_comparison_gradio.py
├── start_gradio.sh
├── requirements.txt
├── README.md
├── SETUP.md (this file)
└── parakeet-tdt-0.6b-v3/              ← You need to add this
    └── models--nvidia--parakeet-tdt-0.6b-v3/
        └── snapshots/
            └── be0d803fd1970eca8627f5467c208118f0f6c171/
                └── parakeet-tdt-0.6b-v3.nemo
```

### 2. Download Parakeet Model

```bash
# Install huggingface-cli if not already installed
pip install huggingface-hub

# Download the model (requires authentication)
huggingface-cli download nvidia/parakeet-tdt-0.6b-v3 \
    --local-dir ./parakeet-tdt-0.6b-v3 \
    --local-dir-use-symlinks False
```

### 3. Verify Model Path

After downloading, verify the model file exists:

```bash
ls -lh parakeet-tdt-0.6b-v3/models--nvidia--parakeet-tdt-0.6b-v3/snapshots/*/parakeet-tdt-0.6b-v3.nemo
```

You should see the `.nemo` file (~600MB).

### 4. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 5. Pull Docker Image

```bash
docker pull nvcr.io/nvidia/nemo:24.07
```

### 6. Run the Application

```bash
chmod +x start_gradio.sh
./start_gradio.sh
```

## Alternative: Using Existing Model Location

If you already have the Parakeet model downloaded elsewhere, you have two options:

### Option 1: Create a Symlink
```bash
ln -s /path/to/your/parakeet-tdt-0.6b-v3 ./parakeet-tdt-0.6b-v3
```

### Option 2: Modify the Code
Edit `asr_comparison_gradio.py` and update the model path on line 28:

```python
WORK_DIR = Path("/your/custom/path/with/parakeet/model")
```

## Verification

After setup, your directory should look like:

```bash
$ ls -la
total XX
drwxr-xr-x  asr_comparison_gradio.py
drwxr-xr-x  start_gradio.sh
-rw-r--r--  requirements.txt
-rw-r--r--  README.md
-rw-r--r--  SETUP.md
drwxr-xr-x  parakeet-tdt-0.6b-v3/    ← Model directory
```

## Troubleshooting

### Model Not Found Error

If you see an error like:
```
FileNotFoundError: [Errno 2] No such file or directory: '/workspace/parakeet-tdt-0.6b-v3/...'
```

This means the model file is not in the expected location. Check:
1. The `parakeet-tdt-0.6b-v3` directory exists in the application folder
2. The model file path matches the structure shown above
3. The Docker volume mount is working (`-v` flag in Docker command)

### Docker Volume Mount

The application mounts the working directory as `/workspace` inside the Docker container:
```python
"-v", f"{WORK_DIR}:/workspace"
```

So `parakeet-tdt-0.6b-v3/` on your host becomes `/workspace/parakeet-tdt-0.6b-v3/` inside the container.

## Next Steps

Once setup is complete, refer to [README.md](README.md) for usage instructions.
