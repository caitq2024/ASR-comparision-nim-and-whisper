#!/bin/bash

echo "=========================================="
echo "Starting ASR Comparison Gradio Interface"
echo "=========================================="
echo ""
echo "Access the interface at: http://localhost:7860"
echo "Or: http://$(hostname -I | awk '{print $1}'):7860"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

cd "$(dirname "$0")"
python3 asr_comparison_gradio.py
