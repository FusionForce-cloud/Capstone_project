#!/bin/bash

# setup.sh - Complete setup script for Multilingual ASR

echo "🎙️ Setting up Multilingual ASR System"
echo "======================================"

# Check Python version
echo "🐍 Checking Python version..."
python3 --version || { echo "❌ Python 3 not found. Please install Python 3.8+"; exit 1; }

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv multilingual_asr_env || { echo "❌ Failed to create virtual environment"; exit 1; }

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source multilingual_asr_env/bin/activate || { echo "❌ Failed to activate virtual environment"; exit 1; }

# Upgrade pip
echo "⬆️ Upgrading pip..."
pip install --upgrade pip

# Install PyTorch (CPU version - change for GPU if needed)
echo "🔥 Installing PyTorch..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# For GPU support (CUDA 11.8), use this instead:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other requirements
echo "📚 Installing requirements..."
pip install -r requirements.txt

# Install additional packages that might be missing
echo "🔧 Installing additional packages..."
pip install accelerate datasets[audio] jiwer

echo ""
echo "✅ Setup complete!"
echo ""
echo "🚀 To use the system:"
echo "1. Activate environment: source multilingual_asr_env/bin/activate"
echo "2. Train model: python multilingual_asr_complete.py"
echo "3. Run inference: python asr_inference_complete.py"
echo ""
echo "💡 For Google Colab, run: !pip install -r requirements.txt"
