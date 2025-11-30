# Use NVIDIA CUDA 12.4 base image (compatible with CUDA 12.9)
# Note: CUDA 12.x has forward compatibility, so 12.4 runtime works with 12.9 drivers
FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    wget \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN python3 -m pip install --upgrade pip

# Set working directory
WORKDIR /app

# Install PyTorch with CUDA 12.4 support
# PyTorch 2.x with CUDA 12.4 is compatible with CUDA 12.9 drivers
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install diffusers from source (required for Z-Image support)
RUN pip3 install git+https://github.com/huggingface/diffusers

# Install additional dependencies for Z-Image-Turbo
RUN pip3 install \
    transformers \
    accelerate \
    safetensors \
    gradio \
    huggingface-hub \
    pillow \
    numpy \
    opencv-python-headless

# Create directory for models (will be mounted from host)
RUN mkdir -p /models

# Copy application files
COPY app.py /app/

# Expose Gradio port
EXPOSE 7860

# Set environment variable for model path (points to mounted volume)
ENV MODEL_PATH=/models/Z-Image-Turbo

# Configure Gradio to be accessible from outside the container
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860/ || exit 1

# Run the Gradio application
CMD ["python3", "app.py"]