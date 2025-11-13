FROM python:3.12-slim
LABEL maintainer="Hugging Face"
LABEL repository="transformers"

ARG DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    git \
    build-essential \
    ffmpeg \
    libsndfile1-dev \
    tesseract-ocr \
    espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /workspace

# Copy repository code
COPY . /workspace/transformers/

# Upgrade pip
RUN python -m pip install --no-cache-dir --upgrade pip

# Install transformers with testing extras
# Using editable install for development flexibility
RUN cd /workspace/transformers && \
    python -m pip install --no-cache-dir -e ".[testing,torch,torch-vision]" && \
    python -m pip install --no-cache-dir torchcodec

# Set PYTHONPATH to ensure transformers is recognized
ENV PYTHONPATH=/workspace/transformers/src:$PYTHONPATH

# Default working directory for running commands
WORKDIR /workspace/transformers

# Default command: interactive bash shell
CMD ["/bin/bash"]
