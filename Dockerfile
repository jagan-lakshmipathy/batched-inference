
# Stage 1: Extract Triton server files
FROM nvcr.io/nvidia/tritonserver:22.12-py3 AS triton

# Stage 2: Your base CUDA + Ubuntu + PyTorch etc.
FROM nvidia/cuda:11.8.0-devel-ubuntu20.04


ENV DEBIAN_FRONTEND=noninteractive
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /workspace
COPY  ./VAP-internal_battery  /workspace/

RUN apt-get update && \
    apt-get install -y software-properties-common && \
    add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y \
        python3.10 \
        python3.10-dev \
        python3.10-distutils \
        python3.10-venv \
        curl \
        git \
        cmake \
        sudo \
        wget \
        build-essential \
        libgl1 \
        libglib2.0-0 && \
    ln -sf /usr/bin/python3.10 /usr/bin/python && \
    curl -sS https://bootstrap.pypa.io/get-pip.py | python && \
    ln -sf /usr/local/bin/pip /usr/bin/pip && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*


# Install required system dependencies
# Install GStreamer-related and PyGObject build dependencies (no python3-gi)
RUN apt-get update && apt-get install -y \
    libglib2.0-dev \
    libgirepository1.0-dev \
    libcairo2-dev \
    gir1.2-gstreamer-1.0 \
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    pkg-config \
    python3.10-dev \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

RUN pip install --no-binary=:all: PyGObject==3.44.1

# Upgrade pip and install basic Python build tools
RUN python -m pip install --upgrade pip wheel ninja

# ✅ Fix setuptools + packaging compatibility BEFORE PyTorch install
RUN pip install --no-cache-dir setuptools==70.0.0 packaging>=22.0

# Install Python dependencies
RUN pip install --upgrade pip && pip install \
    numpy \
    pycairo 
    
COPY cudnn-linux-x86_64-8.5.0.96_cuda11-archive.tar.xz /tmp/
RUN tar -xvf /tmp/cudnn-linux-x86_64-8.5.0.96_cuda11-archive.tar.xz -C /tmp && \
    cp -P /tmp/cudnn-linux-x86_64-8.5.0.96_cuda11-archive/include/* /usr/local/cuda/include/ && \
    cp -P /tmp/cudnn-linux-x86_64-8.5.0.96_cuda11-archive/lib/* /usr/local/cuda/lib64/ && \
    ldconfig && \
    rm -rf /tmp/cudnn*
ENV CUDNN_DIR=/home/atharva/cudnn-linux-x86_64-8.5.0.96_cuda11-archive
ENV LD_LIBRARY_PATH=$CUDNN_DIR/lib:$LD_LIBRARY_PATH

# Install PyTorch 2.0.0 + CUDA 11.8 and torchvision 0.15.1 + torchaudio 2.0.1
RUN pip install --no-cache-dir torch==2.0.0+cu118 torchvision==0.15.1+cu118 torchaudio==2.0.1+cu118 --index-url https://download.pytorch.org/whl/cu118

RUN pip install --ignore-installed PyYAML
RUN pip install opencv-python

RUN pip install loguru && \
    pip install paddlepaddle-gpu paddle2onnx==1.0.9 onnx onnxruntime-gpu==1.14.1

RUN pip install --no-cache-dir openxlab==0.1.2 requests==2.28.2 pandas==1.5.3 \
    numpy==1.24.4 matplotlib==3.7.2 tqdm==4.65.0 packaging>=22.0 pytz==2023.3 rich==13.4.2 \
    networkx==3.1 jupyterlab notebook ipykernel

# Set environment variables for CUDA
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Download and install Triton client libraries (v2.34.0) from official release
RUN curl -L -o /tmp/triton_clients.tar.gz https://github.com/triton-inference-server/server/releases/download/v2.34.0/v2.34.0_ubuntu2004.clients.tar.gz && \
    mkdir /tmp/v2.34.0 && \
    tar -xzf /tmp/triton_clients.tar.gz -C /tmp/v2.34.0 && \
    pip install /tmp/v2.34.0/python/tritonclient-2.34.0-py3-none-manylinux1_x86_64.whl && \
    pip install "tritonclient[http]" && \
    pip install gevent requests urllib3 && \
    rm -rf /tmp/triton_clients.tar.gz /tmp/v2.34.0

# ✅ Copy Triton server files from Stage 1
COPY --from=triton /opt/tritonserver /opt/tritonserver

# Copy libdcgm.so.2 from Triton image
COPY --from=triton /usr/lib/x86_64-linux-gnu/libdcgm.so.2 /usr/lib/x86_64-linux-gnu/

# Add Triton to PATH and LD_LIBRARY_PATH
ENV PATH="/opt/tritonserver/bin:${PATH}"
ENV LD_LIBRARY_PATH="/opt/tritonserver/lib:${LD_LIBRARY_PATH}"

# Set the working directory
WORKDIR /workspace

# Copy your model implementation into the Triton model repository structure
COPY video_data/ /workspace/video_data/


# Expose port for JupyterLab
EXPOSE 8888

# Set Triton to use the model repository
CMD ["tritonserver", "--model-repository=/models"]
