# Host image for VGGT-μ: visual odometry in onnxruntime (vggt_mu/) and the RK3588 export and conversion
# (vggt_rk3588/). Build from the repo root: docker build -f artifacts/Dockerfile .
#   python                /opt/vggt_mu: requirement.txt, vggt-mu, onnx and onnxsim (CPU torch and onnxruntime)
#   /opt/rknn/bin/python  rknn-toolkit2, for vggt_rk3588/convert_rknn.py; it pins torch<=2.4 and onnx<=1.18
# The repo is mounted at /work at run time; the VGGT-μ weights download to $TORCH_HOME on first use.
FROM python:3.12-slim

ARG VGGT_MU_COMMIT=bac06590cdd83a78b56551b8b92dfab8e16d231b
ARG RKNN_TOOLKIT2_VERSION=2.5.0

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirement.txt /tmp/requirement.txt
RUN python -m venv /opt/vggt_mu \
    && /opt/vggt_mu/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.12.0 \
    && /opt/vggt_mu/bin/pip install --no-cache-dir -r /tmp/requirement.txt numpy==1.26.4 onnx==1.21.0 onnxsim==0.6.3 \
        onnxruntime==1.22.0 "vggtmu @ git+https://github.com/davnords/vggt-mu@${VGGT_MU_COMMIT}"

RUN python -m venv /opt/rknn \
    && /opt/rknn/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.4.0 \
    && /opt/rknn/bin/pip install --no-cache-dir rknn-toolkit2==${RKNN_TOOLKIT2_VERSION}

# USER and HOME let `docker run -u $(id -u):$(id -g)` work without a passwd entry (torch looks the user name up).
ENV PATH=/opt/vggt_mu/bin:$PATH \
    TORCH_HOME=/cache/torch \
    USER=easydeepvo \
    HOME=/tmp \
    PYTHONUNBUFFERED=1
WORKDIR /work
