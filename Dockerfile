# morgoth 0.0.10 - RetinaFace (torch) + VGG-Face (TensorFlow/deepface) on one NVIDIA T4.
#
# Stack (see README "Decisions and risks"):
#   Python 3.11, torch 2.8.0 (CUDA 12.8, cuDNN 9.10; has sm_75 kernels for T4),
#   TensorFlow 2.21.0 + tf-keras 2.21.0 using the SAME pip-installed CUDA/cuDNN libraries,
#   deepface 0.0.99, OpenCV 4.10.0.84 (the version 0.0.9 actually used - it decides the
#   eye-alignment rotation and therefore the embeddings), numpy 2.0.2.
# Every package is pinned in requirements.lock and installed with --no-deps, so a rebuild next
# month produces the same environment (0.0.9 silently drifted to TF 2.21 / Keras 3 / OpenCV 5).

FROM python:3.11.11-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock \
 && python -c "import torch, tensorflow, cv2, numpy, deepface, batch_face; \
assert cv2.__version__ == '4.10.0', cv2.__version__; \
assert 'sm_75' in torch.cuda.get_arch_list(), torch.cuda.get_arch_list(); \
print('torch', torch.__version__, 'tf', tensorflow.__version__, 'cv2', cv2.__version__, 'numpy', numpy.__version__)"

# --- weights baked into the image: no downloads at runtime -------------------------------------
# VGG-Face weights (same file deepface 0.0.9 downloaded on first request), verified by sha256.
ENV DEEPFACE_HOME=/opt/deepface
RUN mkdir -p /opt/deepface/.deepface/weights \
 && python -c "import hashlib, urllib.request; \
p='/opt/deepface/.deepface/weights/vgg_face_weights.h5'; \
urllib.request.urlretrieve('https://github.com/serengil/deepface_models/releases/download/v1.0/vgg_face_weights.h5', p); \
h=hashlib.sha256(open(p,'rb').read()).hexdigest(); \
assert h=='759266b9614d0fd5d65b97bf716818b746cc77ab5944c7bffc937c6ba9455d8c', h"

# RetinaFace + landmark checkpoints (torch hub layout: <hub dir>/checkpoints/*.pth).
# NOTE: *.pth is git-ignored - these files must exist in your build context (see README).
COPY models ./models
RUN cd models/checkpoints && printf '%s\n' \
    "2979b33ffafda5d74b6948cd7a5b9a7a62f62b949cef24e95fd15d2883a65220  mobilenet0.25_Final.pth" \
    "826b3c902e70e1eeb177f35c73198af0714f74502fe7bd3cdea42e847b1ca30f  mobilenet_224_model_best_gdconv_external.pth" \
    | sha256sum -c -

# --- runtime user + writable cache locations for uid 5001 --------------------------------------
RUN useradd --no-log-init -m -u 5001 ptdocker \
 && mkdir -p /tmp/morgoth/matplotlib /tmp/morgoth/cache /tmp/morgoth/keras /tmp/morgoth/nv-compute-cache \
 && chown -R 5001 /tmp/morgoth /home/ptdocker

ENV HOME=/home/ptdocker \
    TORCH_HOME=/app/models \
    TORCH_HUB_DIR=/app/models \
    MPLCONFIGDIR=/tmp/morgoth/matplotlib \
    XDG_CACHE_HOME=/tmp/morgoth/cache \
    KERAS_HOME=/tmp/morgoth/keras \
    CUDA_CACHE_PATH=/tmp/morgoth/nv-compute-cache \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_FORCE_GPU_ALLOW_GROWTH=true \
    DEEPFACE_LOG_LEVEL=40 \
    # the NVIDIA runtime only mounts libcuda when "compute" is requested; non-CUDA base images
    # do not set this, and Kubernetes device plugins do not add it
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    # TensorFlow uses the CUDA/cuDNN wheels that torch brought in (one copy, one version)
    LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:/usr/local/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:/usr/local/lib/python3.11/site-packages/nvidia/cuda_cupti/lib:/usr/local/lib/python3.11/site-packages/nvidia/cufft/lib:/usr/local/lib/python3.11/site-packages/nvidia/curand/lib:/usr/local/lib/python3.11/site-packages/nvidia/cusolver/lib:/usr/local/lib/python3.11/site-packages/nvidia/cusparse/lib:/usr/local/lib/python3.11/site-packages/nvidia/nvjitlink/lib:/usr/local/lib/python3.11/site-packages/nvidia/nccl/lib \
    API_TIMEOUT=1800

RUN for d in $(echo "$LD_LIBRARY_PATH" | tr ':' ' '); do test -d "$d" || { echo "missing $d"; exit 1; }; done

# --- application --------------------------------------------------------------------------------
COPY morgoth ./morgoth
COPY main.py golden_test.py bench.py ./
COPY tests ./tests
RUN chown -R 5001 /app/tests

USER 5001

EXPOSE 8000

# Single uvicorn process (routing only); inference runs in WORKERS supervised worker processes.
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port 8000 --timeout-keep-alive $API_TIMEOUT --no-access-log"]
