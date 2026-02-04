FROM debian:bookworm-slim AS builder

# 1. 替换 Debian APT 镜像源（使用清华大学镜像源）
RUN sed -i 's/deb.debian.org/mirrors.tuna.tsinghua.edu.cn/g' /etc/apt/sources.list.d/debian.sources

RUN apt-get update && \
    apt-get install -y curl git python3 python3-pip python3-venv && \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

WORKDIR /Whisper-WebUI

COPY requirements.txt .

# 2. 优化 Pip 镜像源（使用清华大学镜像源）并设置环境变量
RUN python3 -m venv venv && \
    . venv/bin/activate && \
    pip install -U pip && \
    pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple && \
    pip install -U -r requirements.txt


# ================= Stage 2: Runtime =================
FROM debian:bookworm-slim AS runtime

# 3. 再次替换运行环境的 APT 镜像源
RUN sed -i 's/deb.debian.org/mirrors.tuna.tsinghua.edu.cn/g' /etc/apt/sources.list.d/debian.sources

RUN apt-get update && \
    apt-get install -y curl ffmpeg python3 && \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

WORKDIR /Whisper-WebUI

COPY . .
COPY --from=builder /Whisper-WebUI/venv /Whisper-WebUI/venv

VOLUME [ "/Whisper-WebUI/models" ]
VOLUME [ "/Whisper-WebUI/outputs" ]

# 4. 关键环境变量优化
# - 设置 PATH
# - 设置 Hugging Face 镜像站，防止模型下载失败
# - 修正 LD_LIBRARY_PATH (根据实际路径调整，如果是 venv，通常在 site-packages 下)
ENV PATH="/Whisper-WebUI/venv/bin:$PATH" \
    HF_ENDPOINT="https://hf-mirror.com" \
    PYTHONUNBUFFERED=1

# 自动定位 CUDA/cuDNN 库路径（针对 NVIDIA 依赖）
ENV LD_LIBRARY_PATH=/Whisper-WebUI/venv/lib/python3.11/site-packages/nvidia/cublas/lib:/Whisper-WebUI/venv/lib/python3.11/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH

ENTRYPOINT [ "python", "app.py" ]
