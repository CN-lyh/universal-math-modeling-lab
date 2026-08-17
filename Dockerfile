# 通用数学建模平台 · 在线部署镜像
# 适用于 HuggingFace Spaces（Docker）/ Render / Railway / 任意 Docker 平台
#
# 部署要求：
#   1. 必须设置环境变量 MMR_PASSWORD（公网无认证服务不安全，README 有说明）
#   2. HF Spaces 使用 $PORT（默认 7860）；其他平台用 8000 时显式设置 PORT
FROM python:3.11-slim

# 中文字体：引擎报告 PNG（matplotlib）在无 CJK 字体的镜像中会显示方块
RUN apt-get update && apt-get install -y --no-install-recommends \
        fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 先装依赖（利用层缓存），再拷贝代码
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# HF Spaces 运行时只有 /data、/cache、/tmp 可写：
#   - jobs/（运行产物）软链到持久目录 /data/jobs
#   - matplotlib 字体缓存放到 /cache/matplotlib
ENV MPLCONFIGDIR=/cache/matplotlib \
    PYTHONUNBUFFERED=1

EXPOSE 7860
CMD ["sh", "-c", "mkdir -p /data/jobs /cache/matplotlib && ln -sfn /data/jobs /app/jobs && python web_app.py --host 0.0.0.0 --port ${PORT:-7860}"]
