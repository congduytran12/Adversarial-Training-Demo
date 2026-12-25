FROM python:3.10-slim

WORKDIR /app

# git is needed to install robustbench / autoattack from GitHub
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# The CPU PyTorch index has no usable metadata for some small packages (typing-extensions, flit_core),
# so install torch's plain dependencies from PyPI first, then torch itself from the CPU-only index.
# This also keeps requirements.txt from pulling the large CUDA build.
RUN pip install --no-cache-dir typing-extensions filelock networkx jinja2 fsspec sympy mpmath markupsafe numpy pillow && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY app.py fast_at.py ./
COPY examples ./examples

# RobustBench downloads model weights here on first use. Mount a volume to keep them between runs:
#   docker run -p 7860:7860 -v adv-models:/app/models adversarial-training-demo
ENV MODEL_DIR=/app/models
RUN mkdir -p /app/models
VOLUME /app/models

EXPOSE 7860

ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

CMD ["python", "app.py"]
