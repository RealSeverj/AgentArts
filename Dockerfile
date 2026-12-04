FROM python:3.10-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY requirements-agent.txt requirements-agentarts.txt ./
COPY agent/runtime/requirements.txt agent/runtime/
RUN --mount=from=ghcr.io/astral-sh/uv:0.13.10,source=/uv,target=/bin/uv \
    uv pip install --system --no-cache -r requirements-agentarts.txt

COPY agentarts_runtime.py ./
COPY agent/runtime/ agent/runtime/
COPY inference/ inference/
COPY knowledge_base/ knowledge_base/
COPY examples/ examples/
COPY inference_runtime/local_gpu/retina_public_sample_proxy.jpg inference_runtime/local_gpu/
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "agentarts_runtime:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
