FROM python:3.10-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY cloud_agent/requirements.txt cloud_agent/requirements.txt
RUN --mount=from=ghcr.io/astral-sh/uv:0.13.10,source=/uv,target=/bin/uv \
    uv pip install --system --no-cache -r cloud_agent/requirements.txt

COPY cloud_agent/ cloud_agent/
COPY backend/ backend/
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "cloud_agent.runtime_app:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
