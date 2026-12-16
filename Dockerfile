FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

# Research tool: bind inside your own network, do not expose publicly.
EXPOSE 8000
CMD ["uvicorn", "captcha_lab.api:app", "--host", "0.0.0.0", "--port", "8000"]
