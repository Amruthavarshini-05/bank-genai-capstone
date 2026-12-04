FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SERVICE_NAME=ai-assistant-service \
    TIKTOKEN_CACHE_DIR=/app/.tiktoken PROMPTS_DIR=/app/prompts
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Pre-download the tokenizer so the container does not need it at runtime
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
COPY app ./app
RUN useradd -u 10001 -m appuser && mkdir -p /data /app/prompts && chown -R appuser /data /app/.tiktoken
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=12 CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=2).status==200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
