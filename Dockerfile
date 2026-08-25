FROM python:3.11-slim

WORKDIR /app

RUN adduser --disabled-password --gecos "" appuser

# Vertex AI, not Gemini Enterprise — this is the already-tested configuration
ENV GOOGLE_GENAI_USE_VERTEXAI=TRUE
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY autoresearchops/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# ADK's expected layout: /app/agents/<package_name>/
COPY autoresearchops/ /app/agents/autoresearchops/

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# shell form so ${PORT} is expanded at container start, not at build time —
# Cloud Run injects PORT dynamically; 8000 is the fallback for local `docker run`
CMD ["sh", "-c", "adk api_server --with_ui --host=0.0.0.0 --port=${PORT:-8000} /app/agents"]
