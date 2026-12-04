# Dockerfile — Coalition Market Environment Server
# Deploys to Hugging Face Spaces (Docker SDK)

FROM python:3.11-slim

WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy environment server code
COPY environment/ ./environment/
COPY coalition_market/ ./coalition_market/

# Set environment variables
ENV PORT=7860
ENV MAX_ROUNDS=12
ENV DIFFICULTY=0.5

# Expose port
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')" || exit 1

# Run the environment server
CMD ["python", "-m", "uvicorn", "environment.server:app", "--host", "0.0.0.0", "--port", "7860"]