# ============================================================
# AAROGYA-DHRUVA — Docker Configuration
# ============================================================
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies needed for OpenCV, FAISS, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libopenblas-dev \
    libglib2.0-0 \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY api/ ./api/
COPY xai/ ./xai/
COPY models/ ./models/
COPY rag/ ./rag/
COPY data/ ./data/

# Environment variables
ENV OFFLINE_MODE=true
ENV PORT=8000

# Expose API port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
