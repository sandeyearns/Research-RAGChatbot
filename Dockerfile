# Research RAGChat - one container = FastAPI backend + the HTML/CSS/JS chat page
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data \
    EMBED_CACHE_DIR=/app/.cache/fastembed

WORKDIR /app

# FAISS needs this small system library
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 1) Python libraries (this layer is cached, so rebuilds are fast)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) Download the MiniLM embedding model now, so the first upload is fast
RUN python -c "from fastembed import TextEmbedding; \
    TextEmbedding('sentence-transformers/all-MiniLM-L6-v2', \
    cache_dir='/app/.cache/fastembed')"

# 3) Our code
COPY app ./app
COPY frontend ./frontend
COPY sample ./sample

# Folder where papers' FAISS indexes are saved
RUN mkdir -p /app/data && chmod -R 777 /app/data

EXPOSE 8000

# Render gives the port in $PORT. On your PC it falls back to 8000.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]




# # ----------------------------------------------
# # 📦 Image Name: sandeshsbd/insurance-premium-predicter-api
# # 🧱 Build: docker build -t sandeshsbd/insurance-premium-predicter-api .
# # 🔐 Login: docker login
# # ☁️ Push: docker push sandeshsbd/insurance-premium-predicter-api
# # ⬇️ Pull: docker pull sandeshsbd/insurance-premium-predicter-api
# # 🚀 Run: docker run -d -p 8000:8000 sandeshsbd/insurance-premium-predicter-api
# # ----------------------------------------------



# # Use Python 3.11 base image
# FROM python:3.11-slim

# # Set working directory in Docker
# WORKDIR /app

# # Copy requirements and install dependencies
# COPY requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt

# # Copy rest of application code
# COPY . .

# # Expose the application port
# EXPOSE 8000

# # Command to start FastAPI application
# CMD ["uvicorn", "ml_api_backend_app:app", "--host", "0.0.0.0", "--port", "8000"]
