# Use lightweight Python base
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy only requirements first (for Docker layer caching)
COPY backend/requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the backend code
COPY backend ./backend
COPY model ./model
COPY frontend.html ./
COPY .env ./

# Expose FastAPI port
EXPOSE 8000

# Run FastAPI with Uvicorn
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
