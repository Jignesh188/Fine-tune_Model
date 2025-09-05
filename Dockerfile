# Use official Python base image
FROM python:3.10

# Set working directory inside container
WORKDIR /app

# Create Hugging Face cache dir with write permissions
RUN mkdir -p /tmp/huggingface && chmod -R 777 /tmp/huggingface

# Set environment variables for Hugging Face cache
ENV HF_HOME=/tmp/huggingface
ENV TRANSFORMERS_CACHE=/tmp/huggingface
ENV HUGGINGFACE_HUB_CACHE=/tmp/huggingface

# Copy all project files into the container
COPY . .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose default port
EXPOSE 7860

# Run the FastAPI server using PORT from env (required for Hugging Face Spaces)
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]