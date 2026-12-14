# For Hugging Face Spaces (Docker SDK) or any container host.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Build and cache the scored data at image build time so the app starts fast.
RUN python -c "from agent import load_dataset; load_dataset()"
ENV PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "gunicorn app:server -b 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 180"]
