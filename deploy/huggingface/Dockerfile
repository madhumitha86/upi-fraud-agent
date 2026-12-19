# Hugging Face Space: builds the app straight from the GitHub repo.
# Copy this file (and README.md from this folder) into a new Docker Space.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# Change this number to force the Space to pull the latest code from GitHub on the next build.
ARG CODE_VERSION=1
RUN git clone --depth 1 https://github.com/madhumitha86/upi-fraud-agent.git .
RUN pip install --no-cache-dir -r requirements.txt
# Generate and score the synthetic data once, at build time, so the app starts fast.
RUN python -c "from agent import load_dataset; load_dataset()" && chmod -R a+rX /app
EXPOSE 7860
CMD ["gunicorn", "app:server", "-b", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "180"]
