FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GRADIO_SERVER_NAME=0.0.0.0

COPY pyproject.toml README.md ./
COPY src ./src
COPY docs ./docs
RUN pip install --no-cache-dir .

# Data, model and results are mounted as volumes, never baked into the image.
EXPOSE 7860
CMD ["python", "-m", "fraud_investigator.ui.app"]
