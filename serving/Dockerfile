# Build from the project root:
#   docker build -f serving/Dockerfile -t drone-rf-classifier:latest .
# Requires checkpoints/model.onnx and checkpoints/class_names.json to
# already exist (run `python -m src.train` to completion, or re-export an
# existing checkpoint with `python -m src.onnx_export`).
FROM python:3.11-slim

WORKDIR /app

# No torch: model.onnx takes raw IQ and includes the spectrogram
# preprocessing in-graph (see src/onnx_export.py), so onnxruntime + numpy
# is all serving needs.
COPY serving/requirements.txt /app/serving/requirements.txt
RUN pip install --no-cache-dir -r /app/serving/requirements.txt

# Only config.py (stdlib-only) is needed, for IQ_WINDOW_SAMPLES.
COPY src/__init__.py src/config.py /app/src/
COPY serving/predictor.py serving/inference.py /app/

RUN mkdir -p /app/model
COPY checkpoints/model.onnx checkpoints/class_names.json /app/model/

ENV PYTHONPATH=/app
EXPOSE 8080
ENTRYPOINT ["python", "predictor.py"]
