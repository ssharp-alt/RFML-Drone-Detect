# Build from the project root:
#   docker build -f serving/Dockerfile -t drone-rf-classifier:latest .
# Requires checkpoints/model.onnx and checkpoints/class_names.json to
# already exist (i.e. run `python -m src.train` to completion first).
FROM python:3.11-slim

WORKDIR /app

COPY serving/requirements.txt /app/serving/requirements.txt
# torch is only needed here for IQ -> spectrogram preprocessing
# (src/transforms.py, torch.stft) -- the classifier itself runs via
# onnxruntime, not torch, so model inference doesn't need a GPU-capable or
# training-matched torch build.
RUN pip install --no-cache-dir "torch>=2.2" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/serving/requirements.txt

# Only the shared preprocessing/config modules -- not the training-only
# pieces (remote_zip, shard_cache, dataset, train) or their extra deps.
COPY src/__init__.py src/config.py src/transforms.py /app/src/
COPY serving/predictor.py serving/inference.py /app/

RUN mkdir -p /app/model
COPY checkpoints/model.onnx checkpoints/class_names.json /app/model/

ENV PYTHONPATH=/app
EXPOSE 8080
ENTRYPOINT ["python", "predictor.py"]
