"""
Decode/predict logic for the drone-RF classifier, factored out of predictor.py
so it has no dependency on `kserve` and can be unit-tested directly.

Model encapsulation: the classifier itself is loaded from `model.onnx` (see
the ONNX export in src/train.py) and run via onnxruntime -- a serving-time
artifact independent of the training-time torch/TorchScript version.
Preprocessing (IQ -> spectrogram) still runs through src/transforms.py
(torch-based) so it's byte-for-byte identical between training and serving.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnxruntime as ort
import torch

from src import config
from src.transforms import compute_log_magnitude_spectrogram

MODEL_DIR = Path(__file__).parent / "model"


def load_session(model_dir: Path = MODEL_DIR) -> ort.InferenceSession:
    return ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])


def load_class_names(model_dir: Path = MODEL_DIR) -> List[str]:
    return json.loads((model_dir / "class_names.json").read_text())


def decode_instance(instance) -> torch.Tensor:
    """Decode one request instance into a (2, config.IQ_WINDOW_SAMPLES) IQ tensor,
    zero-padding short captures and truncating long ones."""
    if isinstance(instance, dict) and "iq_base64" in instance:
        raw = base64.b64decode(instance["iq_base64"])
        flat = np.frombuffer(raw, dtype="<f4")
    else:
        flat = np.asarray(instance, dtype=np.float32)

    if flat.ndim != 1 or flat.size == 0 or flat.size % 2 != 0:
        raise ValueError("Each IQ instance must be a flat, even-length, interleaved [I,Q,I,Q,...] buffer")

    iq = flat.reshape(-1, 2).T.copy()  # (2, N): row 0 = I, row 1 = Q
    n = iq.shape[1]
    target_n = config.IQ_WINDOW_SAMPLES
    if n < target_n:
        iq = np.pad(iq, ((0, 0), (0, target_n - n)))
    elif n > target_n:
        iq = iq[:, :target_n]
    return torch.from_numpy(iq)


def predict_batch(session: ort.InferenceSession, class_names: List[str], instances: list) -> Dict:
    specs = torch.stack([compute_log_magnitude_spectrogram(decode_instance(inst)) for inst in instances])
    logits = session.run(None, {"spectrogram": specs.numpy()})[0]

    logits = logits - logits.max(axis=1, keepdims=True)  # numerically stable softmax
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)

    predictions = []
    for p in probs:
        p_list = p.tolist()
        top_idx = max(range(len(p_list)), key=lambda i: p_list[i])
        predictions.append({
            "class": class_names[top_idx],
            "confidence": p_list[top_idx],
            "probabilities": dict(zip(class_names, p_list)),
        })
    return {"predictions": predictions}
