"""
Decode/predict logic for the drone-RF classifier, factored out of predictor.py
so it has no dependency on `kserve` and can be unit-tested directly.

Model encapsulation: `model.onnx` takes raw IQ -- float32 [batch, 2,
config.IQ_WINDOW_SAMPLES], row 0 = I, row 1 = Q -- and returns logits. The
IQ -> spectrogram preprocessing used in training (src/transforms.py) is
baked into the ONNX graph by src/onnx_export.py, so serving needs only
onnxruntime + numpy (no torch).
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnxruntime as ort

from src import config

MODEL_DIR = Path(__file__).parent / "model"
INPUT_NAME = "iq"


def load_session(model_dir: Path = MODEL_DIR) -> ort.InferenceSession:
    return ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])


def load_class_names(model_dir: Path = MODEL_DIR) -> List[str]:
    return json.loads((model_dir / "class_names.json").read_text())


def decode_instance(instance) -> np.ndarray:
    """Decode one request instance into a float32 (2, config.IQ_WINDOW_SAMPLES)
    IQ array, zero-padding short captures and truncating long ones."""
    if isinstance(instance, dict) and "iq_base64" in instance:
        raw = base64.b64decode(instance["iq_base64"])
        flat = np.frombuffer(raw, dtype="<f4")
    else:
        flat = np.asarray(instance, dtype=np.float32)

    if flat.ndim != 1 or flat.size == 0 or flat.size % 2 != 0:
        raise ValueError("Each IQ instance must be a flat, even-length, interleaved [I,Q,I,Q,...] buffer")

    iq = flat.reshape(-1, 2).T.astype(np.float32)  # (2, N): row 0 = I, row 1 = Q
    n = iq.shape[1]
    target_n = config.IQ_WINDOW_SAMPLES
    if n < target_n:
        iq = np.pad(iq, ((0, 0), (0, target_n - n)))
    elif n > target_n:
        iq = iq[:, :target_n]
    return np.ascontiguousarray(iq)


def predict_batch(session: ort.InferenceSession, class_names: List[str], instances: list) -> Dict:
    iq = np.stack([decode_instance(inst) for inst in instances])  # (B, 2, N)
    logits = session.run(None, {INPUT_NAME: iq})[0]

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
