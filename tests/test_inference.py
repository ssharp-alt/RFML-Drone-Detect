"""Tests for serving/inference.py -- the kserve-free decode/predict logic
behind the KServe predictor. Covers the request-decoding contract (padding,
truncation, base64 vs. flat-list, malformed input) and a full predict_batch
pass through a real (small) ONNX-exported model."""
from __future__ import annotations

import base64
import json

import numpy as np
import pytest
import torch

import inference
from src import config
from src.model import DroneRFClassifier


def test_decode_flat_list_exact_length():
    n = config.IQ_WINDOW_SAMPLES
    flat = [float(i) for i in range(6)]  # 3 IQ pairs, well under target
    iq = inference.decode_instance(flat)
    assert iq.shape == (2, n)
    assert torch.equal(iq[:, :3], torch.tensor([[0.0, 2.0, 4.0], [1.0, 3.0, 5.0]]))
    assert torch.all(iq[:, 3:] == 0)  # zero-padded


def test_decode_base64():
    raw = np.array([1.0, 2.0, 3.0, 4.0], dtype="<f4").tobytes()
    instance = {"iq_base64": base64.b64encode(raw).decode("ascii")}
    iq = inference.decode_instance(instance)
    assert iq.shape == (2, config.IQ_WINDOW_SAMPLES)
    assert torch.allclose(iq[:, :2], torch.tensor([[1.0, 3.0], [2.0, 4.0]]))


def test_decode_truncates_long_capture():
    n = config.IQ_WINDOW_SAMPLES
    flat = [0.0] * (2 * (n + 100))
    iq = inference.decode_instance(flat)
    assert iq.shape == (2, n)


def test_decode_rejects_odd_length():
    with pytest.raises(ValueError):
        inference.decode_instance([1.0, 2.0, 3.0])


def test_decode_rejects_empty():
    with pytest.raises(ValueError):
        inference.decode_instance([])


def test_predict_batch_end_to_end(tmp_path):
    class_names = ["A", "B", "C"]
    model = DroneRFClassifier(num_classes=len(class_names)).eval()
    example_input = torch.zeros(1, 1, config.N_FFT, config.IQ_WINDOW_SAMPLES // config.HOP_LENGTH)
    model_dir = tmp_path
    torch.onnx.export(
        model, example_input, str(model_dir / "model.onnx"),
        input_names=["spectrogram"], output_names=["logits"],
        dynamic_axes={"spectrogram": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    (model_dir / "class_names.json").write_text(json.dumps(class_names))

    session = inference.load_session(model_dir)
    loaded_names = inference.load_class_names(model_dir)
    assert loaded_names == class_names

    rng = np.random.default_rng(0)
    flat = rng.standard_normal(2 * config.IQ_WINDOW_SAMPLES).astype(np.float32).tolist()
    result = inference.predict_batch(session, loaded_names, [flat])

    assert len(result["predictions"]) == 1
    pred = result["predictions"][0]
    assert pred["class"] in class_names
    assert 0.0 <= pred["confidence"] <= 1.0
    assert set(pred["probabilities"]) == set(class_names)
    assert abs(sum(pred["probabilities"].values()) - 1.0) < 1e-4
