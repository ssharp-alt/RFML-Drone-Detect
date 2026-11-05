"""Validates the ONNX export path used by src/train.py and loaded by
serving/inference.py: the exported graph must match the live torch model's
output exactly, and must accept a dynamic batch size (KServe can batch
multiple instances into one request)."""
from __future__ import annotations

import numpy as np
import onnxruntime as ort
import torch

from src.model import DroneRFClassifier


def _export(model: torch.nn.Module, example_input: torch.Tensor, path):
    torch.onnx.export(
        model,
        example_input,
        str(path),
        input_names=["spectrogram"],
        output_names=["logits"],
        dynamic_axes={"spectrogram": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def test_onnx_matches_torch_output(tmp_path):
    model = DroneRFClassifier(num_classes=3).eval()
    example_input = torch.randn(1, 1, 32, 4)
    onnx_path = tmp_path / "model.onnx"
    _export(model, example_input, onnx_path)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = session.run(None, {"spectrogram": example_input.numpy()})[0]

    with torch.no_grad():
        torch_out = model(example_input).numpy()

    assert np.abs(onnx_out - torch_out).max() < 1e-5


def test_onnx_supports_dynamic_batch(tmp_path):
    model = DroneRFClassifier(num_classes=3).eval()
    onnx_path = tmp_path / "model.onnx"
    _export(model, torch.randn(1, 1, 32, 4), onnx_path)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    batch = torch.randn(5, 1, 32, 4)
    out = session.run(None, {"spectrogram": batch.numpy()})[0]
    assert out.shape == (5, 3)
