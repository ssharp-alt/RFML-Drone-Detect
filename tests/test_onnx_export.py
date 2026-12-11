"""Validates the IQ-input ONNX export (src/onnx_export.py) used by
src/train.py and loaded by serving/inference.py:
  - the in-graph spectrogram matches src/transforms.py (what training used),
  - the exported ONNX graph matches the torch pipeline
    (transforms.py -> classifier) end to end,
  - it accepts a dynamic batch size (KServe can batch several instances)."""
from __future__ import annotations

import numpy as np
import onnxruntime as ort
import pytest
import torch

from src import config
from src.model import DroneRFClassifier
from src.onnx_export import IQSpectrogram, export_iq_onnx
from src.transforms import compute_log_magnitude_spectrogram

SMALL_FFT = 64
SMALL_N = SMALL_FFT * 16


def _small_spec() -> IQSpectrogram:
    return IQSpectrogram(n_fft=SMALL_FFT, win_length=SMALL_FFT, hop_length=SMALL_FFT)


def _ref(iq: torch.Tensor, n_fft: int) -> torch.Tensor:
    return compute_log_magnitude_spectrogram(iq, n_fft=n_fft, win_length=n_fft, hop_length=n_fft)


def _tone_iq(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n, dtype=torch.float32)
    return torch.stack([torch.cos(0.3 * t), torch.sin(0.3 * t)]) + 0.1 * torch.randn(2, n, generator=g)


def test_in_graph_spectrogram_matches_transforms_small():
    iq = _tone_iq(SMALL_N)
    expected = _ref(iq, SMALL_FFT)
    got = _small_spec()(iq.unsqueeze(0))[0]
    assert got.shape == expected.shape
    assert (got - expected).abs().max() < 1e-3


def test_in_graph_spectrogram_matches_transforms_full_size():
    iq = _tone_iq(config.IQ_WINDOW_SAMPLES)
    expected = compute_log_magnitude_spectrogram(iq)
    got = IQSpectrogram()(iq.unsqueeze(0))[0]
    assert got.shape == expected.shape == (1, config.N_FFT, config.IQ_WINDOW_SAMPLES // config.HOP_LENGTH)
    assert (got - expected).abs().max() < 5e-3


def test_in_graph_spectrogram_rejects_overlapping_frames():
    with pytest.raises(ValueError):
        IQSpectrogram(n_fft=64, win_length=64, hop_length=32)


def test_onnx_matches_torch_pipeline(tmp_path):
    classifier = DroneRFClassifier(num_classes=3).eval()
    onnx_path = tmp_path / "model.onnx"
    export_iq_onnx(classifier, onnx_path, num_samples=SMALL_N, spectrogram=_small_spec())

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["iq"]

    iq = _tone_iq(SMALL_N)
    onnx_out = session.run(None, {"iq": iq.unsqueeze(0).numpy()})[0]
    with torch.no_grad():
        torch_out = classifier(_ref(iq, SMALL_FFT).unsqueeze(0)).numpy()
    assert np.abs(onnx_out - torch_out).max() < 1e-3


def test_onnx_supports_dynamic_batch(tmp_path):
    classifier = DroneRFClassifier(num_classes=3).eval()
    onnx_path = tmp_path / "model.onnx"
    export_iq_onnx(classifier, onnx_path, num_samples=SMALL_N, spectrogram=_small_spec())

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    batch = np.stack([_tone_iq(SMALL_N, seed=s).numpy() for s in range(5)])
    out = session.run(None, {"iq": batch})[0]
    assert out.shape == (5, 3)
    single = session.run(None, {"iq": batch[2:3]})[0]
    assert np.abs(out[2] - single[0]).max() < 1e-4  # per-sample normalization: batch members independent
