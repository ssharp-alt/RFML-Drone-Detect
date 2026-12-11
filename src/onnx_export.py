"""
Export the classifier to ONNX with IQ -> spectrogram preprocessing baked into
the graph, so the ONNX model takes raw IQ and needs no torch at serving time.

    input  "iq":     float32 [batch, 2, IQ_WINDOW_SAMPLES]  (row 0 = I, row 1 = Q)
    output "logits": float32 [batch, NUM_CLASSES]

The in-graph spectrogram (IQSpectrogram) reproduces
src/transforms.compute_log_magnitude_spectrogram -- the function used during
training -- using only plain ONNX ops (Reshape/MatMul/Sqrt/Log/ReduceMean).
torch.stft on complex input doesn't export to ONNX, so the STFT is written
as a DFT matmul: with hop == win == n_fft and center=False, framing is just a
reshape, and the Hann window and the fftshift are folded into constant
cos/sin matrices. tests/test_onnx_export.py checks it against transforms.py.

Re-export from an existing checkpoint (no retraining needed):
    .venv/Scripts/python.exe -m src.onnx_export --checkpoint checkpoints/best.pt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from . import config
from .model import DroneRFClassifier


class IQSpectrogram(nn.Module):
    """(B, 2, N) IQ -> (B, 1, n_fft, N // n_fft) normalized log-magnitude
    spectrogram, DC-centered. Matches transforms.compute_log_magnitude_spectrogram
    applied per sample."""

    def __init__(self, n_fft: int = config.N_FFT, win_length: int = config.WIN_LENGTH,
                 hop_length: int = config.HOP_LENGTH, eps: float = 1e-6):
        super().__init__()
        if not (n_fft == win_length == hop_length):
            raise ValueError("In-graph STFT requires n_fft == win_length == hop_length (non-overlapping frames)")
        self.n_fft = n_fft
        self.eps = eps

        n = torch.arange(n_fft, dtype=torch.float64)
        # Row i of the matrix is frequency bin (i - n_fft//2): identical (mod n_fft)
        # to torch.fft.fftshift of the natural 0..n_fft-1 bin order.
        k = torch.arange(n_fft, dtype=torch.float64) - n_fft // 2
        theta = 2 * math.pi * k[:, None] * n[None, :] / n_fft          # (K, n)
        window = torch.hann_window(win_length, dtype=torch.float64)    # periodic, same as transforms.py
        # Stored transposed (n, K) so frames (B, T, n) @ mat -> (B, T, K).
        self.register_buffer("cos_w", (torch.cos(theta) * window).T.contiguous().float())
        self.register_buffer("sin_w", (torch.sin(theta) * window).T.contiguous().float())

    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        b = iq.shape[0]
        frames = iq.reshape(b, 2, -1, self.n_fft)                      # (B, 2, T, n)
        i_f, q_f = frames[:, 0], frames[:, 1]
        # (I + jQ) * (cos - j sin)  ->  re = I cos + Q sin,  im = Q cos - I sin
        re = i_f @ self.cos_w + q_f @ self.sin_w                       # (B, T, K)
        im = q_f @ self.cos_w - i_f @ self.sin_w
        mag = torch.sqrt(re * re + im * im)
        log_mag = torch.log(mag + self.eps) * (1.0 / math.log(10.0))   # log10
        log_mag = log_mag.transpose(1, 2)                              # (B, K, T): freq x time, as torch.stft

        count = log_mag.shape[1] * log_mag.shape[2]
        mean = log_mag.mean(dim=(1, 2), keepdim=True)
        centered = log_mag - mean
        std = torch.sqrt((centered * centered).sum(dim=(1, 2), keepdim=True) / (count - 1))  # unbiased, like Tensor.std()
        return (centered / (std + self.eps)).unsqueeze(1)


class IQClassifier(nn.Module):
    """Raw IQ in, logits out: IQSpectrogram followed by the trained CNN."""

    def __init__(self, classifier: DroneRFClassifier, spectrogram: IQSpectrogram | None = None):
        super().__init__()
        self.spectrogram = spectrogram or IQSpectrogram()
        self.classifier = classifier

    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.spectrogram(iq))


def export_iq_onnx(classifier: DroneRFClassifier, path: Path | str,
                   num_samples: int = config.IQ_WINDOW_SAMPLES,
                   spectrogram: IQSpectrogram | None = None) -> None:
    model = IQClassifier(classifier, spectrogram).eval().cpu()
    example = torch.zeros(1, 2, num_samples)
    torch.onnx.export(
        model,
        example,
        str(path),
        input_names=["iq"],
        output_names=["logits"],
        dynamic_axes={"iq": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=config.PROJECT_ROOT / "checkpoints" / "best.pt")
    p.add_argument("--out", type=Path, default=config.PROJECT_ROOT / "checkpoints" / "model.onnx")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    class_names = ckpt.get("class_names") or config.DEFAULT_CLASS_NAMES
    classifier = DroneRFClassifier(num_classes=len(class_names))
    classifier.load_state_dict(ckpt["model_state"])
    classifier.eval()

    export_iq_onnx(classifier, args.out)
    (args.out.parent / "class_names.json").write_text(json.dumps(class_names, indent=2))
    print(f"Exported IQ-input ONNX model to {args.out} (classes: {class_names})")


if __name__ == "__main__":
    main()
