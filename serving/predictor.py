"""
KServe custom predictor for the drone-RF classifier.

Speaks KServe's V1 predict protocol:
    POST /v1/models/drone-rf-classifier:predict
    {"instances": [<instance>, ...]}

Each <instance> is EITHER:
  - a flat JSON list of interleaved floats [I0, Q0, I1, Q1, ...] (simple,
    good for curl/manual testing, ~4x larger over the wire than binary), or
  - {"iq_base64": "<base64 of a little-endian float32 buffer, interleaved
    I0,Q0,I1,Q1,...>"}  (compact -- the recommended format for real traffic)

The pipeline assumes each capture is sampled at config.ASSUMED_SAMPLE_RATE_HZ
-- a documented, overridable assumption (20MHz commercial drone-link channel
bandwidth x 1.2 margin = 24MHz by default; see src/config.py), NOT a
measured property of any real receiver. If your SDR/receiver uses a
different rate, either resample to config.ASSUMED_SAMPLE_RATE_HZ before
sending, or override ASSUMED_CHANNEL_BANDWIDTH_HZ / BANDWIDTH_MARGIN via
environment variables and retrain/re-export the model to match. Captures
shorter than the training window are zero-padded; longer ones are
truncated to the first config.IQ_WINDOW_SAMPLES samples.

Decode/predict logic lives in inference.py (no `kserve` dependency, so it's
unit-testable on its own); this module is just the KServe `Model` wrapper.
"""
from __future__ import annotations

import logging
from typing import Dict, List

from kserve import Model, ModelServer

from src import config
from inference import MODEL_DIR, load_class_names, load_session, predict_batch

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("drone-rf-predictor")


class DroneRFModel(Model):
    def __init__(self, name: str):
        super().__init__(name)
        self.session = None
        self.class_names: List[str] = []
        self.load()

    def load(self) -> None:
        self.session = load_session(MODEL_DIR)
        self.class_names = load_class_names(MODEL_DIR)
        self.ready = True
        log.info("Loaded ONNX model, classes=%s", self.class_names)
        log.info(
            "Assumed sample rate: %.1f MHz (%.1f MHz channel BW x %.2f margin); "
            "window=%d samples (~%.1fms at that rate)",
            config.ASSUMED_SAMPLE_RATE_HZ / 1e6, config.ASSUMED_CHANNEL_BANDWIDTH_HZ / 1e6,
            config.BANDWIDTH_MARGIN, config.IQ_WINDOW_SAMPLES, config.IQ_WINDOW_DURATION_SEC * 1000,
        )

    def predict(self, payload: Dict, headers: Dict[str, str] = None) -> Dict:
        return predict_batch(self.session, self.class_names, payload["instances"])


if __name__ == "__main__":
    model = DroneRFModel("drone-rf-classifier")
    ModelServer().start([model])
