"""serving/inference.py is imported as a flat top-level module (that's how
the Docker image lays it out -- see serving/Dockerfile's COPY step, which
flattens serving/*.py into /app/ alongside src/), so tests mirror that by
putting serving/ on sys.path rather than importing it as a package."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "serving"))
