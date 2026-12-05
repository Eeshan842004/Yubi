import os
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hypothesis import settings  # noqa: E402

settings.register_profile("ci", derandomize=True, deadline=None, max_examples=150, print_blob=True)
settings.load_profile("ci")
os.environ.setdefault("OMP_NUM_THREADS", "1")
