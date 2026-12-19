"""Training-time SGLang patches (see ``sitecustomize.py`` in this folder).

The folder itself, not this package, is what matters: put :data:`PATCH_DIR` first on ``PYTHONPATH`` of
each SGLang server process and Python loads ``sitecustomize.py`` at start-up.
"""
from pathlib import Path

PATCH_DIR = Path(__file__).resolve().parent
