"""Compatibility import for the modular NewsBot implementation."""
import sys
from pathlib import Path
root = str(Path(__file__).resolve().parents[1])
if root not in sys.path: sys.path.insert(0, root)
from src.language_models.summarizer import *
