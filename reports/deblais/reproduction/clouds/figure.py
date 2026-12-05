"""Regenerate the paper figures and tables from the frozen snapshot."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parents[1] / 'performance.py'), run_name='__main__')
