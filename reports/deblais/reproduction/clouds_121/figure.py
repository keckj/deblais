"""Regenerate the release 1.2.1 paper figures and tables from the frozen snapshot."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parents[1] / 'performance_121.py'), run_name='__main__')
