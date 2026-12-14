"""Path setup shared by the scripts of inspection_probe (each script puts this folder on sys.path and imports it).

Puts scripts/ (the repository's `common` package) and every role subfolder on sys.path, so any module imports any
other by its bare name (`import eq_extract_v3`, `import fast_core`, ...) wherever it lives.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent            # scripts/research/inspection_probe
ROOT = HERE.parents[2]                            # repository root
DATA = HERE/'data'                                # cad_faces.json (CAD face equations, from extract/cad_faces_dump.py)
SUBDIRS = ('fast', 'extract', 'model', 'plots', 'early')

for _p in [ROOT/'scripts']+[HERE/d for d in reversed(SUBDIRS)]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
