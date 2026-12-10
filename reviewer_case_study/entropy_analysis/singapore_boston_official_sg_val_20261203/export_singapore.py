"""Reuse the original read-only exporter with only cohort and destination changed."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import export_logits
export_logits.OUT=HERE
export_logits.CONFIG=HERE/'singapore_config.py'
if __name__=='__main__':export_logits.main()
