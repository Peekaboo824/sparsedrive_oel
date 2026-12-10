#!/usr/bin/env python
"""Finish reporting once every inference scene and native metric is complete."""
import json,subprocess,sys,time
from pathlib import Path
OUT=Path(__file__).resolve().parent

def complete():
 try:
  metric=json.loads((OUT/'source_metric_validation.json').read_text())
  workers=[json.loads((OUT/('progress_worker'+str(k)+'.json')).read_text()) for k in [0,1]]
  return metric.get('finished') and all(w.get('finished') for w in workers)
 except (OSError,ValueError):return False

if __name__=='__main__':
 while not complete():time.sleep(5)
 for script,log in [('apply_batch_rechecks.py','batch_rechecks.log'),('plot_source_comparison.py','plot.log'),('report_source_comparison.py','report.log'),('validate_source_comparison.py','validation.log')]:
  print('RUN',script,flush=True)
  with open(OUT/log,'w') as f:subprocess.run([sys.executable,str(OUT/script)],stdout=f,stderr=subprocess.STDOUT,check=True)
 print('SOURCE DOMAIN EVALUATION AND FIGURES COMPLETE',flush=True)
