#!/usr/bin/env python
import json,subprocess,sys,time
from pathlib import Path
OUT=Path(__file__).resolve().parent

def ready():
 try:
  return json.loads((OUT/'native_complete.json').read_text())['finished'] and json.loads((OUT/'continuous_complete.json').read_text())['finished'] and all(json.loads((OUT/('progress_'+m+'_worker'+str(w)+'.json')).read_text())['finished'] for m in ['zeroshot','planning_only','oel'] for w in [0,1])
 except (OSError,ValueError):return False

if __name__=='__main__':
 while not ready():time.sleep(5)
 for script,log in [('summarize_results.py','summarize.log'),('plot_and_report.py','plot_report.log'),('validate_results.py','validation.log')]:
  print('RUN',script,flush=True)
  with open(OUT/log,'w') as f:subprocess.run([sys.executable,str(OUT/script)],stdout=f,stderr=subprocess.STDOUT,check=True)
 print('MODEL INTERNAL CONSISTENCY COMPLETE',flush=True)
