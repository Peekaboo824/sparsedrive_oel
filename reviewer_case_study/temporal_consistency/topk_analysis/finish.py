#!/usr/bin/env python
import json,subprocess,sys,time
from pathlib import Path
OUT=Path(__file__).resolve().parent

def complete():
 try:
  if not json.loads((OUT/'analysis_complete.json').read_text()).get('finished'):return False
  return all(json.loads((OUT/('progress_'+m+'_worker'+str(w)+'.json')).read_text()).get('finished') for m in ['zeroshot','planning_only','oel'] for w in [0,1])
 except (OSError,ValueError):return False

if __name__=='__main__':
 while not complete():time.sleep(5)
 for script,log in [('summarize_topk.py','summarize.log'),('plot_and_report.py','plot_report.log'),('validate_topk.py','validation.log')]:
  print('RUN',script,flush=True)
  with open(OUT/log,'w') as f:subprocess.run([sys.executable,str(OUT/script)],stdout=f,stderr=subprocess.STDOUT,check=True)
 print('TOP-K EXPERIMENT COMPLETE',flush=True)
