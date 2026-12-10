#!/usr/bin/env python
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
OUT=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(OUT/'output_mode_interventions.csv')))
cases=['7604e0f172d94493ae80b31770f6550d','028a3f3a237e469cb099f6d9c8e7f2f4']
methods=['planning_only','oel'];fig,axes=plt.subplots(1,2,figsize=(11,5.3));values=[]
for ax,t in zip(axes,cases):
 matrix=np.array([[float(next(r['L2'] for r in rows if r['sample_token']==t and r['candidate_model']==c and r['mode_index_from_model']==s)) for s in methods] for c in methods]);values.append(matrix.tolist())
 im=ax.imshow(matrix,cmap='YlOrRd',vmin=0,vmax=5.6)
 for i in range(2):
  for j in range(2):
   observed=i==j
   ax.text(j,i,'%.3f m\n%s'%(matrix[i,j],'observed' if observed else 'index intervention'),ha='center',va='center',color='white' if matrix[i,j]>3 else 'black',fontsize=11)
   if observed:ax.add_patch(Rectangle((j-.49,i-.49),.98,.98,fill=False,edgecolor='black',linewidth=2))
 ax.set_xticks([0,1],['Mode index from\nPlanning + Map','Mode index from\nOEL-AD']);ax.set_yticks([0,1],['Candidates from\nPlanning + Map','Candidates from\nOEL-AD']);ax.set_title(('Moving example' if t.startswith('7604') else 'Stopped example')+'\n'+t,fontsize=9)
fig.subplots_adjust(left=.14,right=.91,bottom=.23,top=.84,wspace=.5)
cax=fig.add_axes([.93,.29,.015,.46]);fig.colorbar(im,cax=cax,label='Ego planning 3s mean L2 (m)')
fig.suptitle('Output-level mode-index interventions on real saved trajectories',fontsize=13,y=.98)
fig.text(.5,.05,'Fixed anchor modes verified identical in both checkpoints. Diagonal: original output.\nOff-diagonal: keep candidate trajectories and use the other model\'s selected mode index.\nNo hidden feature swap and no re-evaluation of logits or collision rescoring.',ha='center',fontsize=9)
fig.savefig(OUT/'mode_interventions.png',dpi=180);fig.savefig(OUT/'mode_interventions.pdf');plt.close(fig)
(OUT/'mode_interventions_values.json').write_text(json.dumps({'cases':cases,'matrices':values},indent=2));print('Saved mode_interventions.png/pdf')
