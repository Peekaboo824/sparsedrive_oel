"""Two real NN identity errors; no synthetic or GT-constructed model matches."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0,str(OUT))
from analyze_matching import load, gt_agents, pose


def main():
    for font in (OUT.parent/'entropy_analysis/fonts').glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'pdf.fonttype':42,
        'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black'})
    p = pd.read_csv(OUT/'per_pair_matching_results.csv',low_memory=False)
    errors = p[(p.strategy=='Nearest Neighbor') & (p.scope=='real_next_frame') & p.incorrect]
    if errors.empty:
        (OUT/'error_examples.json').write_text(json.dumps({'status':'No evaluable errors; no examples fabricated'}))
        return
    dense = errors.sort_values(['agent_separation_m','sample_token','source_rank']).iloc[0]
    small = errors.sort_values(['matching_residual_m','sample_token','source_rank']).iloc[0]
    chosen = pd.DataFrame([dense,small]).drop_duplicates(['sample_token','source_rank'])
    infos = load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos']
    by = {i['token']:i for i in infos}
    fig,axes = plt.subplots(1,len(chosen),figsize=(7.2,3.8),squeeze=False)
    metadata = []
    for k,(_,row) in enumerate(chosen.iterrows()):
        ax = axes[0,k]
        i,n = by[row.sample_token],by[row.next_sample_token]
        nextid = np.asarray(n['instance_inds'])
        gi, = np.flatnonzero(nextid==int(row.current_gt_instance_index))
        ti, = np.flatnonzero(nextid==int(row.next_gt_instance_index))
        correct_gt = n['gt_boxes'][gi,:2]
        target_gt = n['gt_boxes'][ti,:2]
        predicted = np.array([row.predicted_next_x,row.predicted_next_y])
        pseudo = np.array([row.next_detection_x,row.next_detection_y])
        transform = np.linalg.inv(pose(n))@pose(i)
        current_warped = (transform@np.array([row.current_x,row.current_y,0,1]))[:2]
        valid,_ = gt_agents(n)
        gt = n['gt_boxes'][valid,:2]
        ax.scatter(gt[:,0],gt[:,1],s=23,facecolor='white',edgecolor='#777777',linewidth=.6,label='Other valid GT centers')
        ax.scatter(*correct_gt,s=90,marker='*',color='#5E9D92',edgecolor='black',linewidth=.5,label='Same-instance GT at next frame',zorder=5)
        ax.scatter(*target_gt,s=54,marker='o',facecolor='none',edgecolor='black',linewidth=.9,label='Different-instance GT',zorder=5)
        ax.scatter(*current_warped,s=35,marker='x',color='black',linewidth=.9,label='Current detection after ego compensation',zorder=5)
        ax.scatter(*predicted,s=45,marker='s',color='#7D94A6',edgecolor='black',linewidth=.5,label='Model predicted next point',zorder=6)
        ax.scatter(*pseudo,s=45,marker='D',facecolor='white',edgecolor='#A76862',linewidth=1.1,label='NN matched pseudo detection',zorder=7)
        ax.plot([current_warped[0],predicted[0]],[current_warped[1],predicted[1]],color='#7D94A6',linewidth=.9,alpha=.8)
        ax.plot([predicted[0],pseudo[0]],[predicted[1],pseudo[1]],color='#A76862',linewidth=1.2,linestyle='--',zorder=7)
        ax.annotate(f'GT ID {int(row.current_gt_instance_index)}',correct_gt,xytext=(7,6),textcoords='offset points',fontsize=8,color='black')
        ax.annotate(f'GT ID {int(row.next_gt_instance_index)}',target_gt,xytext=(7,-13),textcoords='offset points',fontsize=8,color='black')
        center=np.vstack([correct_gt,target_gt,predicted,pseudo,current_warped])
        mid=(center.min(0)+center.max(0))/2
        radius=max(5.5,float(np.ptp(center,axis=0).max())/2+3)
        ax.set_xlim(mid[0]-radius,mid[0]+radius)
        ax.set_ylim(mid[1]-radius,mid[1]+radius)
        ax.set_aspect('equal')
        ax.grid(color='#dedede',linewidth=.4)
        ax.set_xlabel('Next-frame LiDAR x (m)')
        ax.set_ylabel('Next-frame LiDAR y (m)')
        ax.set_title(f'({chr(97+k)}) '+('Dense-neighbor error' if k==0 else 'Small-residual identity error'),fontsize=10)
        ax.text(.03,.03,f'Residual: {row.matching_residual_m:.3f} m\nAgent separation: {row.agent_separation_m:.2f} m',transform=ax.transAxes,color='black',fontsize=8,
            bbox={'facecolor':'white','edgecolor':'none','pad':2})
        metadata.append(dict(sample_token=row.sample_token,next_sample_token=row.next_sample_token,
            source_rank=int(row.source_rank),current_query_id=int(row.current_query_id),next_query_id=int(row.next_query_id),
            current_gt_instance_token=row.current_gt_instance_token,next_gt_instance_token=row.next_gt_instance_token,
            matching_residual_m=row.matching_residual_m,agent_separation_m=row.agent_separation_m,
            same_instance_next_gt_xy=correct_gt.tolist(),different_instance_gt_xy=target_gt.tolist()))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=7.8,frameon=False,bbox_to_anchor=(.5,0),columnspacing=1.4,handletextpad=.5)
    fig.subplots_adjust(left=.08,right=.99,top=.9,bottom=.28,wspace=.25)
    fig.savefig(OUT/'figures/identity_error_examples.pdf')
    fig.savefig(OUT/'figures/identity_error_examples.png',dpi=400)
    plt.close(fig)
    chosen.to_csv(OUT/'identity_error_examples.csv',index=False)
    (OUT/'error_examples.json').write_text(json.dumps(dict(selection='Lowest observed GT separation and lowest observed matching residual among evaluable NN identity errors; illustrative, not random samples',cases=metadata),indent=2))


if __name__ == '__main__':
    main()
