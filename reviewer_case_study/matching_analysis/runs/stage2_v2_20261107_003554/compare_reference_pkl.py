"""Compare diagnostic replay against saved v2 detections and motion outputs.

This is a model-output consistency audit, not GT identity matching. GT is not
used to recover missing attention weights or to construct any model output.
"""
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

OUT=Path(__file__).resolve().parent
ROOT=next(p for p in OUT.parents if (p/'projects/mmdet3d_plugin').is_dir())
sys.path.insert(0,str(ROOT/'reviewer_case_study'))
from analyze import load,arr


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def main():
    plan=json.loads((OUT/'protocol.json').read_text())
    reference_path=Path(plan['reference_results_pkl'])
    checksum=sha(reference_path)
    reference=load(reference_path)
    assert len(reference)==plan['n_frames']
    rows=[]
    for scene,indices in plan['scene_indices'].items():
        with np.load(OUT/'native_inference/v2'/(scene+'.npz')) as z:
            assert z['dataset_index'].tolist()==indices
            for k,j in enumerate(indices):
                r=reference[j]['img_bbox']
                xy=arr(r['boxes_3d'])[:,:2]
                labels=arr(r['labels_3d'])
                q=z['top10_query_ids'][k].astype(int)
                current=z['current_xy'][k,q]
                current_labels=z['current_labels'][k,q]
                distance=np.linalg.norm(current[:,None]-xy[None],axis=-1)
                same_class=current_labels[:,None]==labels[None]
                a,b=linear_sum_assignment(np.where(same_class,distance,1e6))
                assert np.array_equal(a,np.arange(10))
                scores=arr(r['trajs_score'])
                trajs=arr(r['trajs_3d'])
                for rank,idx in enumerate(b):
                    valid=bool(same_class[rank,idx])
                    mode=int(np.argmax(scores[idx]))
                    rows.append(dict(sample_token=str(z['sample_tokens'][k]),dataset_index=j,
                        scene_token=scene,source_rank=rank+1,current_query_id=int(q[rank]),
                        reference_detection_index=int(idx),same_predicted_class=valid,
                        detection_center_difference_m=float(distance[rank,idx]) if valid else np.nan,
                        motion_mode_agrees=valid and mode==int(z['motion_modes'][k,rank]),
                        first_motion_point_difference_m=float(np.linalg.norm(z['prediction_current_xy'][k,rank]-trajs[idx,mode,0])) if valid else np.nan,
                        entropy_gate=bool(z['entropy_gate'][k])))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'reference_pkl_replay_crosscheck.csv',index=False)
    valid=df[df.same_predicted_class]
    gate=valid[valid.entropy_gate]
    summary=dict(reference_results_pkl=plan['reference_results_pkl'],
        replay_checkpoint=plan['checkpoints']['v2'],reference_frames=len(reference),
        compared_top10_queries=len(df),same_class_associations=len(valid),
        detector_center_error_median_m=float(valid.detection_center_difference_m.median()),
        detector_center_error_p95_m=float(valid.detection_center_difference_m.quantile(.95)),
        detector_center_within_0p1m_pct=float(100*(valid.detection_center_difference_m<.1).sum()/len(df)),
        first_motion_point_error_median_m=float(valid.first_motion_point_difference_m.median()),
        first_motion_point_error_p95_m=float(valid.first_motion_point_difference_m.quantile(.95)),
        motion_mode_agreement_pct=float(100*valid.motion_mode_agrees.mean()),
        triggered_queries_compared=len(gate),
        triggered_detector_center_error_p95_m=float(gate.detection_center_difference_m.quantile(.95)) if len(gate) else None,
        comparison='Class-consistent one-to-one model detection center alignment; not GT identity validation',
        limitation='Saved inference uses chronological batch1; diagnostic replay uses independent scene slots in batch8. Missing attention/teacher tensors cannot be recovered from the pickle itself. Floating-point and temporal-context differences are quantified rather than assumed absent.')
    assert sha(reference_path)==checksum
    summary['reference_pickle_sha256']=checksum
    summary['reference_pickle_unchanged_during_audit']=True
    originals=json.loads((OUT/'original_inputs_manifest.json').read_text())
    originals[str(reference_path)]=dict(bytes=reference_path.stat().st_size,
        mtime_ns=reference_path.stat().st_mtime_ns,sha256=checksum)
    (OUT/'original_inputs_manifest.json').write_text(json.dumps(originals,indent=2))
    (OUT/'reference_pkl_replay_crosscheck.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
