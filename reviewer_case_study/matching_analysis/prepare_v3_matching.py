"""Prepare a separate native matching replay for the real Stage2-v3 result.

Archives previous analysis before the requested canonical figure is updated.
No source/checkpoint/result pickle is modified. Existing matching logic and GT
audits are reused, with only paths/checkpoint/data provenance changed.
"""
import ast
import hashlib
import json
import shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
from mmcv import Config

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def main():
    evaluation=Path((ROOT/'work_dirs/stage2_v3/latest_evaluation_path.txt').read_text().strip())
    reference=evaluation/'run/results.pkl'
    assert reference.is_file()
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    archive=BASE/'archives'/('oel_before_v3_'+stamp)
    shutil.copytree(BASE,archive,ignore=shutil.ignore_patterns('archives','runs','.mplconfig','__pycache__'))
    previous_manifest=json.loads((archive/'artifact_manifest.json').read_text())
    for name,record in previous_manifest.items():
        assert sha(archive/name)==record['sha256'],name
    out=BASE/'runs'/('stage2_v3_'+stamp)
    out.mkdir(parents=True,exist_ok=False)
    (out/'figures').mkdir()
    (BASE/'latest_v3_analysis_path.txt').write_text(str(out)+'\n')
    cfg=Config.fromfile(str(evaluation/'effective_config.py'))
    cfg.work_dir=str(out)
    cfg.data.test.work_dir=str(out)
    assert cfg.model.evo_cfg.TOP_K_CAUSAL_AGENTS==10
    assert cfg.model.evo_cfg.PSEUDO_LABEL_THRESHOLD==.4
    assert cfg.model.evo_cfg.ENTROPY_THRESHOLD==.2
    cfg.dump(str(out/'runtime_config.py'))
    prior=json.loads((BASE/'protocol.json').read_text())
    plan={k:prior[k] for k in ['annotation','scene_indices','worker_scenes','worker_frames','n_frames','n_scenes',
        'gt_association','reliable_identity','hungarian','bootstrap','separation','duplicate_definition']}
    checkpoint=ROOT/'ckpt/nuscenes_boston_sg_split_v3/sparsedrive_stage2.pth'
    protected=[checkpoint,reference,evaluation/'effective_config.py',ROOT/'projects/configs/sparsedrive_small_stage2.py',
        Path(plan['annotation']),BASE/'analyze_matching.py',BASE/'export_native.py',BASE/'plot_matching.py']
    protected+=sorted(p for p in (ROOT/'projects').rglob('*.py'))
    manifest={str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,sha256=sha(p)) for p in dict.fromkeys(protected)}
    plan.update(checkpoints={'v3':str(checkpoint)},reference_results_pkl=str(reference),
        reference_evaluation=str(evaluation),input_manifest=manifest,
        historical_archive=str(archive),model_label='Stage2 v3 pretrained checkpoint',
        is_OEL_AD_adapted_checkpoint=False,training_overlap_samples=3727,
        primary_cohort='Real same-scene adjacent frames from the 94-scene Boston custom evaluation split',
        inference='Native get_evo_loss called directly; frozen FP16 eval; independent scene slots, batch8; seed0; no optimizer or GT agents',
        pkl_limit='Reference pickle lacks attention/raw query identities and copied-head detections. Additional diagnostic replay is required. Replay statistics are not direct extraction of hidden fields from the pickle.',
        published_png=str(BASE/'figures/matching_quality_robustness.png'))
    (out/'protocol.json').write_text(json.dumps(plan,indent=2))
    (out/'original_inputs_manifest.json').write_text(json.dumps(manifest,indent=2))
    header="ROOT = next(p for p in OUT.parents if (p/'projects/mmdet3d_plugin').is_dir())"
    export=(BASE/'export_native.py').read_text()
    export=export.replace('CASE=OUT.parent;ROOT=CASE.parent',"ROOT=next(p for p in OUT.parents if (p/'projects/mmdet3d_plugin').is_dir());CASE=ROOT/'reviewer_case_study'")
    export=export.replace("choices=['oel'],default='oel'","choices=['v3'],default='v3'")
    export=export.replace("'matching-quality-noGT-v1'","'stage2-v3-matching-noGT-v1'")
    export=export.replace("ds=build_dataset(cfg.data.test)","cfg.data.test.pop('samples_per_gpu',None);ds=build_dataset(cfg.data.test)")
    (out/'export_native.py').write_text(export)
    analysis=(BASE/'analyze_matching.py').read_text()
    analysis=analysis.replace('ROOT = OUT.parents[1]',header)
    analysis=analysis.replace('sys.path.insert(0, str(OUT.parent))',"sys.path.insert(0, str(ROOT/'reviewer_case_study'))")
    analysis=analysis.replace("'native_inference/oel'","'native_inference/v3'")
    analysis=analysis.replace('distances = np.linalg.norm(pred[:, None] - target_xy[None], axis=-1)',
        "distances = torch.norm(torch.as_tensor(target_xy,device='cuda' if torch.cuda.is_available() else 'cpu')[None] - torch.as_tensor(pred,device='cuda' if torch.cuda.is_available() else 'cpu')[:,None],dim=-1).cpu().numpy()")
    analysis=analysis.replace('Project custom Boston held-out validation, not entire official nuScenes val',
        'Boston custom evaluation; all frames overlap Stage2-v3 checkpoint training; not independent validation')
    (out/'analyze_matching.py').write_text(analysis)
    validate=(BASE/'validate_results.py').read_text()
    validate=validate.replace('ROOT = OUT.parents[1]',header)
    validate=validate.replace('sys.path.insert(0, str(OUT.parent))',"sys.path.insert(0, str(ROOT/'reviewer_case_study'))")
    validate=validate.replace('progress_oel_worker','progress_v3_worker').replace('native_checks_oel_worker','native_checks_v3_worker')
    (out/'validate_results.py').write_text(validate)
    plot=(BASE/'plot_matching.py').read_text()
    plot=plot.replace("fonts = OUT.parent / 'entropy_analysis/fonts'", "fonts = next(p for p in OUT.parents if (p/'projects/mmdet3d_plugin').is_dir()) / 'reviewer_case_study/entropy_analysis/fonts'")
    plot=plot.replace('figsize=(7.20, 2.85)','figsize=(7.20, 3.05)')
    plot=plot.replace('bottom=.25, top=.83','bottom=.24, top=.78')
    plot=plot.replace("ymax = max(1., 1.25 * np.nanmax(summary[['precision_pct','coverage_pct','coverage_ci_high_pct']].to_numpy()))",'ymax = 112.')
    plot=plot.replace('ax.set_ylim(0,ymax)','ax.set_ylim(0,ymax)\n    ax.set_yticks([0,25,50,75,100])')
    plot=plot.replace('bbox_to_anchor=(.5,1.015)','bbox_to_anchor=(.5,.94)')
    plot=plot.replace("    fig.savefig(OUT / 'figures/matching_quality_robustness.pdf')", "    fig.suptitle('Stage2 v3 — native geometry-matching replay', fontsize=10, y=.99)\n    fig.text(.5,.015,'Boston custom split; overlaps checkpoint training data',ha='center',fontsize=7.5,color='black')\n    fig.savefig(OUT / 'figures/matching_quality_robustness.pdf')")
    plot=plot.replace('height_inches=2.85','height_inches=3.05')
    plot=plot.replace("bx.set_xticklabels([f'{label}\\n({a}/{b})' for label,a,b in zip(BINS,*numbers)])", "bx.set_xticklabels([f'{label}\\n({a}/{b})' for label,a,b in zip(BINS,*numbers)],fontsize=8)")
    plot=plot.replace('bx.set_ylim(-4,107)', "finite_precision=robustness.loc[pd.IndexSlice[:,BINS],['precision_pct','precision_ci_low_pct']].to_numpy().ravel();finite_precision=finite_precision[np.isfinite(finite_precision)];ylow=max(0.,5*np.floor(finite_precision.min()/5)) if len(finite_precision) else 0.;bx.set_ylim(ylow,102)")
    plot=plot.replace('bx.set_yticks([0,25,50,75,100])', 'bx.set_yticks(np.arange(ylow,101,2 if ylow>=90 else 5 if ylow>=70 else 25))')
    plot=plot.replace('94-scene custom Boston held-out validation; not entire official nuScenes val',
        '94-scene Boston custom evaluation; all frames overlap Stage2-v3 checkpoint training')
    (out/'plot_matching.py').write_text(plot)
    for path in out.glob('*.py'):
        ast.parse(path.read_text())
    text='''#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="%s"
PY="%s"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$DIR/.mplconfig"
CUDA_VISIBLE_DEVICES=0 "$PY" -u "$DIR/export_native.py" --worker 0 --method v3 --batch-size 8 --memory-fraction .18 > "$DIR/export_worker0.log" 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" -u "$DIR/export_native.py" --worker 1 --method v3 --batch-size 8 --memory-fraction .18 > "$DIR/export_worker1.log" 2>&1 &
PID1=$!
wait "$PID0"
wait "$PID1"
"$PY" "$DIR/analyze_matching.py"
"$PY" "$DIR/analyze_matching.py" --identity-distance 1
"$PY" "$DIR/validate_results.py"
"$PY" "$DIR/plot_matching.py"
'''%(ROOT,ROOT.parent/'Anaconda/envs/sparsedrive/bin/python')
    (out/'run_analysis.sh').write_text(text)
    print('Archived historical artifacts:',archive,flush=True)
    print('Prepared separate v3 analysis:',out,flush=True)


if __name__=='__main__':
    main()
