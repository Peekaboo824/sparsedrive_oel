"""Validate real output invariants and that every protected existing file is intact."""
from common import *
import numpy as np
from scipy.stats import spearmanr
from PIL import Image
import platform
import importlib
import re

def main():
    manifest=json.loads((OUT/'input_manifest.json').read_text())
    changed=[]
    for r in manifest:
        p=Path(r['path'])
        if not p.is_file() or record(p)!=r:changed.append(str(p))
    assert not changed,changed
    rows=list(csv.DictReader(open(OUT/'per_sample_entropy.csv')))
    stats=list(csv.DictReader(open(OUT/'entropy_quantile_statistics.csv')))
    corr=next(csv.DictReader(open(OUT/'spearman_results.csv')))
    assert len(rows)==3163 and len({r['sample_token'] for r in rows})==3163
    assert len({r['scene_token'] for r in rows})==94
    assert [int(r['n_samples']) for r in stats]==[633,633,633,632,632]
    h=np.array([float(r['planning_entropy']) for r in rows]);y=np.array([float(r['avg_planning_l2']) for r in rows])
    assert np.isfinite(h).all() and np.isfinite(y).all()
    result=spearmanr(h,y)
    assert abs(float(corr['spearman_rho'])-result.correlation)<1e-14
    assert abs(float(corr['p_value_two_sided_nominal'])-result.pvalue)<1e-14
    for s in stats:
        rr=[r for r in rows if r['entropy_quantile']==s['entropy_quantile']]
        assert len(rr)==int(s['n_samples'])
        for k in ['avg_planning_l2','avg_collision','avg_collision_pct']:
            assert abs(np.mean([float(r[k]) for r in rr])-float(s[k]))<1e-12
    for r in rows:
        assert r['whether_triggered']==str(float(r['planning_entropy'])>.2)
        assert abs(float(r['avg_collision'])*100-float(r['avg_collision_pct']))<1e-12
        assert abs(float(r['avg_planning_l2'])-np.mean([float(r['planning_l2_%ds'%s]) for s in [1,2,3]]))<2e-6
    im=Image.open(OUT/'figures/entropy_vs_performance.png')
    assert im.size==(2864,1100),im.size
    assert all(abs(d-400)<.1 for d in im.info['dpi'])
    pdf=(OUT/'figures/entropy_vs_performance.pdf').read_bytes()
    assert pdf.startswith(b'%PDF-')
    pdf_fonts=sorted(set(x.decode() for x in re.findall(rb'/BaseFont\s*/([^\s/]+)',pdf)))
    assert pdf_fonts and all('TimesNewRoman' in s for s in pdf_fonts),pdf_fonts
    assert not re.findall(rb'/Subtype\s*/Image\b',pdf), 'Expected vector-only PDF'
    metadata=json.loads((OUT/'figure_metadata.json').read_text())
    assert metadata['font_family']=='Times New Roman'
    assert metadata['source_table_sha256']==digest(OUT/'entropy_quantile_statistics.csv')
    versions={m:importlib.import_module(m).__version__ for m in ['numpy','scipy','matplotlib','torch','mmcv','mmdet']}
    versions['python']=platform.python_version()
    write_json(OUT/'environment.json',versions)
    write_json(OUT/'validation_results.json',dict(passed=True,
               n_protected_files_verified=len(manifest),n_protected_files_changed=0,
               n_validated_samples=len(rows),n_scenes=94,counts=[633,633,633,632,632],
               nominal_spearman_recomputed=True,group_means_recomputed=True,
               native_prefix_metric_definitions_verified=True,trigger_flags_verified=True,
               png_pixels=list(im.size),png_dpi=list(im.info['dpi']),
               figure_table_hash_verified=True,font='Times New Roman',pdf_embedded_fonts=pdf_fonts,pdf_image_objects=0,
               report_sha256=digest(OUT/'README.md')))
    artifacts=[record(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_manifest.json']
    write_json(OUT/'artifact_manifest.json',artifacts)
    print('VALIDATION PASSED:',len(manifest),'protected files unchanged;',len(rows),'actual samples')

if __name__=='__main__':main()
