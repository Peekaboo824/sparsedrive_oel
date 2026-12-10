"""Check deliverables and vector/font metadata; hash the finished artifacts."""
import ast
import hashlib
import json
import re
from pathlib import Path
import subprocess
from PIL import Image

OUT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def main():
    required = ['per_pair_matching_results.csv','matching_quality_summary.csv',
        'matching_robustness_by_distance.csv','figures/matching_quality_robustness.pdf',
        'figures/matching_quality_robustness.png','README.md','analyze_matching.py',
        'export_native.py','plot_matching.py','run_analysis.sh','validation_results.json',
        'identity_gate_1m_summary.csv','official_val_overlap_summary.csv',
        'manuscript_matching_analysis.md','figure_caption.txt']
    for name in required:
        assert (OUT/name).is_file() and (OUT/name).stat().st_size > 0, name
    assert json.loads((OUT/'validation_results.json').read_text())['status'] == 'passed'
    for path in OUT.glob('*.py'):
        ast.parse(path.read_text())
    subprocess.run(['bash','-n',str(OUT/'run_analysis.sh')],check=True)
    image = Image.open(OUT/'figures/matching_quality_robustness.png')
    assert image.size == (2880,1140)
    assert all(abs(v-400)<.01 for v in image.info['dpi'])
    pdf = (OUT/'figures/matching_quality_robustness.pdf').read_bytes()
    font_names = sorted({x.decode() for x in re.findall(rb'/BaseFont /([^\s/<]+)',pdf)})
    assert font_names and all('TimesNewRoman' in name for name in font_names),font_names
    assert b'/FontFile2' in pdf, 'TrueType font not embedded'
    assert b'/Subtype /Image' not in pdf, 'Main PDF unexpectedly contains raster objects'
    protected = json.loads((OUT/'original_inputs_manifest.json').read_text())
    for name,record in protected.items():
        stat = Path(name).stat()
        assert stat.st_size == record['bytes'] and stat.st_mtime_ns == record['mtime_ns']
    result = dict(status='passed',requested_deliverables_present=True,
        png_pixels=list(image.size),png_dpi=list(image.info['dpi']),
        PDF_embedded_fonts=font_names,PDF_raster_image_objects=0,
        python_scripts_parse=True,reproduction_shell_syntax=True,
        native_export_scene_files=len(list((OUT/'native_inference/oel').glob('*.npz'))),
        original_files_still_stat_unchanged=len(protected))
    assert result['native_export_scene_files'] == 94
    (OUT/'artifact_validation.json').write_text(json.dumps(result,indent=2))
    paths = sorted(p for p in OUT.rglob('*') if p.is_file()
        and not any(part.startswith('.') for part in p.relative_to(OUT).parts)
        and p.name != 'artifact_manifest.json' and p.suffix != '.log')
    manifest = {str(p.relative_to(OUT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in paths}
    (OUT/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    print('Hashed finished artifacts:',len(manifest),flush=True)


if __name__ == '__main__':
    main()
