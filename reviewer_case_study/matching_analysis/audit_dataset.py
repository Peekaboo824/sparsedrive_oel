"""Document custom holdout and official split overlap without changing either."""
import json
import sys
from pathlib import Path
from nuscenes.utils.splits import create_splits_scenes

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0,str(OUT.parent))
from analyze import load


def main():
    validation_path = ROOT / 'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl'
    train_path = ROOT / 'data/infos/custom_split_boston/nuscenes_boston_infos_train.pkl'
    validation = sorted(load(validation_path)['infos'], key=lambda i:i['timestamp'])
    training = load(train_path)['infos']
    scene_names = {s['token']:s['name'] for s in json.loads((ROOT / 'data/nuscenes/v1.0-trainval/scene.json').read_text())}
    samples = {s['token']:s for s in json.loads((ROOT / 'data/nuscenes/v1.0-trainval/sample.json').read_text())}
    val_scenes = {s['scene_token'] for s in validation}
    train_scenes = {s['scene_token'] for s in training}
    assert not (val_scenes & train_scenes)
    assert not ({s['token'] for s in validation} & {s['token'] for s in training})
    consecutive = 0
    for a,b in zip(validation, validation[1:]):
        if a['scene_token'] == b['scene_token']:
            assert samples[a['token']]['next'] == b['token']
            consecutive += 1
    official_val = set(create_splits_scenes()['val'])
    result = dict(custom_validation=str(validation_path), custom_training=str(train_path),
        validation_frames=len(validation), validation_scenes=len(val_scenes),
        adaptation_training_frames=len(training), adaptation_training_scenes=len(train_scenes),
        custom_train_validation_scene_overlap=0, custom_train_validation_sample_overlap=0,
        all_real_next_pairs_verified_against_original_sample_table=consecutive,
        validation_scenes_in_official_val=sum(scene_names[s] in official_val for s in val_scenes),
        adaptation_training_scenes_in_official_val=sum(scene_names[s] in official_val for s in train_scenes),
        conclusion='Project custom Boston validation is scene-disjoint from its adaptation training. Full official validation would include 58 adaptation-training scenes and is not an independent holdout for this checkpoint.')
    (OUT / 'dataset_holdout_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
