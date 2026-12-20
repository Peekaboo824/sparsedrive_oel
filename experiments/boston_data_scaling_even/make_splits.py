"""Add 20/40/60% Boston splits using the prior campaign's exact scene order."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'boston_data_scaling'))
from make_splits import dump_new, load_infos, resolve_lidar_path


FRACTIONS = (20, 40, 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-manifest', type=Path, required=True)
    parser.add_argument('--train-source', type=Path, required=True)
    parser.add_argument('--val-source', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    parent = json.loads(args.parent_manifest.read_text())
    if parent['seed'] != 0 or parent['total_scenes'] != 467 or parent['total_frames'] != 18785:
        raise ValueError('Unexpected parent split manifest')
    order = parent['scene_order']
    if len(order) != 467 or len(set(order)) != 467:
        raise ValueError('Invalid parent scene order')
    source_train = load_infos(args.train_source)
    source_val = load_infos(args.val_source)
    if source_train['metadata'] != source_val['metadata']:
        raise ValueError('Source metadata differ')
    infos = source_train['infos'] + source_val['infos']
    if len(infos) != 18785 or {item['scene_token'] for item in infos} != set(order):
        raise ValueError('Current source infos do not match prior Boston scene pool')
    if len({item['token'] for item in infos}) != len(infos):
        raise ValueError('Duplicate sample tokens')
    if any(item['map_location'] != 'boston-seaport' for item in infos):
        raise ValueError('Non-Boston sample found')
    for info in infos:
        resolve_lidar_path(info, args.data_root)
    infos.sort(key=lambda item: (item['timestamp'], item['token']))

    manifest = dict(seed=0, parent_manifest=str(args.parent_manifest.resolve()),
                    source_train=str(args.train_source.resolve()),
                    source_val=str(args.val_source.resolve()), scene_order=order,
                    total_scenes=len(order), total_frames=len(infos), splits={})
    for pct in FRACTIONS:
        count = round(len(order) * pct / 100)
        train_scenes = set(order[:count])
        val_scenes = set(order[count:])
        train = [item for item in infos if item['scene_token'] in train_scenes]
        val = [item for item in infos if item['scene_token'] in val_scenes]
        if len(train) + len(val) != len(infos):
            raise AssertionError('Incomplete partition')
        name = 'p%d' % pct
        directory = args.output / name
        directory.mkdir()
        dump_new(directory / 'train.pkl', dict(infos=train, metadata=source_train['metadata']))
        dump_new(directory / 'val.pkl', dict(infos=val, metadata=source_val['metadata']))
        manifest['splits'][name] = dict(train_frames=len(train), val_frames=len(val),
                                        train_scenes=sorted(train_scenes),
                                        val_scenes=sorted(val_scenes))
        print('%s: train %d scenes / %d frames; val %d scenes / %d frames' %
              (name, count, len(train), len(val_scenes), len(val)), flush=True)
    with (args.output / 'manifest.json').open('x') as handle:
        json.dump(manifest, handle, indent=2)


if __name__ == '__main__':
    main()
