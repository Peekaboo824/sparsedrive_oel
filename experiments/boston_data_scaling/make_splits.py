"""Create nested, scene-disjoint Boston splits without changing source infos."""

import argparse
import json
import pickle
import random
from pathlib import Path


FRACTIONS = (10, 30, 50, 70, 90)


def load_infos(path):
    with path.open('rb') as handle:
        return pickle.load(handle)


def resolve_lidar_path(info, data_root):
    source = Path(info['lidar_path'])
    if source.exists():
        return
    path = str(source)
    if '/samples/' not in path:
        raise ValueError('Unknown LiDAR path: ' + path)
    target = data_root / 'samples' / path.split('/samples/', 1)[1]
    if not target.exists():
        raise FileNotFoundError(target)
    info['lidar_path'] = str(target)


def dump_new(path, value):
    with path.open('xb') as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-source', type=Path, required=True)
    parser.add_argument('--val-source', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    source_train = load_infos(args.train_source)
    source_val = load_infos(args.val_source)
    if source_train['metadata'] != source_val['metadata']:
        raise ValueError('Source metadata differ')
    infos = source_train['infos'] + source_val['infos']
    tokens = [item['token'] for item in infos]
    if len(tokens) != len(set(tokens)):
        raise ValueError('Duplicate sample tokens across sources')
    scenes = sorted({item['scene_token'] for item in infos})
    if len(scenes) != 467 or len(infos) != 18785:
        raise ValueError('Unexpected Boston source size: %d scenes, %d frames'
                         % (len(scenes), len(infos)))
    if any(item['map_location'] != 'boston-seaport' for item in infos):
        raise ValueError('Non-Boston sample found')
    random.Random(args.seed).shuffle(scenes)
    for info in infos:
        resolve_lidar_path(info, args.data_root)
    infos.sort(key=lambda item: (item['timestamp'], item['token']))

    manifest = dict(seed=args.seed, source_train=str(args.train_source.resolve()),
                    source_val=str(args.val_source.resolve()),
                    scene_order=scenes, total_scenes=len(scenes),
                    total_frames=len(infos), splits={})
    for pct in FRACTIONS:
        count = round(len(scenes) * pct / 100)
        train_scenes = set(scenes[:count])
        val_scenes = set(scenes[count:])
        train = [item for item in infos if item['scene_token'] in train_scenes]
        val = [item for item in infos if item['scene_token'] in val_scenes]
        assert len(train) + len(val) == len(infos)
        assert not train_scenes & val_scenes
        assert len({item['scene_token'] for item in train}) == count
        assert len({item['scene_token'] for item in val}) == len(scenes) - count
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
