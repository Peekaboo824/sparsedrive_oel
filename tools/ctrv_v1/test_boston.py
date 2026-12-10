"""Run tools/test.py against complete Boston val scenes, without editing devkit.

All tools/test.py arguments are forwarded. --check-only validates the split
without loading a model or starting inference.
"""
import argparse
import json
from pathlib import Path
import runpy
import sys

from mmcv import Config, DictAction, load


def configure_val_split(cfg):
    import nuscenes.utils.splits as splits
    import nuscenes.eval.common.loaders as loaders

    dataset = cfg.data.test
    infos = load(dataset.ann_file)
    version = infos["metadata"]["version"]
    infos = infos["infos"]
    if not infos or any(info["map_location"] != "boston-seaport" for info in infos):
        raise ValueError("Expected nonempty Boston validation annotations")
    if dataset.get("load_interval", 1) != 1:
        raise ValueError("Scene-based evaluation requires load_interval=1")
    if version != "v1.0-trainval":
        raise ValueError("Expected v1.0-trainval annotations")
    metadata_root = Path(dataset.data_root) / version
    with (metadata_root / "sample.json").open() as handle:
        samples = json.load(handle)
    with (metadata_root / "scene.json").open() as handle:
        scenes = {scene["token"]: scene["name"] for scene in json.load(handle)}
    token_to_scene = {sample["token"]: sample["scene_token"] for sample in samples}
    tokens = {info["token"] for info in infos}
    if len(tokens) != len(infos):
        raise ValueError("Duplicate sample tokens in annotations")
    scene_tokens = {token_to_scene[token] for token in tokens}
    expected = {sample["token"] for sample in samples
                if sample["scene_token"] in scene_tokens}
    if tokens != expected:
        raise ValueError("Annotations must contain complete scenes: missing %d samples"
                         % len(expected - tokens))
    names = sorted(scenes[token] for token in scene_tokens)
    original = splits.create_splits_scenes

    # Detection imports from loaders; motion imports from splits later on.
    def create_splits_scenes(verbose=False):
        result = original()
        result["val"] = names
        if verbose:
            print("Boston validation: %d scenes, %d frames" % (len(names), len(tokens)))
        return result

    splits.create_splits_scenes = create_splits_scenes
    loaders.create_splits_scenes = create_splits_scenes
    print("Boston validation: %d scenes, %d frames; GT tokens match annotations"
          % (len(names), len(tokens)), flush=True)
    return tokens


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("config")
    parser.add_argument("checkpoint")
    parser.add_argument("--cfg-options", nargs="+", action=DictAction)
    parser.add_argument("--check-only", action="store_true")
    args, _ = parser.parse_known_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(args.checkpoint)
    configure_val_split(cfg)
    if args.check_only:
        return
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    runpy.run_path(str(root / "tools/test.py"), run_name="__main__")


if __name__ == "__main__":
    main()
