from collections import defaultdict
from pathlib import Path
import random
import yaml

from utils.config import SUBJECT_ID

def get_scene_splits(dataset_dir: str | Path, seed: int =42) -> dict[str, list[str]]:

    subject_dir=Path(dataset_dir) / SUBJECT_ID
    if not subject_dir.exists():
        raise FileNotFoundError(f"Subject directory {subject_dir} does not exist.")

    #find all scenes and order them by number
    scene_dirs = sorted( p for p in subject_dir.iterdir() if p.is_dir() and (p /"meta.yml").is_file())

    #group the scenes by target object
    scenes_by_object: dict[int, list[str]] = defaultdict(list)
    for scene_dir in scene_dirs:
        with open(scene_dir / "meta.yml", "r", encoding="utf-8") as f:
            metadata=yaml.safe_load(f)
        grasp_index = metadata["ycb_grasp_ind"]
        target_object_id = metadata["ycb_ids"][grasp_index]
        scenes_by_object[target_object_id].append(scene_dir.name)

    #assign the first 4 trials and collect the 5-th trial for validation and testing
    train_scenes: list[str]=[]
    fifth_trials: list[tuple[int,str]]=[]

    for object_id in sorted(scenes_by_object.keys()):
        trials=scenes_by_object[object_id]
        if len(trials)!=5:
            raise ValueError(f"Expected 5 trials for object {object_id}, but found {len(trials)}.")
        train_scenes.extend(trials[:4])
        fifth_trials.append((object_id, trials[4]))

    #mix the 20 fifth trials and split them in 10 val and 10 test
    rng=random.Random(seed)
    rng.shuffle(fifth_trials)

    val_scenes=sorted(scene for _, scene in fifth_trials[:10])
    test_scenes=sorted(scene for _, scene in fifth_trials[10:])
    train_scenes=sorted(train_scenes)

    #sanity checks (# of elements and disjoint sets)
    assert len(train_scenes)==80 
    assert len(val_scenes)==10
    assert len(test_scenes)==10

    s_train, s_val, s_test=set(train_scenes), set(val_scenes), set(test_scenes)
    assert s_train.isdisjoint(s_val)
    assert s_train.isdisjoint(s_test)
    assert s_val.isdisjoint(s_test)

    return {"train": train_scenes, "val": val_scenes, "test": test_scenes}

if __name__=="__main__":
    import sys

    data_root=sys.argv[1] if len(sys.argv) > 1 else "data/dex-ycb"
    splits=get_scene_splits(data_root, seed=42)
    for split_name, scenes in splits.items():
        print(f"{split_name}: {len(scenes)} scenes (es. {scenes[:2]})")