'''
This class works as a data loader that prepares DexYCB data for a neural network. To do so it performs 4 tasks:
1. Indexes splits: reads only the scenes assigned to the training, validation, or testing sets and saves a .pkl cache file to avoid re-scanning all files for each restart.
2. Filters active frames: discards invalid frames. They are identified as invalids in three scenarios: the hand is not visible, the target object is invalid, or the hand is too far from the grasped object.
3. Pre-processes images: crops a 256x256 region centered on the hand, updates the 2D joint coordinates, and applies data augmentation (only for training) and normalize.
4. Packages targets: returns a dictionary of PyTorch tensors ready for the model (cropped image, 2D/3D hand joints, MANO parameters, 6D pose and class of the active object, and the intrinsic matrix K).
'''

from scipy.spatial import cKDTree
import trimesh
from tqdm import tqdm
import yaml
from pathlib import Path
import pickle
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from dataset.splits import get_scene_splits
from dataset.transforms import build_image_transforms, crop_hand_from_joints
from utils.config import CAMERA_SERIALS, CONTACT_THRESH_M, SUBJECT_ID, YCB_CLASSES
from utils.mano import ManoHelper
from utils.visualization import load_camera_intrinsics

class DexYCBDataset(Dataset):
    """
    PyTorch Dataset for DexYCB (subject-01 subset).
    Supports:
    - split: 'train', 'val', 'test'
    - mode:
        * 'hoi': returns hand-centered RGB crop, transforms, active object pose & class, MANO pose/betas, and 2D/3D hand joints (ready for training/eval).
        * 'inspect': returns full 640x480 RGB, Depth, all scene objects' poses and camera intrinsics K (for Figure 2 inspection plots).
    """

    def __init__(
        self,
        data_dir: str | Path = "data/dex-ycb",
        split: str = "train",
        mode: str = "hoi",
        crop_size: int = 256,
        crop_scale: float = 1.8,
        contact_dist_thresh: float | None=None,
        mano_dir: str | Path | None = None,
        models_dir: str | Path | None = None,
        seed: int = 42,
        use_cache: bool = True,
    ):
        assert split in {"train", "val", "test"}, f"Invalid split: {split}"
        assert mode in {"hoi", "inspect"}, f"Invalid mode: {mode}"

        self.data_dir = Path(data_dir)
        self.subject_dir = self.data_dir / SUBJECT_ID
        self.calib_dir = self.data_dir / "calibration"
        self.models_dir = Path(models_dir) if models_dir is not None else self.data_dir / "models"
        self.mano_dir = Path(mano_dir) if mano_dir is not None else None
        mesh_thresh = contact_dist_thresh if contact_dist_thresh is not None else CONTACT_THRESH_M
        mesh_cache = self.data_dir / f"cache_{split}_s{seed}_mesh_d{mesh_thresh:.4f}.pkl"
        self.use_mesh = (use_cache and mesh_cache.exists()) or (
            self.mano_dir is not None and self.models_dir.exists()
        )
        self.split = split
        self.mode = mode
        self.crop_size = crop_size
        self.crop_scale = crop_scale
        self.contact_dist_thresh = (
            mesh_thresh
            if self.use_mesh
            else (contact_dist_thresh if contact_dist_thresh is not None else 0.25)
        )
        self._obj_trees: dict[int, cKDTree] = {}

        self.transforms = build_image_transforms(is_train=(split == "train"))

        # Preload camera intrinsics for all 8 cameras
        self.intrinsics: dict[str, np.ndarray] = {
            serial: load_camera_intrinsics(self.calib_dir, serial)
            for serial in CAMERA_SERIALS
        }

        # Load from dirve or build valid frame index
        self.samples = self._load_or_build_index(seed=seed, use_cache=use_cache)

    def _get_object_tree(self, ycb_id: int) -> cKDTree:
        if ycb_id in self._obj_trees:
            return self._obj_trees[ycb_id]
        obj_dir = self.models_dir / YCB_CLASSES[ycb_id]
        points_path = obj_dir / "points.xyz"
        obj_path = obj_dir / "textured_simple.obj"
        if points_path.exists():
            pts = np.loadtxt(points_path, dtype=np.float32)
        elif obj_path.exists():
            mesh = trimesh.load(obj_path, force="mesh")
            pts, _ = trimesh.sample.sample_surface(mesh, 4096)
            pts = pts.astype(np.float32)
        else:
            raise FileNotFoundError(f"No 3D YCB model found for id {ycb_id} in {obj_dir}")
        self._obj_trees[ycb_id] = cKDTree(pts)
        return self._obj_trees[ycb_id]

    def _min_mesh_dist(self, hand_verts: np.ndarray, obj_pose: np.ndarray, ycb_id: int) -> float:
        R = obj_pose[:, :3]
        t = obj_pose[:, 3]
        verts_in_obj = (hand_verts - t[None, :]) @ R
        dists, _ = self._get_object_tree(ycb_id).query(verts_in_obj, k=1)
        return float(dists.min())

    def _load_or_build_index(self, seed: int, use_cache: bool) -> list[dict]:
        tag = f"mesh_d{self.contact_dist_thresh:.4f}" if self.use_mesh else f"center_d{self.contact_dist_thresh:.2f}"
        cache_path = self.data_dir / f"cache_{self.split}_s{seed}_{tag}.pkl"
        if use_cache and cache_path.exists():
            with open(cache_path, "rb") as f:
                return pickle.load(f)

        mano_helper = None
        if self.use_mesh:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            mano_helper = ManoHelper(self.mano_dir, device=device)

        splits = get_scene_splits(self.data_dir, seed=seed)
        scene_names = splits[self.split]
        samples: list[dict] = []

        for scene_name in tqdm(scene_names, desc=f"Indexing {self.split}"):
            scene_dir = self.subject_dir / scene_name
            with open(scene_dir / "meta.yml", "r", encoding="utf-8") as f:
                meta = yaml.safe_load(f)

            ycb_ids: list[int] = meta["ycb_ids"]
            grasp_ind: int = int(meta["ycb_grasp_ind"])
            active_ycb_id: int = int(ycb_ids[grasp_ind])
            mano_side: str = meta["mano_sides"][0]

            # Load subject MANO shape parameters (betas)
            mano_calib_name = meta["mano_calib"][0]
            mano_calib_path = self.calib_dir / f"mano_{mano_calib_name}" / "mano.yml"
            with open(mano_calib_path, "r", encoding="utf-8") as f:
                mano_betas = np.array(yaml.unsafe_load(f)["betas"], dtype=np.float32)

            for serial in CAMERA_SERIALS:
                cam_dir = scene_dir / serial
                if not cam_dir.exists():
                    continue

                label_files = sorted(cam_dir.glob("labels_*.npz"))
                for label_path in label_files:
                    frame_idx = int(label_path.stem.split("_")[1])
                    color_path = cam_dir / f"color_{frame_idx:06d}.jpg"
                    depth_path = cam_dir / f"aligned_depth_to_color_{frame_idx:06d}.png"

                    if not color_path.exists():
                        continue

                    # Quick check for active hand-object interaction
                    with np.load(label_path) as lbl:
                        joint_2d = lbl["joint_2d"][0]   # (21, 2)
                        joint_3d = lbl["joint_3d"][0]   # (21, 3)
                        pose_m = lbl["pose_m"][0]       # (1, 51)
                        pose_y = lbl["pose_y"]          # (num_objs, 3, 4)

                    # Valid hand visibility & valid MANO pose
                    in_bounds=((joint_2d[:, 0] >=0) & (joint_2d[:, 0]<640) & (joint_2d[:, 1]>=0) & (joint_2d[:, 1] < 480))
                    if not np.any(in_bounds) or np.allclose(pose_m, 0):
                        continue

                    # Valid active object pose
                    active_obj_pose = pose_y[grasp_ind]
                    if np.allclose(active_obj_pose, 0) or active_obj_pose[2, 3] <= 0:
                        continue

                    # Proximity check between hand joints and active object center (active contact filter)
                    # Active object filter: exact 3D mesh-to-mesh (<= 5 mm) or center-distance fallback
                    if self.use_mesh:
                        best_idx, best_dist = None, float("inf")
                        hand_verts = None
                        for obj_i, ycb_id in enumerate(ycb_ids):
                            pose = pose_y[obj_i]
                            if np.allclose(pose, 0) or pose[2, 3] <= 0:
                                continue
                            if float(np.linalg.norm(joint_3d - pose[:, 3][None, :], axis=1).min()) > 0.30:
                                continue
                            if hand_verts is None:
                                hand_verts, _ = mano_helper.get_hand_vertices_and_joints(
                                    pose_m[:48], pose_m[48:51], mano_betas, side=mano_side
                                )
                            dist = self._min_mesh_dist(hand_verts, pose, ycb_id)
                            if dist < best_dist:
                                best_dist = dist
                                best_idx = obj_i

                        if best_idx is None or best_dist > self.contact_dist_thresh:
                            continue
                        frame_grasp_ind = best_idx
                        frame_active_ycb_id = int(ycb_ids[best_idx])
                    else:
                        obj_center = active_obj_pose[:, 3]
                        min_joint_dist = float(np.linalg.norm(joint_3d - obj_center[None, :], axis=1).min())
                        if min_joint_dist > self.contact_dist_thresh:
                            continue
                        frame_grasp_ind = grasp_ind
                        frame_active_ycb_id = active_ycb_id

                    samples.append(
                        {
                            "scene": scene_name,
                            "serial": serial,
                            "frame_idx": frame_idx,
                            "color_path": str(color_path),
                            "depth_path": str(depth_path),
                            "label_path": str(label_path),
                            "ycb_ids": ycb_ids,
                            "grasp_ind": frame_grasp_ind,
                            "active_ycb_id": frame_active_ycb_id,
                            "mano_side": mano_side,
                            "mano_betas": mano_betas,
                        }
                    )

        if use_cache:
            with open(cache_path, "wb") as f:
                pickle.dump(samples, f)

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        item = self.samples[idx]

        # Load RGB image (BGR -> RGB)
        bgr = cv2.imread(item["color_path"], cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {item['color_path']}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Load frame annotations
        with np.load(item["label_path"]) as lbl:
            joint_2d = lbl["joint_2d"][0].astype(np.float32)       # (21, 2)
            joint_3d = lbl["joint_3d"][0].astype(np.float32)       # (21, 3)
            pose_m = lbl["pose_m"][0].astype(np.float32)           # (51,) -> 48 pose + 3 trans
            pose_y = lbl["pose_y"].astype(np.float32)              # (N_obj, 3, 4)

        K = self.intrinsics[item["serial"]].copy()
        grasp_ind = item["grasp_ind"]
        active_pose = pose_y[grasp_ind]                            # (3, 4)
        obj_R = active_pose[:, :3]                                 # (3, 3)
        obj_t = active_pose[:, 3]                                  # (3,)

        # Inspection mode: return raw full-frame data for Figure 2 visualization
        if self.mode == "inspect":
            depth = cv2.imread(item["depth_path"], cv2.IMREAD_UNCHANGED)
            if depth is None:
                depth = np.zeros(rgb.shape[:2], dtype=np.uint16)
            return {
                "rgb": rgb,
                "depth": depth,
                "joint_2d": joint_2d,
                "joint_3d": joint_3d,
                "pose_y": pose_y,
                "ycb_ids": item["ycb_ids"],
                "grasp_ind": grasp_ind,
                "K": K,
                "title": f"- {item['scene']} / {item['serial']} / frame {item['frame_idx']}",
            }

        # HOI training/evaluation mode: hand-centered crop + augmentations
        cropped_rgb, cropped_joint_2d, crop_info = crop_hand_from_joints(
            rgb, joint_2d, crop_size=self.crop_size, scale=self.crop_scale
        )
        image_tensor = self.transforms(cropped_rgb)

        # Root-relative 3D hand joints (centered at wrist, joint 0)
        wrist_3d = joint_3d[0:1]                                   # (1, 3)
        joint_3d_rel = joint_3d - wrist_3d                         # (21, 3)

        # Object class index (0..20 from YCB IDs 1..21)
        obj_class_idx = item["active_ycb_id"] - 1

        return {
            "image": image_tensor,                                 # (3, H, W)
            "joint_2d": torch.from_numpy(cropped_joint_2d),        # (21, 2) in crop coords
            "joint_3d": torch.from_numpy(joint_3d),                # (21, 3) camera coords (m)
            "joint_3d_rel": torch.from_numpy(joint_3d_rel),        # (21, 3) root-relative (m)
            "mano_pose": torch.from_numpy(pose_m[:48]),            # (48,) 3 global orient + 45 PCA pose
            "mano_trans": torch.from_numpy(pose_m[48:51]),         # (3,) global translation (m)
            "mano_betas": torch.from_numpy(item["mano_betas"]),    # (10,) shape params
            "obj_R": torch.from_numpy(obj_R),                      # (3, 3) rotation matrix
            "obj_t": torch.from_numpy(obj_t),                      # (3,) translation (m)
            "obj_class": torch.tensor(obj_class_idx, dtype=torch.long),
            "ycb_id": torch.tensor(item["active_ycb_id"], dtype=torch.long),
            "mano_side": item["mano_side"],
            "K": torch.from_numpy(K),                              # (3, 3)
            "box_center": torch.from_numpy(crop_info["box_center"]),  # (2,) original (x, y)
            "box_size": torch.tensor(crop_info["box_size"], dtype=torch.float32),  # side in pixels
            "img_size": torch.from_numpy(crop_info["img_size"]),  # (2,) original (W, H)
            "crop_transform": torch.from_numpy(crop_info["crop_transform"]),  # (2, 3) original to crop
            "color_path": item["color_path"],
        }
