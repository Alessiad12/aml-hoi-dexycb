import pickle
from pathlib import Path
import numpy as np
import scipy.sparse
import smplx
import torch


class _Chumpy:
    def __setstate__(self, state):
        self.__dict__.update(state)


class _ChumpyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _Chumpy
        return super().find_class(module, name)


def _unwrap_to_numpy(obj):
    if isinstance(obj, _Chumpy):
        d = obj.__dict__.copy()
        if "a" in d and "idxs" in d and "preferred_shape" in d:
            arr = np.asarray(_unwrap_to_numpy(d["a"]))
            return arr.ravel()[d["idxs"]].reshape(d["preferred_shape"])
        if "x" in d and d["x"] is not None:
            return np.asarray(d["x"])
        if "r" in d and d["r"] is not None:
            return np.asarray(d["r"])
    if scipy.sparse.issparse(obj):
        return obj.toarray()
    if isinstance(obj, dict):
        return {k: _unwrap_to_numpy(v) for k, v in obj.items()}
    return obj


def _ensure_clean_npz(pkl_path: Path) -> Path:
    npz_path = Path("/tmp") / pkl_path.with_suffix(".npz").name
    with open(pkl_path, "rb") as f:
            raw = _ChumpyUnpickler(f, encoding="latin1").load()
    clean = _unwrap_to_numpy(raw)
    np.savez(npz_path, **clean)
    return npz_path


class ManoHelper:
    #Reconstruct 778 MANO hand vertices and 21 DexYCB joints

    def __init__(self, mano_dir: str | Path, device: str = "cpu") -> None:
        self.mano_dir = Path(mano_dir)
        self.device = torch.device(device)
        self.layers: dict[str, smplx.MANO] = {}
        self.hand_components: dict[str, torch.Tensor] = {}

        for side, fname in (("right", "MANO_RIGHT.pkl"), ("left", "MANO_LEFT.pkl")):
            pkl_path = self.mano_dir / fname
            if not pkl_path.exists():
                raise FileNotFoundError(f"MANO file not found: {pkl_path}")
            npz_path = _ensure_clean_npz(pkl_path)
            comps = np.load(npz_path)["hands_components"].astype(np.float32)
            self.hand_components[side] = torch.from_numpy(comps).to(self.device)
            # DexYCB convention: use_pca=True, 45 PCA comps, flat_hand_mean=False
            self.layers[side] = smplx.MANO(
                model_path=str(npz_path),
                is_rhand=(side == "right"),
                use_pca=False,
                flat_hand_mean=False,
                ext="npz",
            ).to(self.device)

        # Fingertip vertex indices matching manopth / DexYCB
        self.tip_indices = {
            "right": [745, 317, 444, 556, 673],
            "left": [745, 317, 445, 556, 673],
        }

    @torch.no_grad()
    def get_hand_vertices_and_joints(
        self,
        mano_pose: np.ndarray,
        mano_trans: np.ndarray,
        mano_betas: np.ndarray,
        side: str = "right",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (vertices (778, 3), joints_21 (21, 3)) in camera coords (meters)."""
        layer = self.layers[side]

        pose_t = torch.as_tensor(mano_pose, dtype=torch.float32, device=self.device).reshape(1, 48)
        trans_t = torch.as_tensor(mano_trans, dtype=torch.float32, device=self.device).reshape(1, 3)
        betas_t = torch.as_tensor(mano_betas, dtype=torch.float32, device=self.device).reshape(1, 10)

        hand_pose_aa = torch.matmul(pose_t[:, 3:48], self.hand_components[side])
        out = layer(
            global_orient=pose_t[:, :3],
            hand_pose=hand_pose_aa,
            betas=betas_t,
            transl=trans_t,
        )
        verts = out.vertices[0].cpu().numpy()   # (778, 3)
        j16 = out.joints[0].cpu().numpy()       # (16, 3)
        tips = verts[self.tip_indices[side]]    # (5, 3)

        # Reorder 16 MANO joints + 5 fingertips into DexYCB 21-joint order
        joints_21 = np.concatenate([
            j16[0:1],    # 0: wrist
            j16[13:16],  # 1-3: thumb
            tips[0:1],   # 4: thumb tip
            j16[1:4],    # 5-7: index
            tips[1:2],   # 8: index tip
            j16[4:7],    # 9-11: middle
            tips[2:3],   # 12: middle tip
            j16[10:13],  # 13-15: ring
            tips[3:4],   # 16: ring tip
            j16[7:10],   # 17-19: little
            tips[4:5],   # 20: little tip
        ], axis=0)

        return verts, joints_21