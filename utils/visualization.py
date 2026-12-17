from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import yaml

from utils.config import MANO_BONES

def load_camera_intrinsics(calibration_dir: str | Path, serial: str)-> np.ndarray:

    #load camera instrinsic matrix
    intrinsics_path=Path(calibration_dir) / "intrinsics"/f"{serial}_640x480.yml"
    if not intrinsics_path.exists():
        raise FileNotFoundError(f"Intrinsics file not found: {intrinsics_path}")

    with open(intrinsics_path, "r", encoding="utf-8") as f:
        data = yaml.unsafe_load(f)

    c=data["color"]
    K=np.array([[c["fx"], 0.0, c["ppx"]], [0.0, c["fy"], c["ppy"]], [0.0, 0.0, 1.0]], dtype=np.float32)

    return K

def project_3d_to_2d(points_3d: np.ndarray, K: np.ndarray)-> np.ndarray:
    proj=(K @ points_3d.T).T 
    z=np.clip(proj[:, 2:3], a_min=1e-6, a_max=None)
    return proj[:, :2]/z

def plot_inspection_sample(rgb: np.ndarray, depth: np.ndarray, joint_2d: np.ndarray, pose_y: np.ndarray| None=None, ycb_ids: list[int] | None=None, K: np.ndarray | None=None, axis_len: float=0.08, title: str= "", )-> plt.Figure:
    fig, axes =plt.subplots(1,3,figsize=(16, 4.5))

    #original rgb
    axes[0].imshow(rgb)
    axes[0].set_title(f"RGB {title}".strip())
    axes[0].axis("off")

    #depth map with colorbar
    valid_depth = depth[depth>0]
    if valid_depth.size > 0:
        vmin = float(np.percentile(valid_depth, 2))
        vmax = float(np.percentile(valid_depth, 98))
    else:
        vmin, vmax = None, None
    im=axes[1].imshow(depth, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[1].set_title("Depth (mm)")
    axes[1].axis("off")
    plt.colorbarim(im, ax=axes[1], fraction=0.046, pad=0.04)

    #rgb + overlay
    axes[2].imshow(rgb)
    axes[2].set_title("Hand 2D joints + Object poses")
    axes[2].axis("off")

    #2D hand skeleton if it is valid
    valid=(joint_2d[:, 0]>=0) & (joint_2d[:, 1]>=0)
    if np.any(valid):
        axes[2].scatter(joint_2d[valid, 0], joint_2d[valid, 1], c="lime", s=12, zorder=4)
        for a, b in MANO_BONES:
            if valid[a] and valid[b]:
                axes[2].plot([joint_2d[a,0], joint_2d[b,0]], [joint_2d[a,1], joint_2d[b,1]], color="yellow", linewidth=1.2, zorder=3)

    #3d axes for each object of the scene
    if pose_y is not None and K is not None:
        #origin and axes
        axes_local=np.array([[0.0, 0.0, 0.0], [axis_len, 0.0, 0.0], [0.0, axis_len, 0.0], [0.0, 0.0, axis_len]], dtype=np.float32)
        colors=["red", "lime", "deepskyblue"]

        for i,pose in enumerate(pose_y):
            R=pose[:, :3] #rotation matrix
            t=pose[:, 3] #translation matrix
            if np.allclose(pose, 0) or t[2]<=0:
                continue

            #project points in 2D
            pts_cam= (R @ axes_local.T).T + t
            pts_2d=project_3d_to_2d(pts_cam, K)
            origin=pts_2d[0]

            for ax_idx, col in enumerate(colors, start=1):
                tip=pts_2d[ax_idx]
                axes[2].plot([origin[0], tip[0]], [origin[1], tip[1]], color=col, linewidth=2.0, zorder=5,)

            if ycb_ids is not None and i<len(ycb_ids):
                axes[2].text(origin[0], origin[1] - 5, f"id:{ycb_ids[i]}", color="white", fontsize=8, weight="bold", bbox=dict(facecolor="black", alpha=0.5, pad=1), )

    plt.tight_layout()
    return fig