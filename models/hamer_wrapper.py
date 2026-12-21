import torch
import torch.nn as nn
from hamer.models import load_hamer


class HaMeRWrapper(nn.Module):
    """Run pretrained HaMeR on normalized DexYCB hand crops."""

    def __init__(self, checkpoint_path: str):
        super().__init__()
        self.hamer, self.model_cfg = load_hamer(checkpoint_path)

    def forward(self, batch: dict) -> dict:
        """Return joints, vertices and crop camera in the original hand orientation.

        3D points are in MANO space (meters), without camera translation.
        2D points are centered, normalized crop coordinates. pred_mano_params
        stays in HaMeR's right-hand convention, even when is_left is True.
        """
        images = batch["image"]  # [B, 3, 256, 256]
        mano_side = batch["mano_side"]
        if len(mano_side) != images.shape[0] or any(
            side not in ("left", "right") for side in mano_side
        ):
            raise ValueError("Expected one 'left' or 'right' label per image.")

        # HaMeR expects right hands and performs its own lateral crop.
        is_left = torch.tensor(
            [side == "left" for side in mano_side],
            dtype=torch.bool,
            device=images.device,
        )  # [B]
        hamer_images = torch.where(
            is_left[:, None, None, None], images.flip(-1), images
        )
        output = self.hamer({"img": hamer_images})

        # Undo the reflection without modifying tensors needed by autograd.
        one = torch.ones_like(is_left, dtype=images.dtype)
        sign_x = torch.where(is_left, -one, one)
        xyz = torch.stack((sign_x, one, one), dim=-1)  # [B, 3]
        cam = torch.stack((one, sign_x, one), dim=-1)  # (scale, tx, ty)

        return {
            **output,
            "is_left": is_left,
            "pred_keypoints_3d": output["pred_keypoints_3d"] * xyz[:, None, :],
            "pred_vertices": output["pred_vertices"] * xyz[:, None, :],
            "pred_keypoints_2d": output["pred_keypoints_2d"] * xyz[:, None, :2],
            "pred_cam_t": output["pred_cam_t"] * xyz,
            "pred_cam": output["pred_cam"] * cam,
        }
