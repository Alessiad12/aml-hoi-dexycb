import cv2 
import numpy as np
from torchvision import transforms

def crop_hand_from_joints(
    image: np.ndarray,
    joint_2d: np.ndarray,
    crop_size: int = 256,
    scale: float = 1.8,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return the hand crop, transformed joints and original image geometry."""

    #in dexycb invalid frames (the ones where the hand is not visible) joint_2d is equal to -1
    h, w = image.shape[:2]
    valid=(joint_2d[:, 0]>=0) & (joint_2d[:, 1]>=0) & (joint_2d[:, 0]<w) & (joint_2d[:, 1]<h)
    if not np.any(valid):
        raise ValueError("No valid 2D hand joints found in this frame.")

    valid_joints = joint_2d[valid]
    x_min, y_min= valid_joints.min(axis=0)
    x_max, y_max= valid_joints.max(axis=0)

    #center and side of the bounding box around the hand
    cx= (x_min + x_max) /2.0
    cy= (y_min + y_max) /2.0
    box_size=max(x_max - x_min, y_max - y_min) * scale
    box_size= max(box_size, 32.0) 

    #set left top angle and scale factor to crop_size
    x1=cx - box_size / 2.0
    y1=cy - box_size /2.0
    s= crop_size / box_size

    #affine transformation matrix to crop and resize the hand region
    M = np.array([[s, 0.0, -s * x1], [0.0, s, -s * y1]], dtype=np.float32)
    cropped_image=cv2.warpAffine(image, M, (crop_size, crop_size), flags=cv2.INTER_LINEAR)

    #transform the 21 joint 2D
    cropped_joints=joint_2d.astype(np.float32).copy()
    cropped_joints[:, 0] = (cropped_joints[:, 0] - x1) * s
    cropped_joints[:, 1] = (cropped_joints[:, 1] - y1) * s

    # Keep the exact original-to-crop transform used by OpenCV.
    crop_info = {
        "box_center": np.array([cx, cy], dtype=np.float32),
        "box_size": np.float32(box_size),
        "img_size": np.array([w, h], dtype=np.float32),
        "crop_transform": M,
    }
    return cropped_image, cropped_joints, crop_info

def build_image_transforms(is_train: bool) ->transforms.Compose:
    ops: list = [transforms.ToPILImage()]

    if is_train: 
        #training (color jitter + random blur)
        ops.extend([
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
            transforms.RandomGrayscale(p=0.1),
            transforms.RandomAdjustSharpness(sharpness_factor=2.0, p=0.3),
        ])
        #validation and testing (normalization + standard dev)
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    if is_train:
        ops.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)))
    return transforms.Compose(ops)
