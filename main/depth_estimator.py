"""
Monocular Metric Depth Estimation & Adaptive Safety Buffer Module.
Uses Depth Anything V2 to infer physical distances in meters and compute clearance buffers.
"""

from typing import Tuple, Optional
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import pipeline


class DepthEstimator:
    """
    Monocular metric depth estimation using Depth Anything V2.
    Computes physical distance maps in meters and depth-adaptive safety buffers.
    """
    def __init__(
        self,
        model_name: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: Optional[str] = None,
        min_depth_m: float = 0.5,
        max_depth_m: float = 8.0
    ):
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m

        if device is None:
            if torch.backends.mps.is_available():
                self.device_str = "mps"
            elif torch.cuda.is_available():
                self.device_str = "cuda"
            else:
                self.device_str = "cpu"
        else:
            self.device_str = device

        print(f"[DepthEstimator] Loading model '{model_name}' on {self.device_str.upper()}...")
        # Pipeline handles transforms & tensor conversion efficiently
        self.pipe = pipeline(
            "depth-estimation",
            model=model_name,
            device=self.device_str
        )
        print(f"[DepthEstimator] Depth model loaded (Range: {min_depth_m}m - {max_depth_m}m).")

    def estimate_depth(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimates depth for a frame.

        Returns:
            depth_meters (np.ndarray): Physical distance in meters (H, W) float32.
            depth_colormap (np.ndarray): Colored visual representation (Inferno BGR).
        """
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)

        result = self.pipe(pil_img)
        depth_map = np.array(result["depth"]).astype(np.float32)

        # Resize to original frame resolution
        if depth_map.shape != (h, w):
            depth_map = cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)

        # Normalize relative depth [0.0 (near), 1.0 (far)]
        d_min, d_max = depth_map.min(), depth_map.max()
        norm_depth = (depth_map - d_min) / max(d_max - d_min, 1e-5)

        # Convert to metric physical distance (inverse depth modeling)
        # norm_depth = 1.0 (nearest) -> min_depth_m; norm_depth = 0.0 (farthest) -> max_depth_m
        depth_meters = self.min_depth_m + (1.0 - norm_depth) * (self.max_depth_m - self.min_depth_m)

        # Generate visual colormap (Inferno)
        depth_vis = (norm_depth * 255.0).astype(np.uint8)
        depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)

        return depth_meters, depth_colormap

    def compute_physical_safety_buffer(
        self,
        hazard_mask: np.ndarray,
        depth_meters: np.ndarray,
        physical_buffer_m: float = 0.35
    ) -> np.ndarray:
        """
        Creates distance-dependent safety dilation around obstacles:
        Close obstacles get larger pixel buffers; distant obstacles get smaller pixel buffers.
        """
        if not np.any(hazard_mask):
            return hazard_mask

        # Divide ground into 3 depth zones for efficient vectorized dilation
        dilated_hazard = np.zeros_like(hazard_mask)

        # Near zone (< 1.8m) -> large pixel buffer (~15px)
        near_mask = cv2.bitwise_and(hazard_mask, (depth_meters < 1.8).astype(np.uint8) * 255)
        if np.any(near_mask):
            k_near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            dilated_hazard = cv2.bitwise_or(dilated_hazard, cv2.dilate(near_mask, k_near))

        # Mid zone (1.8m - 3.5m) -> medium pixel buffer (~9px)
        mid_mask = cv2.bitwise_and(hazard_mask, ((depth_meters >= 1.8) & (depth_meters < 3.5)).astype(np.uint8) * 255)
        if np.any(mid_mask):
            k_mid = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            dilated_hazard = cv2.bitwise_or(dilated_hazard, cv2.dilate(mid_mask, k_mid))

        # Far zone (>= 3.5m) -> small pixel buffer (~5px)
        far_mask = cv2.bitwise_and(hazard_mask, (depth_meters >= 3.5).astype(np.uint8) * 255)
        if np.any(far_mask):
            k_far = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            dilated_hazard = cv2.bitwise_or(dilated_hazard, cv2.dilate(far_mask, k_far))

        return dilated_hazard
