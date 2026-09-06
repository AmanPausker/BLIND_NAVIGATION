"""
Instance-Level Nano YOLO Object Detection in Corridor ROI.
Restricted strictly to the Forward Corridor Region of Interest to conserve compute.
Identifies discrete obstacles and labels specific blocking hazards.
"""

from typing import Dict, List, Tuple, Optional
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .corridor import ForwardTrapezoidCorridor


class CorridorObjectDetector:
    """
    Instance-level object detector using Nano YOLO (v10n or v8n) restricted strictly
    to the Forward Corridor Region of Interest (ROI) to save compute.
    Identifies discrete obstacles and labels specific blocking hazards (e.g. Chair, Person, Plant).
    """
    def __init__(
        self,
        model_name: str = "yolov10n.pt",
        device: Optional[str] = None,
        conf_thresh: float = 0.25,
        roi_margin: float = 0.15
    ):
        self.model_name = model_name
        self.conf_thresh = conf_thresh
        self.roi_margin = roi_margin

        if device is None:
            if torch.backends.mps.is_available():
                self.device_str = "mps"
            elif torch.cuda.is_available():
                self.device_str = "cuda"
            else:
                self.device_str = "cpu"
        else:
            self.device_str = device

        print(f"[YOLO] Loading Nano model '{model_name}' on {self.device_str.upper()}...")
        self.model = YOLO(model_name)
        # Warm-up inference
        dummy = torch.zeros((1, 3, 256, 256))
        self.model.predict(dummy, device=self.device_str, verbose=False)
        print(f"[YOLO] Nano model loaded successfully for Corridor ROI detection.")

    def detect_in_corridor(
        self,
        frame_bgr: np.ndarray,
        corridor: ForwardTrapezoidCorridor,
        corridor_mask: np.ndarray,
        depth_meters: Optional[np.ndarray] = None,
        hazard_mask: Optional[np.ndarray] = None,
        masks: Optional[Dict[str, np.ndarray]] = None,
        nav_state: str = "CLEAR"
    ) -> Dict[str, any]:
        """
        Executes YOLO inference strictly on the cropped Corridor ROI,
        maps detections back to full-frame coordinates, and isolates blocking hazards.
        """
        h, w = frame_bgr.shape[:2]
        xmin, ymin, xmax, ymax = corridor.get_bounding_box(h, w, self.roi_margin)

        if xmax <= xmin or ymax <= ymin:
            return {
                "roi_bbox": (0, 0, w, h),
                "detections": [],
                "corridor_detections": [],
                "blocking_hazard": None,
                "blocking_label": "None (Path Clear)" if nav_state == "CLEAR" else "Hazard"
            }

        # Crop ROI sub-window
        crop = frame_bgr[ymin:ymax, xmin:xmax]
        results = self.model.predict(crop, conf=self.conf_thresh, device=self.device_str, verbose=False)

        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label = self.model.names[cls_id]
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy()

                # Map back to full frame coordinates
                fx1 = int(round(xyxy[0] + xmin))
                fy1 = int(round(xyxy[1] + ymin))
                fx2 = int(round(xyxy[2] + xmin))
                fy2 = int(round(xyxy[3] + ymin))

                # Clamp to frame bounds
                fx1, fy1 = max(0, fx1), max(0, fy1)
                fx2, fy2 = min(w, fx2), min(h, fy2)

                if fx2 <= fx1 or fy2 <= fy1:
                    continue

                # Check intersection with perspective corridor polygon mask
                box_corridor_crop = corridor_mask[fy1:fy2, fx1:fx2]
                overlap_px = int(np.count_nonzero(box_corridor_crop))
                box_area = max((fx2 - fx1) * (fy2 - fy1), 1)
                overlap_ratio = overlap_px / box_area

                # Check object ground contact point (bottom-center footprint)
                bc_x = min(max(0, int((fx1 + fx2) * 0.5)), w - 1)
                bc_y = min(max(0, int(fy2 - 1)), h - 1)
                footprint_in_corr = corridor_mask[bc_y, bc_x] > 0

                in_corridor = (overlap_px > 0 and overlap_ratio > 0.05) or footprint_in_corr

                # Extract metric distance from depth map if available
                dist_m = None
                if depth_meters is not None:
                    obj_depths = depth_meters[fy1:fy2, fx1:fx2]
                    if in_corridor and overlap_px > 0:
                        inter_depths = obj_depths[box_corridor_crop > 0]
                        if len(inter_depths) > 0:
                            dist_m = float(np.percentile(inter_depths, 10))
                        else:
                            dist_m = float(np.percentile(obj_depths, 10))
                    else:
                        dist_m = float(np.percentile(obj_depths, 10))

                detections.append({
                    "label": label,
                    "conf": conf,
                    "box": (fx1, fy1, fx2, fy2),
                    "dist_m": dist_m,
                    "in_corridor": in_corridor,
                    "overlap_px": overlap_px
                })

        # Separate detections located within the corridor
        corridor_dets = [d for d in detections if d["in_corridor"]]
        corridor_dets.sort(key=lambda d: d["dist_m"] if d["dist_m"] is not None else 999.0)

        # Identify specific blocking hazard
        blocking_hazard = None
        blocking_label = "None (Path Clear)"

        if nav_state in ("STOP", "CAUTION"):
            if corridor_dets:
                blocking_hazard = corridor_dets[0]
                dist_str = f" ({blocking_hazard['dist_m']:.1f}m)" if blocking_hazard['dist_m'] is not None else ""
                blocking_label = f"{blocking_hazard['label'].capitalize()}{dist_str}"
            else:
                # SegFormer fallback: What is obstructing the corridor?
                if hazard_mask is not None and masks is not None:
                    corr_hazards = cv2.bitwise_and(hazard_mask, corridor_mask)
                    if np.any(corr_hazards):
                        wall_overlap = np.count_nonzero(cv2.bitwise_and(masks.get("wall", np.zeros_like(corridor_mask)), corr_hazards))
                        road_overlap = np.count_nonzero(cv2.bitwise_and(masks.get("road", np.zeros_like(corridor_mask)), corr_hazards))
                        obj_overlap = np.count_nonzero(cv2.bitwise_and(masks.get("object", np.zeros_like(corridor_mask)), corr_hazards))

                        max_cnt = max(wall_overlap, road_overlap, obj_overlap)
                        if max_cnt == wall_overlap and wall_overlap > 0:
                            blocking_label = "Wall / Barrier"
                        elif max_cnt == road_overlap and road_overlap > 0:
                            blocking_label = "Vehicular Road"
                        else:
                            blocking_label = "Obstacle / Hazard"
                    else:
                        blocking_label = "Corridor Blocked"
                else:
                    blocking_label = "Corridor Blocked"
        elif corridor_dets:
            # When CLEAR, notice approaching corridor objects
            closest = corridor_dets[0]
            dist_str = f" ({closest['dist_m']:.1f}m)" if closest['dist_m'] is not None else ""
            blocking_label = f"Approaching {closest['label'].capitalize()}{dist_str}"

        return {
            "roi_bbox": (xmin, ymin, xmax, ymax),
            "detections": detections,
            "corridor_detections": corridor_dets,
            "blocking_hazard": blocking_hazard,
            "blocking_label": blocking_label
        }
