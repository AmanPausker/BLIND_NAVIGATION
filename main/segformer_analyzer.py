"""
SegFormer Semantic Segmentation & Walkable Area Pipeline Orchestrator.
Fuses ADE20K semantics, Depth Anything V2 metric depth, Corridor Nano YOLO detection,
and Navigation State Machine.
"""

from typing import Dict, Tuple, Optional
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

from .state_machine import NavigationStateMachine
from .temporal_smoother import TemporalSmoother
from .depth_estimator import DepthEstimator
from .corridor import ForwardTrapezoidCorridor
from .object_detector import CorridorObjectDetector


class SegFormerWalkableAnalyzer:
    """
    Integrated Perception Module: SegFormer Semantic Segmentation + Depth-Aware Corridor +
    Corridor Nano YOLO Instance Detection + State Machine.
    """

    ROAD_KEYWORDS = ['road', 'route', 'runway', 'highway', 'street', 'freeway', 'motorway']
    WALKABLE_KEYWORDS = ['floor', 'flooring', 'sidewalk', 'pavement', 'earth', 'ground', 'path',
                         'pathway', 'carpet', 'rug', 'carpeting', 'grass', 'sand', 'field',
                         'walkway', 'terrain', 'stair', 'step']
    WALL_KEYWORDS = ['wall', 'building', 'edifice', 'fence', 'fencing', 'balustrade',
                     'banister', 'railing', 'handrail', 'column', 'pillar', 'house',
                     'skyscraper', 'bridge', 'structure', 'barrier', 'guardrail']
    SKY_CEILING_KEYWORDS = ['sky', 'ceiling']

    def __init__(
        self,
        model_name: str = "nvidia/segformer-b0-finetuned-ade-512-512",
        device: Optional[str] = None,
        use_depth: bool = True,
        use_yolo: bool = True,
        yolo_model_name: str = "yolov10n.pt",
        yolo_conf: float = 0.25,
        roi_margin: float = 0.15,
        avoidance_margin: float = 15.0,
        corridor_bottom_w: float = 0.46,
        corridor_top_w: float = 0.18,
        corridor_top_y: float = 0.65
    ):
        self.model_name = model_name
        self.use_depth = use_depth
        self.use_yolo = use_yolo
        self.avoidance_margin = avoidance_margin

        if device is None:
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        print(f"[SegFormer] Loading model '{model_name}' on device: {self.device}...")
        self.processor = SegformerImageProcessor.from_pretrained(model_name)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        self.corridor = ForwardTrapezoidCorridor(
            bottom_width_ratio=corridor_bottom_w,
            top_width_ratio=corridor_top_w,
            top_y_ratio=corridor_top_y
        )
        self.smoother = TemporalSmoother()
        self.state_machine = NavigationStateMachine()

        # Initialize Depth Estimator
        self.depth_estimator = DepthEstimator(device=str(self.device)) if use_depth else None

        # Initialize Corridor Nano YOLO Object Detector
        self.object_detector = None
        if use_yolo:
            self.object_detector = CorridorObjectDetector(
                model_name=yolo_model_name,
                device=str(self.device),
                conf_thresh=yolo_conf,
                roi_margin=roi_margin
            )

        # Parse model classes
        self.id2label = self.model.config.id2label
        self._categorize_classes()
        print(f"[SegFormer] Initialized with {len(self.id2label)} classes, Depth, Corridor YOLO & L/R Avoidance.")

    def _categorize_classes(self):
        """Categorize labels into Roads, Walkable, Walls, Sky/Ceiling, and Objects."""
        import re
        self.road_class_ids = set()
        self.walkable_class_ids = set()
        self.wall_class_ids = set()
        self.sky_ceiling_class_ids = set()
        self.object_class_ids = set()

        for class_id, label in self.id2label.items():
            label_clean = label.lower().strip()
            tokens = set(re.findall(r'\b\w+\b', label_clean))

            if any(kw in tokens for kw in self.ROAD_KEYWORDS):
                self.road_class_ids.add(class_id)
            elif any(kw in tokens for kw in self.WALKABLE_KEYWORDS):
                self.walkable_class_ids.add(class_id)
            elif any(kw in tokens for kw in self.WALL_KEYWORDS):
                self.wall_class_ids.add(class_id)
            elif any(kw in tokens for kw in self.SKY_CEILING_KEYWORDS):
                self.sky_ceiling_class_ids.add(class_id)
            else:
                self.object_class_ids.add(class_id)

    @torch.no_grad()
    def predict_semantic_map(self, image_bgr: np.ndarray) -> np.ndarray:
        """Run forward pass of SegFormer."""
        h, w = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        inputs = self.processor(images=image_rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model(**inputs)
        upsampled_logits = F.interpolate(
            outputs.logits,
            size=(h, w),
            mode="bilinear",
            align_corners=False
        )

        return torch.argmax(upsampled_logits, dim=1)[0].cpu().numpy().astype(np.uint8)

    def extract_masks(self, seg_map: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract binary masks for Roads, Walkable surfaces, Walls, Objects, and Sky."""
        h, w = seg_map.shape
        road_mask = np.zeros((h, w), dtype=np.uint8)
        walkable_mask = np.zeros((h, w), dtype=np.uint8)
        wall_mask = np.zeros((h, w), dtype=np.uint8)
        object_mask = np.zeros((h, w), dtype=np.uint8)
        sky_mask = np.zeros((h, w), dtype=np.uint8)

        for cid in np.unique(seg_map):
            pixel_match = (seg_map == cid)
            if cid in self.road_class_ids:
                road_mask[pixel_match] = 255
            elif cid in self.walkable_class_ids:
                walkable_mask[pixel_match] = 255
            elif cid in self.wall_class_ids:
                wall_mask[pixel_match] = 255
            elif cid in self.sky_ceiling_class_ids:
                sky_mask[pixel_match] = 255
            else:
                object_mask[pixel_match] = 255

        return {
            "road": road_mask,
            "walkable_raw": walkable_mask,
            "wall": wall_mask,
            "object": object_mask,
            "sky": sky_mask
        }

    def process_frame_pipeline(
        self,
        frame_bgr: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray, Dict[str, float], Dict[str, any], Optional[np.ndarray]]:
        """
        Complete perception pipeline: Semantic Segmentation + Metric Depth + Temporal Smoothing +
        Bilateral Avoidance + Corridor YOLO + State Machine.
        """
        seg_map = self.predict_semantic_map(frame_bgr)
        masks = self.extract_masks(seg_map)

        # Estimate Depth (in meters)
        depth_meters, depth_colormap = None, None
        if self.depth_estimator is not None:
            depth_meters, depth_colormap = self.depth_estimator.estimate_depth(frame_bgr)

        # Hazard union: Walls + Objects + Roads
        hazard_union = cv2.bitwise_or(masks["wall"], cv2.bitwise_or(masks["object"], masks["road"]))

        # Depth-Adaptive Safety Buffering
        if self.depth_estimator is not None and depth_meters is not None:
            dilated_hazards = self.depth_estimator.compute_physical_safety_buffer(hazard_union, depth_meters, physical_buffer_m=0.35)
        else:
            kernel_buf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            dilated_hazards = cv2.dilate(hazard_union, kernel_buf, iterations=1)

        # Safe Walkable Area calculation
        safe_walkable_raw = cv2.bitwise_and(masks["walkable_raw"], cv2.bitwise_not(dilated_hazards))

        # Temporal smoothing on the walkable mask
        safe_walkable = self.smoother.smooth_mask(safe_walkable_raw)

        # Analyze Forward Corridor with Bilateral Left/Right Subdivision
        raw_corridor_info = self.corridor.analyze_corridor(
            safe_walkable=safe_walkable,
            hazard_union=hazard_union,
            depth_meters=depth_meters,
            avoidance_margin=self.avoidance_margin
        )

        # Temporal smoothing on overall metrics
        smooth_clearance, smooth_dist = self.smoother.smooth_metrics(
            raw_corridor_info["clearance_pct"],
            raw_corridor_info["nearest_dist_m"]
        )

        # Temporal smoothing on bilateral (left vs right) metrics
        sm_l_clear, sm_r_clear, sm_l_dist, sm_r_dist = self.smoother.smooth_bilateral_metrics(
            raw_corridor_info["left_clearance_pct"],
            raw_corridor_info["right_clearance_pct"],
            raw_corridor_info["left_nearest_dist_m"],
            raw_corridor_info["right_nearest_dist_m"]
        )

        # Update Navigation State Machine
        nav_state, state_color = self.state_machine.update(smooth_dist, smooth_clearance)

        # Sub-region alert colors
        left_color = self.state_machine.get_zone_color(sm_l_dist, sm_l_clear)
        right_color = self.state_machine.get_zone_color(sm_r_dist, sm_r_clear)

        # Debounced directional guidance action
        if nav_state == self.state_machine.STATE_STOP:
            # If both sides are blocked or overall is STOP, prioritize emergency STOP
            if sm_l_dist < self.state_machine.stop_dist_thresh and sm_r_dist < self.state_machine.stop_dist_thresh:
                active_guidance = "STOP"
            else:
                active_guidance = raw_corridor_info["guidance"]
        else:
            active_guidance = raw_corridor_info["guidance"]

        debounced_guidance = self.state_machine.update_guidance(active_guidance)

        # Instance-Level Object Detection strictly in Corridor ROI
        yolo_info = {
            "roi_bbox": None,
            "detections": [],
            "corridor_detections": [],
            "blocking_hazard": None,
            "blocking_label": "None (Path Clear)" if nav_state == "CLEAR" else "Hazard"
        }
        if self.object_detector is not None:
            yolo_info = self.object_detector.detect_in_corridor(
                frame_bgr=frame_bgr,
                corridor=self.corridor,
                corridor_mask=raw_corridor_info["mask"],
                depth_meters=depth_meters,
                hazard_mask=hazard_union,
                masks=masks,
                nav_state=nav_state
            )

        corridor_info = {
            "clearance_pct": smooth_clearance,
            "nearest_dist_m": smooth_dist,
            "left_clearance_pct": sm_l_clear,
            "right_clearance_pct": sm_r_clear,
            "left_nearest_dist_m": sm_l_dist,
            "right_nearest_dist_m": sm_r_dist,
            "left_color": left_color,
            "right_color": right_color,
            "guidance": debounced_guidance,
            "status": nav_state,
            "color": state_color,
            "polygon_pts": raw_corridor_info["polygon_pts"],
            "mask": raw_corridor_info["mask"],
            "left_mask": raw_corridor_info["left_mask"],
            "right_mask": raw_corridor_info["right_mask"],
            "blocking_label": yolo_info["blocking_label"],
            "blocking_hazard": yolo_info["blocking_hazard"],
            "corridor_detections": yolo_info["corridor_detections"],
            "all_detections": yolo_info["detections"],
            "roi_bbox": yolo_info["roi_bbox"]
        }

        # Telemetry
        total_pixels = max(safe_walkable.size, 1)
        telemetry = {
            "walkable_pct": (np.count_nonzero(safe_walkable) / total_pixels) * 100.0,
            "road_pct": (np.count_nonzero(masks["road"]) / total_pixels) * 100.0,
            "wall_pct": (np.count_nonzero(masks["wall"]) / total_pixels) * 100.0,
            "object_pct": (np.count_nonzero(masks["object"]) / total_pixels) * 100.0,
            "corridor_clearance": smooth_clearance,
            "corridor_dist_m": smooth_dist,
            "left_clearance": sm_l_clear,
            "right_clearance": sm_r_clear,
            "left_dist_m": sm_l_dist,
            "right_dist_m": sm_r_dist,
            "guidance": debounced_guidance,
            "nav_state": nav_state,
            "blocking_hazard": yolo_info["blocking_label"],
            "corridor_objects": len(yolo_info["corridor_detections"])
        }

        return seg_map, masks, safe_walkable, telemetry, corridor_info, depth_colormap
