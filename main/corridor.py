"""
Perspective Forward Corridor Geometry & Clearance Analysis.
Models the pedestrian's forward stepping cone on ground plane and compute-saving ROI.
"""

from typing import Dict, Tuple, Optional
import cv2
import numpy as np


class ForwardTrapezoidCorridor:
    """
    Perspective ground corridor modeling the user's immediate forward stepping path.
    """
    def __init__(
        self,
        bottom_width_ratio: float = 0.46,
        top_width_ratio: float = 0.18,
        top_y_ratio: float = 0.65,
        bottom_y_ratio: float = 1.00
    ):
        self.bottom_width_ratio = bottom_width_ratio
        self.top_width_ratio = top_width_ratio
        self.top_y_ratio = top_y_ratio
        self.bottom_y_ratio = bottom_y_ratio

    def get_polygon_points(self, h: int, w: int) -> np.ndarray:
        """Returns 4 vertices (x, y) of the level, symmetrical perspective trapezoid corridor."""
        y_bot = int(h * self.bottom_y_ratio) - 1
        y_top = int(h * self.top_y_ratio)

        x_bot_half = int(w * self.bottom_width_ratio * 0.5)
        x_top_half = int(w * self.top_width_ratio * 0.5)
        cx = w // 2

        pt1 = (cx - x_bot_half, y_bot)  # Bottom-left
        pt2 = (cx - x_top_half, y_top)  # Top-left
        pt3 = (cx + x_top_half, y_top)  # Top-right
        pt4 = (cx + x_bot_half, y_bot)  # Bottom-right

        return np.array([pt1, pt2, pt3, pt4], dtype=np.int32)

    def get_bounding_box(self, h: int, w: int, margin_ratio: float = 0.15) -> Tuple[int, int, int, int]:
        """
        Returns (xmin, ymin, xmax, ymax) of the corridor bounding box with optional padding margin.
        This defines the exact sub-window Region of Interest (ROI) for compute-saving YOLO detection.
        """
        pts = self.get_polygon_points(h, w)
        xmin_poly, xmax_poly = int(np.min(pts[:, 0])), int(np.max(pts[:, 0]))
        ymin_poly, ymax_poly = int(np.min(pts[:, 1])), int(np.max(pts[:, 1]))

        bw = max(xmax_poly - xmin_poly, 1)
        bh = max(ymax_poly - ymin_poly, 1)
        pad_x = int(bw * margin_ratio)
        pad_y = int(bh * margin_ratio)

        xmin = max(0, xmin_poly - pad_x)
        ymin = max(0, ymin_poly - pad_y)
        xmax = min(w, xmax_poly + pad_x)
        ymax = min(h, ymax_poly + pad_y)
        return xmin, ymin, xmax, ymax

    def create_mask(self, h: int, w: int) -> np.ndarray:
        """Creates binary mask of the trapezoid corridor."""
        mask = np.zeros((h, w), dtype=np.uint8)
        pts = self.get_polygon_points(h, w)
        cv2.fillPoly(mask, [pts], 255)
        return mask

    def create_subdivided_masks(self, h: int, w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Creates full corridor mask, left-half mask, and right-half mask
        split along the symmetry center axis.
        """
        corr_mask = self.create_mask(h, w)
        cx = w // 2

        left_mask = np.zeros((h, w), dtype=np.uint8)
        left_mask[:, :cx] = corr_mask[:, :cx]

        right_mask = np.zeros((h, w), dtype=np.uint8)
        right_mask[:, cx:] = corr_mask[:, cx:]

        return corr_mask, left_mask, right_mask

    def analyze_corridor(
        self,
        safe_walkable: np.ndarray,
        hazard_union: np.ndarray,
        depth_meters: Optional[np.ndarray] = None,
        avoidance_margin: float = 15.0
    ) -> Dict[str, any]:
        """
        Calculates overall clearance, nearest obstacle distance, and bilateral
        (left vs. right) metrics with avoidance guidance action.
        """
        h, w = safe_walkable.shape[:2]
        corr_mask, left_mask, right_mask = self.create_subdivided_masks(h, w)

        total_corr_px = max(np.count_nonzero(corr_mask), 1)
        total_left_px = max(np.count_nonzero(left_mask), 1)
        total_right_px = max(np.count_nonzero(right_mask), 1)

        # Walkable pixels
        walkable_in_corr = np.count_nonzero(cv2.bitwise_and(safe_walkable, corr_mask))
        walkable_left = np.count_nonzero(cv2.bitwise_and(safe_walkable, left_mask))
        walkable_right = np.count_nonzero(cv2.bitwise_and(safe_walkable, right_mask))

        clearance_pct = (walkable_in_corr / total_corr_px) * 100.0
        left_clearance_pct = (walkable_left / total_left_px) * 100.0
        right_clearance_pct = (walkable_right / total_right_px) * 100.0

        # Hazards per region
        hazards_in_corr = cv2.bitwise_and(hazard_union, corr_mask)
        hazards_left = cv2.bitwise_and(hazard_union, left_mask)
        hazards_right = cv2.bitwise_and(hazard_union, right_mask)

        # Depth distances
        def get_nearest_dist(hazards: np.ndarray) -> float:
            if depth_meters is not None and np.any(hazards):
                obstacle_depths = depth_meters[hazards > 0]
                return float(np.percentile(obstacle_depths, 5))
            elif depth_meters is not None:
                return 6.0
            return 3.0

        nearest_obstacle_dist = get_nearest_dist(hazards_in_corr)
        left_nearest_dist = get_nearest_dist(hazards_left)
        right_nearest_dist = get_nearest_dist(hazards_right)

        # Avoidance Decision Rule
        stop_dist_thresh = 1.25
        caution_dist_thresh = 2.40
        stop_clearance_thresh = 30.0

        left_blocked = (left_nearest_dist < stop_dist_thresh) or (left_clearance_pct < stop_clearance_thresh)
        right_blocked = (right_nearest_dist < stop_dist_thresh) or (right_clearance_pct < stop_clearance_thresh)

        left_caution = (left_nearest_dist < caution_dist_thresh) or (left_clearance_pct < 65.0)
        right_caution = (right_nearest_dist < caution_dist_thresh) or (right_clearance_pct < 65.0)

        if left_blocked and right_blocked:
            guidance = "STOP"
        elif right_blocked and not left_blocked:
            guidance = "MOVE LEFT"
        elif left_blocked and not right_blocked:
            guidance = "MOVE RIGHT"
        elif right_caution and not left_caution:
            guidance = "MOVE LEFT"
        elif left_caution and not right_caution:
            guidance = "MOVE RIGHT"
        elif left_clearance_pct >= right_clearance_pct + avoidance_margin:
            guidance = "MOVE LEFT"
        elif right_clearance_pct >= left_clearance_pct + avoidance_margin:
            guidance = "MOVE RIGHT"
        elif left_caution or right_caution:
            if left_clearance_pct > right_clearance_pct:
                guidance = "MOVE LEFT"
            elif right_clearance_pct > left_clearance_pct:
                guidance = "MOVE RIGHT"
            else:
                guidance = "STOP" if (left_blocked or right_blocked) else "STRAIGHT"
        else:
            guidance = "STRAIGHT"

        return {
            "clearance_pct": clearance_pct,
            "nearest_dist_m": nearest_obstacle_dist,
            "left_clearance_pct": left_clearance_pct,
            "right_clearance_pct": right_clearance_pct,
            "left_nearest_dist_m": left_nearest_dist,
            "right_nearest_dist_m": right_nearest_dist,
            "guidance": guidance,
            "polygon_pts": self.get_polygon_points(h, w),
            "mask": corr_mask,
            "left_mask": left_mask,
            "right_mask": right_mask
        }

    def draw_corridor_rails(
        self,
        canvas: np.ndarray,
        corridor_info: Dict[str, any],
        state_color: Tuple[int, int, int],
        draw_distance_rungs: bool = True
    ) -> np.ndarray:
        """Draws level perspective corridor rails, center divider, and bilateral sub-region tints."""
        pts = corridor_info["polygon_pts"]
        pt_bl, pt_tl, pt_tr, pt_br = pts

        # 1. Bilateral corridor tints (highlighting clearer vs obstructed side)
        left_mask = corridor_info.get("left_mask")
        right_mask = corridor_info.get("right_mask")

        if left_mask is not None and right_mask is not None:
            fill_overlay = np.zeros_like(canvas)
            left_col = corridor_info.get("left_color", state_color)
            right_col = corridor_info.get("right_color", state_color)

            fill_overlay[left_mask > 0] = [int(c * 0.18) for c in left_col]
            fill_overlay[right_mask > 0] = [int(c * 0.18) for c in right_col]
            cv2.addWeighted(canvas, 1.0, fill_overlay, 0.35, 0, canvas)
        elif corridor_info.get("mask") is not None:
            fill_overlay = np.zeros_like(canvas)
            fill_overlay[corridor_info["mask"] > 0] = [int(c * 0.20) for c in state_color]
            cv2.addWeighted(canvas, 1.0, fill_overlay, 0.35, 0, canvas)

        # 2. Symmetrical perspective side rails & top boundary
        cv2.line(canvas, tuple(pt_bl), tuple(pt_tl), state_color, 2, cv2.LINE_AA)
        cv2.line(canvas, tuple(pt_br), tuple(pt_tr), state_color, 2, cv2.LINE_AA)
        cv2.line(canvas, tuple(pt_tl), tuple(pt_tr), state_color, 1, cv2.LINE_AA)

        # 3. Center corridor dividing line (dashed perspective line)
        pt_top_center = ((pt_tl[0] + pt_tr[0]) // 2, pt_tl[1])
        pt_bot_center = ((pt_bl[0] + pt_br[0]) // 2, pt_bl[1])
        
        # Draw dashed center divider
        num_dashes = 12
        for i in range(num_dashes):
            if i % 2 == 0:
                t1 = i / num_dashes
                t2 = (i + 1) / num_dashes
                p1 = (int(pt_bot_center[0] + t1 * (pt_top_center[0] - pt_bot_center[0])),
                      int(pt_bot_center[1] + t1 * (pt_top_center[1] - pt_bot_center[1])))
                p2 = (int(pt_bot_center[0] + t2 * (pt_top_center[0] - pt_bot_center[0])),
                      int(pt_bot_center[1] + t2 * (pt_top_center[1] - pt_bot_center[1])))
                cv2.line(canvas, p1, p2, (200, 200, 200), 1, cv2.LINE_AA)

        # 4. Horizontal depth distance rungs (at 25%, 50%, 75% depth)
        if draw_distance_rungs:
            y_bot = pt_bl[1]
            y_top = pt_tl[1]
            for t in [0.25, 0.50, 0.75]:
                y_rung = int(y_bot + t * (y_top - y_bot))
                x_left = int(pt_bl[0] + t * (pt_tl[0] - pt_bl[0]))
                x_right = int(pt_br[0] + t * (pt_tr[0] - pt_br[0]))
                cv2.line(canvas, (x_left, y_rung), (x_right, y_rung), state_color, 1, cv2.LINE_AA)

        return canvas
