"""
Visualization & User Interface Rendering Module.
Provides HUD overlays, corridor rail drawing, YOLO bounding boxes with distance badges,
and 4-panel diagnostic dashboards.
"""

from typing import Dict, Tuple, Optional
import cv2
import numpy as np

from .corridor import ForwardTrapezoidCorridor

# Palette for 150 ADE20K classes
np.random.seed(42)
ADE20K_COLOR_MAP = np.random.randint(0, 255, size=(256, 3), dtype=np.uint8)
ADE20K_COLOR_MAP[0] = [180, 100, 100]    # Wall (Dark Slate Blue)
ADE20K_COLOR_MAP[1] = [140, 140, 140]    # Building (Gray)
ADE20K_COLOR_MAP[2] = [235, 206, 135]    # Sky (Sky Blue)
ADE20K_COLOR_MAP[3] = [50, 205, 50]      # Floor (Lime/Green)
ADE20K_COLOR_MAP[4] = [34, 139, 34]      # Tree (Forest Green)
ADE20K_COLOR_MAP[6] = [128, 128, 128]    # Road (Asphalt Gray)
ADE20K_COLOR_MAP[11] = [218, 112, 214]   # Sidewalk (Orchid)
ADE20K_COLOR_MAP[12] = [0, 0, 255]       # Person (Bright Red)


def colorize_seg_map(seg_map: np.ndarray) -> np.ndarray:
    """Map class IDs in seg_map to RGB color palette."""
    return ADE20K_COLOR_MAP[seg_map]


def draw_hud_overlay(
    image_bgr: np.ndarray,
    masks: Dict[str, np.ndarray],
    safe_walkable: np.ndarray,
    telemetry: Dict[str, float],
    corridor_info: Dict[str, any],
    corridor_analyzer: ForwardTrapezoidCorridor,
    fps: float = 0.0,
    draw_corridor: bool = True
) -> np.ndarray:
    """
    Draw clean translucent overlays, Forward Corridor, state machine banner,
    corridor YOLO instance detections with distance badges, and depth distance HUD.
    """
    output = image_bgr.copy()
    h, w = output.shape[:2]

    overlay = output.copy()

    # 1. Walls -> Slate Blue (BGR [255, 100, 0])
    wall_mask = masks["wall"] > 0
    overlay[wall_mask] = [255, 100, 0]

    # 2. Vehicular Roads -> Dark Red (BGR [15, 15, 140])
    road_mask = masks["road"] > 0
    overlay[road_mask] = [15, 15, 140]

    # 3. Objects / Obstacles -> Bright Crimson Red (BGR [0, 0, 235])
    object_mask = masks["object"] > 0
    overlay[object_mask] = [0, 0, 235]

    # 4. Safe Walkable Area -> Emerald Green (BGR [50, 205, 50])
    walkable_mask = safe_walkable > 0
    overlay[walkable_mask] = [50, 205, 50]

    # Alpha blend overlay
    alpha = 0.45
    cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0, output)

    # Contour outlines
    contours, _ = cv2.findContours(safe_walkable, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, (0, 255, 127), 2)

    if np.any(masks["road"]):
        road_contours, _ = cv2.findContours(masks["road"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, road_contours, -1, (10, 10, 180), 1)

    if np.any(masks["object"]):
        obs_contours, _ = cv2.findContours(masks["object"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, obs_contours, -1, (0, 0, 255), 1)

    # 5. Draw Forward Corridor with Dynamic State Color
    if draw_corridor and corridor_analyzer is not None and corridor_info is not None:
        output = corridor_analyzer.draw_corridor_rails(
            output,
            corridor_info,
            state_color=corridor_info["color"],
            draw_distance_rungs=True
        )

    # 6. Draw Corridor YOLO ROI and Instance Detections
    if corridor_info is not None:
        # Subtle Corridor ROI sub-window outline (demonstrates compute savings)
        roi_bbox = corridor_info.get("roi_bbox")
        if roi_bbox is not None:
            r_x1, r_y1, r_x2, r_y2 = roi_bbox
            cv2.rectangle(output, (r_x1, r_y1), (r_x2, r_y2), (120, 120, 120), 1, cv2.LINE_AA)
            cv2.putText(output, "YOLO Corridor ROI", (r_x1 + 6, max(r_y1 + 14, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)

        # Draw detected objects inside corridor
        corridor_dets = corridor_info.get("corridor_detections", [])
        blocking_obj = corridor_info.get("blocking_hazard")
        nav_state = corridor_info.get("status", "CLEAR")

        for det in corridor_dets:
            bx1, by1, bx2, by2 = det["box"]
            lbl = det["label"].capitalize()
            conf = det["conf"]
            dist_m = det.get("dist_m")
            dist_str = f" {dist_m:.1f}m" if dist_m is not None else ""

            is_blocking = (det == blocking_obj and nav_state in ("STOP", "CAUTION"))

            if is_blocking:
                box_color = (0, 0, 255) if nav_state == "STOP" else (0, 215, 255)
                thick = 2
                tag = f"[!] {lbl.upper()}{dist_str} [BLOCKING]"
            else:
                box_color = (0, 215, 255) if nav_state == "CAUTION" else (50, 255, 50)
                thick = 1
                tag = f"{lbl}{dist_str} ({int(conf*100)}%)"

            # Draw bounding box
            cv2.rectangle(output, (bx1, by1), (bx2, by2), box_color, thick)

            # Draw label tag with background box
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            tag_y1 = max(0, by1 - th - 8)
            tag_y2 = by1
            tag_x1 = bx1
            tag_x2 = min(w, bx1 + tw + 8)

            # Dark background behind tag
            cv2.rectangle(output, (tag_x1, tag_y1), (tag_x2, tag_y2), (0, 0, 0), -1)
            cv2.rectangle(output, (tag_x1, tag_y1), (tag_x2, tag_y2), box_color, 1)
            cv2.putText(output, tag, (tag_x1 + 4, tag_y2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255) if is_blocking else box_color, 1, cv2.LINE_AA)

    # Top-Left HUD Panel
    panel_w, panel_h = 420, 225
    if w > 430 and h > 240:
        hud_bg = output[10:10+panel_h, 10:10+panel_w].copy()
        black_panel = np.zeros_like(hud_bg)
        cv2.addWeighted(black_panel, 0.80, hud_bg, 0.20, 0, hud_bg)
        output[10:10+panel_h, 10:10+panel_w] = hud_bg

        cv2.rectangle(output, (10, 10), (10+panel_w, 10+panel_h), (255, 255, 255), 1)

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(output, "SEGFORMER + YOLO + DEPTH HUD", (20, 30), font, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(output, f"FPS: {fps:.1f}", (335, 30), font, 0.43, (0, 255, 255), 1, cv2.LINE_AA)

        # State Machine Banner Row
        state_str = corridor_info.get("status", "CLEAR")
        state_col = corridor_info.get("color", (50, 255, 50))
        dist_m = corridor_info.get("nearest_dist_m", 3.0)
        clear_pct = corridor_info.get("clearance_pct", 0.0)
        blocking_label = corridor_info.get("blocking_label", "None (Path Clear)")

        # Directional Guidance Action
        guidance = corridor_info.get("guidance", "STRAIGHT")
        if guidance == "MOVE LEFT":
            guidance_text = "<- MOVE LEFT (Obstacle on Right)"
            guidance_col = (0, 230, 255)  # Amber-Yellow
        elif guidance == "MOVE RIGHT":
            guidance_text = "MOVE RIGHT -> (Obstacle on Left)"
            guidance_col = (0, 230, 255)
        elif guidance == "STOP":
            guidance_text = "STOP (Path Fully Obstructed)"
            guidance_col = (0, 0, 255)    # Red
        else:
            guidance_text = "STRAIGHT (Path Clear Ahead)"
            guidance_col = (50, 255, 50)  # Green

        cv2.putText(output, f"STATE:  {state_str} (Obstacle: {dist_m:.1f}m)", (20, 50), font, 0.46, state_col, 2, cv2.LINE_AA)
        cv2.putText(output, f"ACTION: {guidance_text}", (20, 71), font, 0.48, guidance_col, 2, cv2.LINE_AA)

        # Bilateral Metrics
        l_clear = corridor_info.get("left_clearance_pct", clear_pct)
        r_clear = corridor_info.get("right_clearance_pct", clear_pct)
        l_dist = corridor_info.get("left_nearest_dist_m", dist_m)
        r_dist = corridor_info.get("right_nearest_dist_m", dist_m)
        cv2.putText(output, f"L/R Path: L: {l_clear:4.1f}% ({l_dist:3.1f}m) | R: {r_clear:4.1f}% ({r_dist:3.1f}m)", (20, 92), font, 0.42, (220, 220, 220), 1, cv2.LINE_AA)

        cv2.putText(output, f"HAZARD: {blocking_label}", (20, 112), font, 0.44, state_col, 1 if state_str == "CLEAR" else 2, cv2.LINE_AA)
        cv2.putText(output, f"Forward Corridor: {clear_pct:5.1f}% Clear", (20, 132), font, 0.42, state_col, 1, cv2.LINE_AA)

        # Surface Telemetry Rows
        cv2.putText(output, f"Safe Walkable (Path): {telemetry['walkable_pct']:5.1f}%", (20, 152), font, 0.41, (50, 255, 50), 1, cv2.LINE_AA)
        cv2.putText(output, f"Vehicular Road (Dark): {telemetry['road_pct']:5.1f}%", (20, 171), font, 0.41, (30, 30, 200), 1, cv2.LINE_AA)
        cv2.putText(output, f"Objects & Walls:       {telemetry['object_pct'] + telemetry['wall_pct']:5.1f}%", (20, 190), font, 0.41, (50, 50, 255), 1, cv2.LINE_AA)
        cv2.putText(output, f"Corridor Instances:    {len(corridor_info.get('corridor_detections', []))}", (20, 209), font, 0.41, (200, 200, 200), 1, cv2.LINE_AA)

    # 7. Directional Guidance Arrow on Lower Ground Canvas
    guidance = corridor_info.get("guidance", "STRAIGHT") if corridor_info else "STRAIGHT"
    cx = w // 2
    arrow_y = h - 45

    if guidance == "MOVE LEFT":
        cv2.arrowedLine(output, (cx + 60, arrow_y), (cx - 60, arrow_y), (0, 230, 255), 4, tipLength=0.35)
        (bw, bh), _ = cv2.getTextSize("<- STEER LEFT", cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        cv2.rectangle(output, (cx - 75, arrow_y - 30), (cx + 75, arrow_y - 8), (0, 0, 0), -1)
        cv2.putText(output, "<- STEER LEFT", (cx - bw // 2, arrow_y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 255), 2, cv2.LINE_AA)
    elif guidance == "MOVE RIGHT":
        cv2.arrowedLine(output, (cx - 60, arrow_y), (cx + 60, arrow_y), (0, 230, 255), 4, tipLength=0.35)
        (bw, bh), _ = cv2.getTextSize("STEER RIGHT ->", cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        cv2.rectangle(output, (cx - 75, arrow_y - 30), (cx + 75, arrow_y - 8), (0, 0, 0), -1)
        cv2.putText(output, "STEER RIGHT ->", (cx - bw // 2, arrow_y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 255), 2, cv2.LINE_AA)
    elif guidance == "STOP":
        (bw, bh), _ = cv2.getTextSize("STOP - BLOCKED", cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(output, (cx - bw // 2 - 12, arrow_y - 26), (cx + bw // 2 + 12, arrow_y + 8), (0, 0, 200), -1)
        cv2.rectangle(output, (cx - bw // 2 - 12, arrow_y - 26), (cx + bw // 2 + 12, arrow_y + 8), (255, 255, 255), 1)
        cv2.putText(output, "STOP - BLOCKED", (cx - bw // 2, arrow_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    return output


def draw_side_by_side_dashboard(
    image_bgr: np.ndarray,
    seg_map: np.ndarray,
    masks: Dict[str, np.ndarray],
    safe_walkable: np.ndarray,
    telemetry: Dict[str, float],
    corridor_info: Dict[str, any],
    corridor_analyzer: ForwardTrapezoidCorridor,
    depth_colormap: Optional[np.ndarray],
    fps: float = 0.0
) -> np.ndarray:
    """
    Create a 4-panel dashboard layout:
    [ Top-Left: Original Scene + Corridor ROI ]     [ Top-Right: Metric Depth Map (Inferno) ]
    [ Bottom-Left: Walls, Roads, Obstacle Masks ]   [ Bottom-Right: Safe Walkable Area + Corridor + YOLO HUD ]
    """
    h, w = image_bgr.shape[:2]

    # Panel 1: Original
    p1 = image_bgr.copy()
    cv2.putText(p1, "1. Input Video Stream", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    roi_bbox = corridor_info.get("roi_bbox")
    if roi_bbox is not None:
        rx1, ry1, rx2, ry2 = roi_bbox
        cv2.rectangle(p1, (rx1, ry1), (rx2, ry2), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p1, "YOLO Corridor ROI", (rx1 + 6, max(ry1 + 16, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)

    # Panel 2: Metric Depth Map
    if depth_colormap is not None:
        p2 = depth_colormap.copy()
        cv2.putText(p2, "2. Depth Anything V2 (Physical Distance)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    else:
        seg_rgb = colorize_seg_map(seg_map)
        p2 = cv2.cvtColor(seg_rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(p2, "2. SegFormer Semantic Map", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Panel 3: Semantic Hazard Masks
    p3 = np.zeros_like(image_bgr)
    p3[masks["wall"] > 0] = [255, 100, 0]      # Blue walls
    p3[masks["road"] > 0] = [15, 15, 140]      # Dark Red road
    p3[masks["object"] > 0] = [0, 0, 235]      # Bright Red objects
    cv2.putText(p3, "3. Semantic Hazard Masks (Walls/Roads/Objects)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    # Panel 4: HUD Overlay with Safe Walkable Area (Green) + Corridor + YOLO Detections + State Machine
    p4 = draw_hud_overlay(image_bgr, masks, safe_walkable, telemetry, corridor_info, corridor_analyzer, fps, draw_corridor=True)
    cv2.putText(p4, "4. Safe Path + Corridor YOLO + State Machine", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (50, 255, 50), 2)

    # Assemble 2x2 grid
    top_row = np.hstack([p1, p2])
    bottom_row = np.hstack([p3, p4])
    dashboard = np.vstack([top_row, bottom_row])

    # Resize dashboard to maintain manageable viewing resolution
    dh, dw = dashboard.shape[:2]
    max_dim = 1600
    if dw > max_dim:
        scale = max_dim / dw
        dashboard = cv2.resize(dashboard, (int(dw * scale), int(dh * scale)), interpolation=cv2.INTER_AREA)

    return dashboard
