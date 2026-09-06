#!/usr/bin/env python3
"""
Depth-Aware SegFormer Semantic Perception & Walkable Area Pipeline.
Corridor ROI Nano YOLO Instance Detection & Blocking Hazard Labeling.

Usage:
  # Run on video with overlay HUD:
  python main/segformer_walkable_area.py --source demo_videos/test_walk.mp4 --mode overlay

  # Run with 4-panel diagnostic dashboard:
  python main/segformer_walkable_area.py --source demo_videos/test_walk.mp4 --mode dashboard
"""

import argparse
import os
import sys
import time
from typing import Optional
import cv2

# Ensure project root is in sys.path for direct script execution
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from main.segformer_analyzer import SegFormerWalkableAnalyzer
from main.visualization import draw_hud_overlay, draw_side_by_side_dashboard

# Re-exports for backward compatibility
from main.state_machine import NavigationStateMachine
from main.temporal_smoother import TemporalSmoother
from main.corridor import ForwardTrapezoidCorridor
from main.depth_estimator import DepthEstimator
from main.object_detector import CorridorObjectDetector
from main.visualization import colorize_seg_map, ADE20K_COLOR_MAP


def process_video_or_image(
    source_path: str,
    analyzer: SegFormerWalkableAnalyzer,
    output_dir: str = "demo_videos/output",
    mode: str = "overlay",
    save_output: bool = True,
    show_window: bool = False,
    max_frames: Optional[int] = None,
    frame_interval: int = 2,
    draw_corridor: bool = True
):
    """Process an image or video file through the modular perception pipeline."""
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.basename(source_path)
    file_stem, ext = os.path.splitext(base_name)

    is_image = ext.lower() in [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif"]

    if is_image:
        print(f"\n[Processing Image] {source_path}...")
        frame = cv2.imread(source_path)
        if frame is None:
            raise FileNotFoundError(f"Could not load image: {source_path}")

        t0 = time.time()
        seg_map, masks, safe_walkable, telemetry, corridor_info, depth_vis = analyzer.process_frame_pipeline(frame)
        proc_time = time.time() - t0
        fps = 1.0 / proc_time if proc_time > 0 else 0.0

        if mode == "dashboard":
            output_vis = draw_side_by_side_dashboard(frame, seg_map, masks, safe_walkable, telemetry, corridor_info, analyzer.corridor, depth_vis, fps)
        else:
            output_vis = draw_hud_overlay(frame, masks, safe_walkable, telemetry, corridor_info, analyzer.corridor, fps, draw_corridor)

        print(f" -> Completed in {proc_time*1000:.1f} ms ({fps:.1f} FPS)")
        print(f" -> State Machine:        [{corridor_info['status']}] (Nearest Obstacle: {corridor_info['nearest_dist_m']:.1f}m)")
        print(f" -> Guidance Action:      {corridor_info['guidance']}")
        print(f" -> Bilateral Clearance:  L: {corridor_info['left_clearance_pct']:4.1f}% ({corridor_info['left_nearest_dist_m']:.1f}m) | R: {corridor_info['right_clearance_pct']:4.1f}% ({corridor_info['right_nearest_dist_m']:.1f}m)")
        print(f" -> Blocking Hazard:      {corridor_info['blocking_label']}")
        print(f" -> Forward Corridor:     {corridor_info['clearance_pct']:.1f}%")
        print(f" -> Safe Walkable (Path): {telemetry['walkable_pct']:.1f}%")
        print(f" -> Corridor Instances:   {len(corridor_info.get('corridor_detections', []))}")

        if save_output:
            out_path = os.path.join(output_dir, f"segformer_walkable_{file_stem}.jpg")
            cv2.imwrite(out_path, output_vis)
            print(f" -> Saved result: {out_path}")

        if show_window:
            cv2.imshow("SegFormer Walkable Perception", output_vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    else:
        yolo_str = f"Corridor YOLO ({analyzer.object_detector.model_name})" if analyzer.object_detector else "YOLO Disabled"
        print(f"\n[Processing Video Stream] {source_path}...")
        print(f" -> Perception Modules: SegFormer + Depth Anything V2 + {yolo_str} + State Machine ({analyzer.state_machine.STATE_CLEAR}/{analyzer.state_machine.STATE_CAUTION}/{analyzer.state_machine.STATE_STOP})")
        print(f" -> Model Inference Rate: Every {frame_interval} frame(s) (2x throughput optimization)")
        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video file: {source_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        if save_output:
            out_path = os.path.join(output_dir, f"segformer_walkable_{file_stem}.mp4")
            if mode == "dashboard":
                out_w = min(1600, width * 2)
                out_h = int((height * 2) * (out_w / (width * 2)))
            else:
                out_w, out_h = width, height

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, orig_fps, (out_w, out_h))

        frame_count = 0
        start_time = time.time()

        # Cache variables for frame skipping
        cached_seg_map = None
        cached_masks = None
        cached_safe_walkable = None
        cached_telemetry = None
        cached_corridor_info = None
        cached_depth_vis = None
        fps_curr = 0.0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                if max_frames and frame_count > max_frames:
                    print(f"Reached max frames limit ({max_frames}). Stopping.")
                    break

                # Run neural network inference every `frame_interval` frames
                if cached_seg_map is None or (frame_count - 1) % frame_interval == 0:
                    t_frame = time.time()
                    cached_seg_map, cached_masks, cached_safe_walkable, cached_telemetry, cached_corridor_info, cached_depth_vis = analyzer.process_frame_pipeline(frame)
                    infer_time = max(time.time() - t_frame, 1e-5)
                    fps_curr = 1.0 / infer_time

                if mode == "dashboard":
                    output_vis = draw_side_by_side_dashboard(frame, cached_seg_map, cached_masks, cached_safe_walkable, cached_telemetry, cached_corridor_info, analyzer.corridor, cached_depth_vis, fps_curr)
                else:
                    output_vis = draw_hud_overlay(frame, cached_masks, cached_safe_walkable, cached_telemetry, cached_corridor_info, analyzer.corridor, fps_curr, draw_corridor)

                if writer:
                    if (output_vis.shape[1], output_vis.shape[0]) != (out_w, out_h):
                        output_vis = cv2.resize(output_vis, (out_w, out_h))
                    writer.write(output_vis)

                if frame_count % 30 == 0 or frame_count == 1:
                    avg_fps = frame_count / (time.time() - start_time)
                    print(f" Frame [{frame_count:4d}/{total_frames}] | Stream FPS: {avg_fps:4.1f} | [{cached_corridor_info['status']}] Action: {cached_corridor_info['guidance']:<10} | L: {cached_corridor_info['left_clearance_pct']:4.1f}% R: {cached_corridor_info['right_clearance_pct']:4.1f}% | Hazard: {cached_corridor_info['blocking_label']}")

        finally:
            cap.release()
            if writer:
                writer.release()
                print(f" -> Output video saved to: {out_path}")

        print(f"Finished processing {frame_count} frames in {time.time() - start_time:.2f} seconds.")


def resolve_input_path(path: str) -> str:
    """Find file relative to CWD or across known project directories."""
    if os.path.exists(path):
        return os.path.abspath(path)
        
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))
    
    search_dirs = [
        project_root,
        os.path.join(project_root, "demo_videos"),
        os.path.join(project_root, "3d_voxels"),
        os.path.join(project_root, "media"),
    ]
    
    candidate = os.path.join(project_root, path)
    if os.path.exists(candidate):
        return candidate
        
    base_file = os.path.basename(path)
    for s_dir in search_dirs:
        candidate_file = os.path.join(s_dir, base_file)
        if os.path.exists(candidate_file):
            return candidate_file
        
    return path


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))
    
    candidate_walk6 = os.path.join(project_root, "3d_voxels", "walk_6.mp4")
    candidate_demo = os.path.join(project_root, "demo_videos", "test_walk.mp4")
    default_video = candidate_walk6 if os.path.exists(candidate_walk6) else candidate_demo
    default_out_dir = os.path.join(project_root, "demo_videos", "output")

    parser = argparse.ArgumentParser(description="Depth-Aware SegFormer Semantic Perception with Corridor Nano YOLO Hazard Detection & L/R Avoidance")
    parser.add_argument("--source", type=str, default=default_video, help="Path to input image or video file (e.g. walk_6.mp4)")
    parser.add_argument("--model-name", type=str, default="nvidia/segformer-b0-finetuned-ade-512-512", help="SegFormer Hugging Face model identifier")
    parser.add_argument("--mode", type=str, choices=["dashboard", "overlay"], default="overlay", help="Visualization mode (dashboard 4-panel vs overlay single-view)")
    parser.add_argument("--no-depth", action="store_true", help="Disable Depth Anything V2 physical depth estimation")
    parser.add_argument("--yolo-model", type=str, default="yolov10n.pt", help="Nano YOLO model weights ('yolov10n.pt' or 'yolov8n.pt') (default: yolov10n.pt)")
    parser.add_argument("--no-yolo", action="store_true", help="Disable Corridor ROI YOLO instance detection")
    parser.add_argument("--yolo-conf", type=float, default=0.25, help="YOLO confidence threshold (default: 0.25)")
    parser.add_argument("--roi-margin", type=float, default=0.15, help="Padding ratio for corridor ROI bounding box (default: 0.15)")
    parser.add_argument("--avoidance-margin", type=float, default=15.0, help="Clearance percentage margin to trigger Left/Right avoidance recommendation (default: 15.0)")
    parser.add_argument("--frame-interval", type=int, default=2, help="Run model inference every N frames (default: 2 for 2x speedup)")
    parser.add_argument("--corridor-bottom-w", type=float, default=0.46, help="Corridor bottom width ratio (default: 0.46)")
    parser.add_argument("--corridor-top-w", type=float, default=0.18, help="Corridor top horizon width ratio (default: 0.18)")
    parser.add_argument("--corridor-top-y", type=float, default=0.65, help="Corridor top horizon height ratio on ground (default: 0.65)")
    parser.add_argument("--no-corridor", action="store_true", help="Disable drawing forward corridor guide rails")
    parser.add_argument("--output-dir", type=str, default=default_out_dir, help="Directory to save output files")
    parser.add_argument("--save-output", action="store_true", default=True, help="Save processed results to output directory")
    parser.add_argument("--show", action="store_true", help="Display output window (OpenCV GUI)")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum video frames to process")
    parser.add_argument("--device", type=str, default=None, help="Device ('mps', 'cuda', 'cpu')")

    args = parser.parse_args()

    resolved_source = resolve_input_path(args.source)

    analyzer = SegFormerWalkableAnalyzer(
        model_name=args.model_name,
        device=args.device,
        use_depth=not args.no_depth,
        use_yolo=not args.no_yolo,
        yolo_model_name=args.yolo_model,
        yolo_conf=args.yolo_conf,
        roi_margin=args.roi_margin,
        avoidance_margin=args.avoidance_margin,
        corridor_bottom_w=args.corridor_bottom_w,
        corridor_top_w=args.corridor_top_w,
        corridor_top_y=args.corridor_top_y
    )

    process_video_or_image(
        source_path=resolved_source,
        analyzer=analyzer,
        output_dir=args.output_dir,
        mode=args.mode,
        save_output=args.save_output,
        show_window=args.show,
        max_frames=args.max_frames,
        frame_interval=args.frame_interval,
        draw_corridor=not args.no_corridor
    )


if __name__ == "__main__":
    main()
