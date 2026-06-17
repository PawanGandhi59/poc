import argparse
import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
import os
import datetime
from tqdm import tqdm
from collections import defaultdict
from people_counter import setup_local_ffmpeg, ReIDManager

def parse_arguments():
    parser = argparse.ArgumentParser(description="Count total unique objects in a video using YOLO and ByteTrack")
    parser.add_argument("--video", type=str, required=True, help="Path to input video file")
    parser.add_argument("--model", type=str, default="models/yolo12n.pt", help="Path to YOLO model")
    parser.add_argument("--confidence", type=float, default=0.3, help="Detection confidence threshold")
    parser.add_argument("--output", type=str, default="", help="Path to output video file")
    parser.add_argument("--output-height", type=int, default=480, 
                        help="Output video height in pixels (default: 480, 0 for original resolution)")
    parser.add_argument("--show", action="store_true", help="Display the video while processing")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument("--classes", type=int, nargs="+", default=None, help="Classes to detect (default: None for all classes)")
    parser.add_argument("--no-reid", action="store_true", help="Disable ReID tracking")
    parser.add_argument("--reid-threshold", type=float, default=0.82, help="Similarity threshold for ReID matching")
    return parser.parse_args()

def process_video(video_path, model_path, confidence=0.3, classes=None, output_path="unique_objects_output.mp4", 
                  show=False, verbose=False, output_height=480, use_reid=True, reid_threshold=0.82):
    """
    Process a video to track and count all unique people.
    
    Args:
        video_path: Path to the input video
        model_path: Path to the YOLO model
        confidence: Detection confidence threshold
        output_path: Path to save the output video
        show: Whether to display the video while processing
        verbose: Whether to enable verbose output for YOLO
        output_height: Height of the output video in pixels (default: 480)
        use_reid: Whether to use PyTorch ResNet18 ReID to remember person IDs
        reid_threshold: Similarity threshold for ReID matching
        
    Returns:
        tuple: (output_path, frame_count, unique_people_count)
    """
    if not os.path.isfile(video_path):
        print(f"Error: Video file '{video_path}' not found")
        return None, 0, 0
    
    # Load video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video '{video_path}'")
        return None, 0, 0
    
    # Get video properties
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate output dimensions while maintaining aspect ratio
    if output_height <= 0 or output_height == orig_height:
        output_height = orig_height
        output_width = orig_width
        scale_x = 1.0
        scale_y = 1.0
    else:
        output_width = int(orig_width * (output_height / orig_height))
        scale_x = output_width / orig_width
        scale_y = output_height / orig_height
        
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_writer = cv2.VideoWriter(output_path, fourcc, fps, (output_width, output_height))
    
    print(f"Processing Video: {video_path}")
    print(f"Resolution: {orig_width}x{orig_height} -> {output_width}x{output_height}")
    
    # Initialize YOLO model
    model = YOLO(model_path, task='detect', verbose=verbose)
    
    # Initialize tracker (ByteTrack)
    tracker = sv.ByteTrack()
    
    # Initialize ReIDManager
    reid_manager = ReIDManager(similarity_threshold=reid_threshold) if use_reid else None
    
    # Track unique ReID IDs seen throughout the video (overall and per class)
    seen_reid_ids = set()
    unique_ids_by_class = defaultdict(set)
    frame_count = 0
    
    progress_bar = tqdm(total=total_frames, desc="Tracking objects", 
                        unit="frames", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")
    
    def draw_detector_hud(frame, unique_ids_by_class, active_count, scale=1.0):
        classes_to_show = sorted(list(unique_ids_by_class.keys()))
        
        line_height = int(22 * scale)
        header_height = int(35 * scale)
        num_items = len(classes_to_show)
        
        hud_w = int(240 * scale)
        hud_h = header_height + (num_items if num_items > 0 else 1) * line_height + int(20 * scale)
        
        # Create overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (int(10 * scale), int(10 * scale)), (int(10 * scale) + hud_w, int(10 * scale) + hud_h), (20, 20, 20), -1)
        cv2.rectangle(overlay, (int(10 * scale), int(10 * scale)), (int(10 * scale) + hud_w, int(10 * scale) + hud_h), (100, 100, 100), max(1, int(1 * scale)))
        
        # Blend overlay
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        
        # Draw header
        cv2.putText(frame, "DETECTION HUD", (int(20 * scale), int(30 * scale)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, (0, 255, 255), max(1, int(1 * scale)), cv2.LINE_AA)
        
        # Draw table headers
        cv2.putText(frame, "Class", (int(20 * scale), int(52 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale, (200, 200, 200), max(1, int(1 * scale)), cv2.LINE_AA)
        cv2.putText(frame, "Unique Count", (int(130 * scale), int(52 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale, (200, 200, 200), max(1, int(1 * scale)), cv2.LINE_AA)
        
        # Draw divider line
        cv2.line(frame, (int(15 * scale), int(58 * scale)), (int(10 * scale) + hud_w - int(5 * scale), int(58 * scale)), (100, 100, 100), max(1, int(1 * scale)))
        
        y_offset = int(76 * scale)
        if not classes_to_show:
            cv2.putText(frame, "Waiting for detections...", (int(20 * scale), y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (150, 150, 150), max(1, int(1 * scale)), cv2.LINE_AA)
        else:
            for c_name in classes_to_show:
                u_cnt = len(unique_ids_by_class.get(c_name, []))
                cv2.putText(frame, c_name[:12], (int(20 * scale), y_offset), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (255, 255, 255), max(1, int(1 * scale)), cv2.LINE_AA)
                cv2.putText(frame, str(u_cnt), (int(130 * scale), y_offset), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (0, 255, 0), max(1, int(1 * scale)), cv2.LINE_AA)
                y_offset += line_height
                
        total_unique = sum(len(ids) for ids in unique_ids_by_class.values())
        cv2.putText(frame, f"Active: {active_count} | Total Unique: {total_unique}", (int(20 * scale), int(10 * scale) + hud_h - int(8 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale, (180, 180, 180), max(1, int(1 * scale)), cv2.LINE_AA)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        progress_bar.update(1)
        
        # Detect objects
        yolo_classes = classes if classes and len(classes) > 0 else None
        results = model(frame, conf=float(confidence), classes=yolo_classes, verbose=False)
        detections = sv.Detections.from_ultralytics(results[0])
        
        # Update tracker with current detections
        detections = tracker.update_with_detections(detections)
        
        # Copy frame for drawing
        display_frame = frame.copy()
        
        # Process each tracked detection
        if detections.tracker_id is not None:
            for xyxy, class_id, tracker_id in zip(detections.xyxy, detections.class_id, detections.tracker_id):
                if tracker_id is None:
                    continue
                
                # Crop bounding box
                x1, y1, x2, y2 = map(int, xyxy)
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)
                
                # Consolidate target ID via ReID
                if reid_manager is not None:
                    crop = frame[y1:y2, x1:x2]
                    target_id = reid_manager.update_track(tracker_id, crop, class_id=int(class_id))
                else:
                    target_id = tracker_id
                    
                class_name = model.names.get(int(class_id), f"class_{class_id}")
                
                # Add to unique sets
                seen_reid_ids.add(target_id)
                unique_ids_by_class[class_name].add(target_id)
                
                # Draw bounding box and label on display frame
                cv2.rectangle(display_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(display_frame, f"{class_name} #{target_id}", (int(x1), int(y1) - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw HUD overlay
        draw_detector_hud(display_frame, unique_ids_by_class, len(detections))
        
        # Resize output frame if target resolution is different
        if output_height != orig_height:
            output_frame = cv2.resize(display_frame, (output_width, output_height))
        else:
            output_frame = display_frame.copy()
            
        # Save output frame
        output_writer.write(output_frame)
        
        # Show window if requested
        if show:
            cv2.imshow('Unique Objects Counter', display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    progress_bar.close()
    cap.release()
    output_writer.release()
    cv2.destroyAllWindows()
    
    unique_count = len(seen_reid_ids)
    
    # Construct detailed stats report
    stats_lines = []
    stats_lines.append(f"Unique Tracking complete. {frame_count} frames processed.")
    stats_lines.append(f"Total Unique Objects: {unique_count}")
    stats_lines.append("")
    stats_lines.append("DETAILED STATS BY CLASS:")
    stats_lines.append("--------------------------------------------------")
    for c_name, ids in sorted(unique_ids_by_class.items()):
        stats_lines.append(f"Class: {c_name} | Unique Count: {len(ids)}")
        
    stats_text = "\n".join(stats_lines)
    
    # Write to text file next to output video
    stats_path = os.path.splitext(output_path)[0] + ".txt"
    try:
        with open(stats_path, "w") as f:
            f.write(stats_text)
        print(f"Detailed statistics written to: {stats_path}")
    except Exception as e:
        print(f"Warning: Could not write statistics file to {stats_path}: {e}")
        
    return output_path, frame_count, unique_count

def main():
    # Set up local ffmpeg and ffprobe binaries if available
    try:
        setup_local_ffmpeg()
    except Exception as e:
        print(f"Warning: Failed to set up local ffmpeg/ffprobe: {e}")
        print("Falling back to system-installed versions.")
        
    args = parse_arguments()
    
    # Make sure output directory exists
    os.makedirs("output", exist_ok=True)
    
    # Set output file path
    if not args.output:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        original_filename = os.path.splitext(os.path.basename(args.video))[0]
        args.output = os.path.join("output", f"{original_filename}_unique_people_{timestamp}.mp4")
        
    # Process
    output_path, frame_count, unique_count = process_video(
        video_path=args.video,
        model_path=args.model,
        confidence=args.confidence,
        classes=args.classes,
        output_path=args.output,
        show=args.show,
        verbose=args.verbose,
        output_height=args.output_height,
        use_reid=not args.no_reid,
        reid_threshold=args.reid_threshold
    )
    
    if output_path:
        print("\nProcessing complete:")
        print(f"  Frames processed: {frame_count}")
        print(f"  Total unique people detected: {unique_count}")
        print(f"  Result video saved to: {output_path}")

if __name__ == "__main__":
    main()
