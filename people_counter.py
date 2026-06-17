import argparse
import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
from collections import defaultdict
import os
import datetime
from tqdm import tqdm
import subprocess
import sys
import platform
import torch
import torchvision.models as models
import torch.nn as nn
from torchvision.models import ResNet18_Weights
from torchvision import transforms

class LineCounter:
    def __init__(self, start_point, end_point, counting_region=15):
        """
        Initialize a line counter for tracking objects crossing a line.
        
        Args:
            start_point: Starting point of the line (x1, y1)
            end_point: Ending point of the line (x2, y2)
            counting_region: Width of the region around the line to detect crossings
        """
        self.start_point = np.array(start_point)
        self.end_point = np.array(end_point)
        self.counting_region = counting_region
        
        # Calculate line properties
        self.line_vector = self.end_point - self.start_point
        self.line_length = np.linalg.norm(self.line_vector)
        self.unit_line_vector = self.line_vector / self.line_length
        self.normal_vector = np.array([-self.unit_line_vector[1], self.unit_line_vector[0]])
        
        # Determine if the line is more vertical or horizontal
        # Vertical-ish if dx < dy
        dx = abs(self.end_point[0] - self.start_point[0])
        dy = abs(self.end_point[1] - self.start_point[1])
        self.is_vertical = dx < dy
        
        # Tracking data
        self.object_tracks = defaultdict(list)
        self.armed_side = {}  # object_id -> 1 (left/top) or -1 (right/bottom) or None
        self.in_count = 0
        self.out_count = 0
        self.in_counts_by_class = defaultdict(int)
        self.out_counts_by_class = defaultdict(int)
        
    @property
    def up_count(self):
        return self.in_count
        
    @property
    def down_count(self):
        return self.out_count
    
    def get_distance_from_line(self, point):
        """Calculate the signed distance from a point to the line."""
        point = np.array(point)
        return np.dot(point - self.start_point, self.normal_vector)
    
    def is_point_in_counting_region(self, point):
        """Check if a point is within the counting region around the line."""
        # Project the point onto the line
        point = np.array(point)
        point_vector = point - self.start_point
        projection_length = np.dot(point_vector, self.unit_line_vector)
        
        # Check if projection is within line segment
        if projection_length < 0 or projection_length > self.line_length:
            return False
        
        # Check distance from line
        distance = abs(self.get_distance_from_line(point))
        return distance <= self.counting_region
    
    def is_projection_on_segment(self, point):
        """Check if the projection of a point onto the line falls within the segment."""
        point = np.array(point)
        point_vector = point - self.start_point
        projection_length = np.dot(point_vector, self.unit_line_vector)
        # Allow a small buffer (e.g. 50 pixels) on each side of the segment
        buffer = 50
        return -buffer <= projection_length <= self.line_length + buffer
    
    def update(self, object_id, center_point, class_name="person"):
        """
        Update tracking for an object and check if it crossed the line.
        
        Args:
            object_id: Unique identifier for the object
            center_point: Current center point of the object (x, y)
            class_name: Name of the class of the object (default: "person")
            
        Returns:
            "in" or "out" if the object crossed the line, False otherwise
        """
        # Add current position to track
        self.object_tracks[object_id].append(center_point)
        
        # Need at least 2 points to detect crossing
        if len(self.object_tracks[object_id]) < 2:
            return False
        
        # Get current and previous positions
        current_pos = np.array(self.object_tracks[object_id][-1])
        prev_pos = np.array(self.object_tracks[object_id][-2])
        
        # Calculate distances from line
        current_distance = self.get_distance_from_line(current_pos)
        
        # Determine current side
        current_side = 1 if current_distance >= 0 else -1
        
        # Initialize arming side if not present
        if object_id not in self.armed_side:
            if abs(current_distance) > self.counting_region:
                self.armed_side[object_id] = current_side
            else:
                self.armed_side[object_id] = None
                
        # If not armed, check if it has moved far enough on either side to arm
        if self.armed_side[object_id] is None:
            if abs(current_distance) > self.counting_region:
                self.armed_side[object_id] = current_side
            return False
            
        # If armed, check if it has crossed to the other side
        if current_side != self.armed_side[object_id]:
            # Remember previous side before disarming
            prev_side = self.armed_side[object_id]
            # Disarm until it moves outside the counting region on the new side
            self.armed_side[object_id] = None
            
            # Verify the crossing actually happened near the line segment
            if self.is_projection_on_segment(current_pos):
                # Determine direction of crossing based on line orientation
                if self.is_vertical:
                    # Vertical line: left-to-right (x increases) is IN, right-to-left is OUT
                    if prev_pos[0] <= current_pos[0]:
                        self.in_count += 1
                        self.in_counts_by_class[class_name] += 1
                        return "in"
                    else:
                        self.out_count += 1
                        self.out_counts_by_class[class_name] += 1
                        return "out"
                else:
                    # Horizontal line: top-to-bottom (y increases) is IN, bottom-to-top is OUT
                    if prev_pos[1] <= current_pos[1]:
                        self.in_count += 1
                        self.in_counts_by_class[class_name] += 1
                        return "in"
                    else:
                        self.out_count += 1
                        self.out_counts_by_class[class_name] += 1
                        return "out"
        
        return False

class ReIDManager:
    def __init__(self, similarity_threshold=0.82, max_stored_embeddings=10):
        self.similarity_threshold = similarity_threshold
        self.max_stored_embeddings = max_stored_embeddings
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        resnet = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        # Extract features before the final fully connected layer
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.feature_extractor.to(self.device)
        self.feature_extractor.eval()
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Maps ByteTrack tracker_id -> persistent reid_id
        self.track_id_to_reid_id = {}
        # Database of unique identities: reid_id -> list of (feature embedding, class_id) tuples
        self.reid_database = {}
        self.next_reid_id = 1
        
    @torch.no_grad()
    def get_embedding(self, crop):
        if crop is None or crop.size == 0:
            return None
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = self.transform(crop_rgb).unsqueeze(0).to(self.device)
        features = self.feature_extractor(tensor)
        features = features.squeeze().cpu().numpy()
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        return features
        
    def update_track(self, tracker_id, crop, class_id=0):
        # Extract embedding
        embedding = self.get_embedding(crop)
        if embedding is None:
            # Fallback if crop is empty/invalid
            if tracker_id not in self.track_id_to_reid_id:
                self.track_id_to_reid_id[tracker_id] = tracker_id
            return self.track_id_to_reid_id[tracker_id]
            
        # Case 1: Already mapped tracker_id
        if tracker_id in self.track_id_to_reid_id:
            reid_id = self.track_id_to_reid_id[tracker_id]
            self.reid_database[reid_id].append((embedding, class_id))
            if len(self.reid_database[reid_id]) > self.max_stored_embeddings:
                self.reid_database[reid_id].pop(0)
            return reid_id
            
        # Case 2: New tracker_id - check database of identities of the same class
        best_reid_id = None
        best_similarity = -1.0
        
        for reid_id, stored_items in self.reid_database.items():
            # Check embeddings only for the matching class
            class_embeddings = [emb for emb, c_id in stored_items if c_id == class_id]
            if not class_embeddings:
                continue
            similarities = [np.dot(embedding, db_emb) for db_emb in class_embeddings]
            max_sim = max(similarities) if similarities else -1.0
            if max_sim > best_similarity:
                best_similarity = max_sim
                best_reid_id = reid_id
                
        if best_similarity >= self.similarity_threshold:
            # Matched historic ID
            reid_id = best_reid_id
            self.track_id_to_reid_id[tracker_id] = reid_id
            self.reid_database[reid_id].append((embedding, class_id))
            if len(self.reid_database[reid_id]) > self.max_stored_embeddings:
                self.reid_database[reid_id].pop(0)
        else:
            # Create new identity
            reid_id = self.next_reid_id
            self.next_reid_id += 1
            self.track_id_to_reid_id[tracker_id] = reid_id
            self.reid_database[reid_id] = [(embedding, class_id)]
            
        return reid_id

def setup_local_ffmpeg():
    """
    Configure the environment to use local ffmpeg and ffprobe binaries.
    
    This function:
    1. Gets the absolute paths to the local ffmpeg and ffprobe binaries
    2. Sets environment variables to tell OpenCV and other libraries to use these binaries
    3. Verifies that the binaries are executable
    
    Returns:
        tuple: (ffmpeg_path, ffprobe_path) - Absolute paths to the binaries
    """
    # Get the absolute paths to the binaries
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ext = ".exe" if platform.system() == "Windows" else ""
    ffmpeg_path = os.path.join(script_dir, "bin", f"ffmpeg{ext}")
    ffprobe_path = os.path.join(script_dir, "bin", f"ffprobe{ext}")
    
    # Make sure the paths are absolute
    ffmpeg_path = os.path.abspath(ffmpeg_path)
    ffprobe_path = os.path.abspath(ffprobe_path)
    
    # Verify that the binaries exist
    if not os.path.isfile(ffmpeg_path):
        raise FileNotFoundError(f"ffmpeg binary not found at {ffmpeg_path}")
    if not os.path.isfile(ffprobe_path):
        raise FileNotFoundError(f"ffprobe binary not found at {ffprobe_path}")
    
    # Ensure the binaries are executable
    if not os.access(ffmpeg_path, os.X_OK):
        os.chmod(ffmpeg_path, 0o755)  # rwxr-xr-x
    if not os.access(ffprobe_path, os.X_OK):
        os.chmod(ffprobe_path, 0o755)  # rwxr-xr-x
    
    # Set environment variables for OpenCV and other libraries
    os.environ["OPENCV_FFMPEG_BINARY"] = ffmpeg_path
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;file,rtp,udp,tcp,https,tls"
    
    # Set environment variables for ultralytics/YOLO
    os.environ["FFMPEG_BINARY"] = ffmpeg_path
    os.environ["FFPROBE_BINARY"] = ffprobe_path
    
    print(f"Using local ffmpeg: {ffmpeg_path}")
    print(f"Using local ffprobe: {ffprobe_path}")
    
    return ffmpeg_path, ffprobe_path

def parse_arguments():
    parser = argparse.ArgumentParser(description="Count people crossing a line in a video using YOLO12")
    parser.add_argument("--video", type=str, required=True, help="Path to input video file")
    parser.add_argument("--model", type=str, default="models/yolo12n.pt", help="Path to YOLO model")
    parser.add_argument("--model-type", type=str, choices=["yolo12", "yolo26"], default="yolo12", 
                        help="Type of YOLO model to use (yolo12, yolo26)")
    parser.add_argument("--line-start", type=int, nargs=2, default=[0, 0], help="Starting point of counting line (x y)")
    parser.add_argument("--line-end", type=int, nargs=2, default=[0, 0], help="Ending point of counting line (x y)")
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

def draw_dashboard_hud(frame, unique_ids_by_class, in_counts, out_counts, active_count, scale=1.0):
    # Retrieve classes that have at least one detection or crossing
    classes_to_show = sorted(list(set(unique_ids_by_class.keys()) | set(in_counts.keys()) | set(out_counts.keys())))
    
    line_height = int(22 * scale)
    header_height = int(35 * scale)
    num_items = len(classes_to_show)
    
    hud_w = int(340 * scale)
    hud_h = header_height + (num_items if num_items > 0 else 1) * line_height + int(20 * scale)
    
    # Create overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (int(10 * scale), int(10 * scale)), (int(10 * scale) + hud_w, int(10 * scale) + hud_h), (20, 20, 20), -1)
    cv2.rectangle(overlay, (int(10 * scale), int(10 * scale)), (int(10 * scale) + hud_w, int(10 * scale) + hud_h), (100, 100, 100), max(1, int(1 * scale)))
    
    # Blend overlay
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    
    # Draw header
    cv2.putText(frame, "DETECTION & COUNTER HUD", (int(20 * scale), int(30 * scale)), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, (0, 255, 255), max(1, int(1 * scale)), cv2.LINE_AA)
    
    # Draw table headers
    cv2.putText(frame, "Class", (int(20 * scale), int(52 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale, (200, 200, 200), max(1, int(1 * scale)), cv2.LINE_AA)
    cv2.putText(frame, "Unique", (int(130 * scale), int(52 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale, (200, 200, 200), max(1, int(1 * scale)), cv2.LINE_AA)
    cv2.putText(frame, "In/Out/Inside", (int(210 * scale), int(52 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale, (200, 200, 200), max(1, int(1 * scale)), cv2.LINE_AA)
    
    # Draw divider line
    cv2.line(frame, (int(15 * scale), int(58 * scale)), (int(10 * scale) + hud_w - int(5 * scale), int(58 * scale)), (100, 100, 100), max(1, int(1 * scale)))
    
    y_offset = int(76 * scale)
    if not classes_to_show:
        cv2.putText(frame, "Waiting for detections...", (int(20 * scale), y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (150, 150, 150), max(1, int(1 * scale)), cv2.LINE_AA)
    else:
        for c_name in classes_to_show:
            u_cnt = len(unique_ids_by_class.get(c_name, []))
            in_cnt = in_counts.get(c_name, 0)
            out_cnt = out_counts.get(c_name, 0)
            inside = max(0, in_cnt - out_cnt)
            
            cv2.putText(frame, c_name[:12], (int(20 * scale), y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (255, 255, 255), max(1, int(1 * scale)), cv2.LINE_AA)
            cv2.putText(frame, str(u_cnt), (int(130 * scale), y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (0, 255, 0), max(1, int(1 * scale)), cv2.LINE_AA)
            io_text = f"{in_cnt}/{out_cnt}/{inside}"
            cv2.putText(frame, io_text, (int(210 * scale), y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (0, 180, 255), max(1, int(1 * scale)), cv2.LINE_AA)
            
            y_offset += line_height
    
    total_unique = sum(len(ids) for ids in unique_ids_by_class.values())
    cv2.putText(frame, f"Active: {active_count} | Total Unique: {total_unique}", (int(20 * scale), int(10 * scale) + hud_h - int(8 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale, (180, 180, 180), max(1, int(1 * scale)), cv2.LINE_AA)

def process_video(video_path, line_start, line_end, model_path, confidence=0.3, classes=None, 
                 output_path="object_counting_output.mp4", show=False, verbose=False, output_height=480,
                 use_reid=True, reid_threshold=0.82):
    """
    Process a video to count people/objects crossing a line with progress tracking and optional ReID.
    
    Args:
        video_path: Path to the input video
        line_start: Starting point of the counting line (x, y)
        line_end: Ending point of the counting line (x, y)
        model_path: Path to the YOLO model
        confidence: Detection confidence threshold
        classes: List of classes to detect (None or empty for all)
        output_path: Path to save the output video
        show: Whether to display the video while processing
        verbose: Whether to enable verbose output for the YOLO model
        output_height: Height of the output video in pixels (default: 480)
                       Width is calculated to maintain the original aspect ratio.
                       If set to 0, the original video resolution will be used.
        use_reid: Whether to use PyTorch ResNet18 ReID to remember person IDs
        reid_threshold: Similarity threshold for ReID matching
        
    Returns:
        tuple: (output_path, frame_count, in_count, out_count, unique_count)
    """
    # Check if video exists
    if not os.path.isfile(video_path):
        print(f"Error: Video file '{video_path}' not found")
        return None, 0, 0, 0, 0
    
    # Load the video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video '{video_path}'")
        return None, 0, 0, 0, 0
    
    # Get video properties
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Handle special cases for output_height
    if output_height < 0:
        print(f"Warning: Negative output height ({output_height}) is invalid. Using default (480).")
        output_height = 480
    
    # Handle case where output_height is 0 (use original resolution)
    if output_height == 0 or output_height == orig_height:
        output_height = orig_height
        output_width = orig_width
        scale_x = 1.0
        scale_y = 1.0
    else:
        # Calculate output dimensions while maintaining aspect ratio
        output_width = int(orig_width * (output_height / orig_height))
        
        # Calculate scale factors for coordinate conversion
        scale_x = output_width / orig_width
        scale_y = output_height / orig_height
    
    # Set default line if not provided
    if line_start == [0, 0] and line_end == [0, 0]:
        # Default to a horizontal line in the middle of the frame
        line_start = [0, orig_height // 2]
        line_end = [orig_width, orig_height // 2]
    
    # Initialize video writer with output dimensions
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_writer = cv2.VideoWriter(output_path, fourcc, fps, (output_width, output_height))
    
    # Print resolution information
    print(f"Input resolution: {orig_width}x{orig_height}")
    print(f"Output resolution: {output_width}x{output_height}")
    
    frame_count = 0
    
    # Use the LineCounter approach
    line_counter = LineCounter(line_start, line_end)
    
    # Initialize ReIDManager if enabled
    reid_manager = ReIDManager(similarity_threshold=reid_threshold) if use_reid else None
    
    # Track unique ReID IDs seen throughout the video (overall and per class)
    seen_reid_ids = set()
    unique_ids_by_class = defaultdict(set)
    
    # Initialize YOLO model
    print(f"model_path = {model_path}")
    model = YOLO(model_path, task='detect', verbose=verbose)
    
    # Initialize tracker
    tracker = sv.ByteTrack()
    
    # Get total frame count for progress bar
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Process the video with progress bar
    progress_bar = tqdm(total=total_frames, desc="Processing video", 
                        unit="frames", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")
    
    consecutive_errors = 0
    max_consecutive_errors = 10  # Maximum number of consecutive errors before giving up
    
    while cap.isOpened():
        try:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            progress_bar.update(1)
            consecutive_errors = 0  # Reset error counter on successful frame read
        
            # Run YOLO inference on the frame
            # Ensure confidence is a Python native float, not float32
            # YOLO expects classes to be a list of ints or None
            yolo_classes = classes if classes and len(classes) > 0 else None
            results = model(frame, conf=float(confidence), classes=yolo_classes, verbose=False)
            
            # Get detections
            detections = sv.Detections.from_ultralytics(results[0])
        
            # Update tracker
            detections = tracker.update_with_detections(detections)
            
            # Create a clean frame for display and drawing
            display_frame = frame.copy()
            
            # Process each detection and update tracking
            detection_info = []  # Store detection info for drawing later
            
            for i, (xyxy, _confidence, class_id, tracker_id) in enumerate(zip(
                detections.xyxy, detections.confidence, detections.class_id, detections.tracker_id
            )):
                if tracker_id is None:
                    continue
                
                # Crop bounding box
                x1, y1, x2, y2 = map(int, xyxy)
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)
                
                # Consolidate ID via ReID if enabled
                if reid_manager is not None:
                    crop = frame[y1:y2, x1:x2]
                    target_id = reid_manager.update_track(tracker_id, crop, class_id=int(class_id))
                else:
                    target_id = tracker_id
                
                class_name = model.names.get(int(class_id), f"class_{class_id}")
                
                # Record that this ID was seen
                seen_reid_ids.add(target_id)
                unique_ids_by_class[class_name].add(target_id)
                    
                # Calculate center point of the bounding box
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                
                # Update line counter
                crossing = line_counter.update(target_id, (center_x, center_y), class_name=class_name)
                
                # Determine color based on crossing status
                color = (0, 255, 0)  # Green for default
                if crossing == "in":
                    color = (0, 0, 255)  # Red for IN crossing
                elif crossing == "out":
                    color = (255, 0, 0)  # Blue for OUT crossing
                
                # Store detection info for drawing
                detection_info.append((xyxy, target_id, class_name, color))
            
            # Draw on display frame (original resolution)
            for xyxy, target_id, class_name, color in detection_info:
                x1, y1, x2, y2 = xyxy
                # Draw bounding box
                cv2.rectangle(display_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                # Draw label
                cv2.putText(display_frame, f"{class_name} #{target_id}", (int(x1), int(y1) - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw the counting line on display frame
            cv2.line(display_frame, tuple(line_start), tuple(line_end), (255, 0, 255), 2)
            
            # Draw counting region on display frame
            region_points = []
            for t in np.linspace(0, 1, 100):
                point = np.array(line_start) + t * (np.array(line_end) - np.array(line_start))
                region_points.append(point + line_counter.normal_vector * line_counter.counting_region)
            
            for t in np.linspace(1, 0, 100):
                point = np.array(line_start) + t * (np.array(line_end) - np.array(line_start))
                region_points.append(point - line_counter.normal_vector * line_counter.counting_region)
            
            region_points = np.array(region_points, dtype=np.int32)
            cv2.polylines(display_frame, [region_points], True, (255, 0, 255), 1)
            
            # Draw the HUD overlay on the display frame
            draw_dashboard_hud(
                display_frame, 
                unique_ids_by_class, 
                line_counter.in_counts_by_class, 
                line_counter.out_counts_by_class, 
                len(detections)
            )
            
            # Create output frame with appropriate resolution
            if output_height != orig_height:
                output_frame = cv2.resize(display_frame, (output_width, output_height))
            else:
                output_frame = display_frame.copy()
            
            # Display the frame (original size for display)
            if show:
                cv2.imshow('Object Counter', display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # Write the output frame to video
            output_writer.write(output_frame)
            
        except Exception as e:
            consecutive_errors += 1
            print(f"\nError processing frame: {e}")
            import traceback
            traceback.print_exc()
            
            # Skip to the next frame if there's an error
            # If we've had too many consecutive errors, break the loop
            if consecutive_errors >= max_consecutive_errors:
                print(f"Too many consecutive errors ({max_consecutive_errors}). Stopping processing.")
                break
            
            # Try to seek to the next frame
            current_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos + 1)
    
    # Close progress bar
    progress_bar.close()
    
    # Get counts
    in_count = line_counter.in_count
    out_count = line_counter.out_count
    unique_count = len(seen_reid_ids)
    
    # Release resources
    cap.release()
    output_writer.release()
    cv2.destroyAllWindows()
    
    # Print summary of processing
    print(f"\nVideo processing summary:")
    print(f"  Total frames processed: {frame_count}")
    print(f"  Total unique objects: {unique_count}")
    print(f"  Crossing count - In: {in_count}, Out: {out_count}")
    
    # Construct detailed stats report
    stats_lines = []
    stats_lines.append(f"Video processing summary:")
    stats_lines.append(f"  Total frames processed: {frame_count}")
    stats_lines.append(f"  Total unique objects: {unique_count}")
    stats_lines.append(f"  Total line crossings - In: {in_count}, Out: {out_count}")
    stats_lines.append("")
    stats_lines.append("DETAILED STATS BY CLASS:")
    stats_lines.append("--------------------------------------------------")
    
    all_classes = sorted(list(set(unique_ids_by_class.keys()) | set(line_counter.in_counts_by_class.keys()) | set(line_counter.out_counts_by_class.keys())))
    for c_name in all_classes:
        u_cnt = len(unique_ids_by_class.get(c_name, []))
        in_c = line_counter.in_counts_by_class.get(c_name, 0)
        out_c = line_counter.out_counts_by_class.get(c_name, 0)
        inside = max(0, in_c - out_c)
        stats_lines.append(f"Class: {c_name}")
        stats_lines.append(f"  Total Unique: {u_cnt}")
        stats_lines.append(f"  Line Crossings - In: {in_c}, Out: {out_c}, Currently Inside: {inside}")
        stats_lines.append("")
        
    stats_text = "\n".join(stats_lines)
    
    # Write to text file next to output video
    stats_path = os.path.splitext(output_path)[0] + ".txt"
    try:
        with open(stats_path, "w") as f:
            f.write(stats_text)
        print(f"Detailed statistics written to: {stats_path}")
    except Exception as e:
        print(f"Warning: Could not write statistics file to {stats_path}: {e}")
        
    if consecutive_errors > 0:
        print(f"  Warning: {consecutive_errors} errors encountered during processing.")
        print(f"  The video may be corrupted or have encoding issues.")
        print(f"  Results represent partial processing up to the point of failure.")
    
    # Return results
    return output_path, frame_count, in_count, out_count, unique_count

def main():
    # Set up local ffmpeg and ffprobe binaries
    try:
        ffmpeg_path, ffprobe_path = setup_local_ffmpeg()
        print("Successfully configured local ffmpeg and ffprobe binaries")
    except Exception as e:
        print(f"Warning: Failed to set up local ffmpeg/ffprobe: {e}")
        print("Falling back to system-installed ffmpeg/ffprobe if available")
    
    args = parse_arguments()
    
    # Generate output filename with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    original_filename = os.path.splitext(os.path.basename(args.video))[0]
    output_filename = f"{original_filename}_counting_{timestamp}.mp4"
    
    # Ensure output directory exists
    os.makedirs("output", exist_ok=True)
    
    # Set output path
    output_path_arg = args.output if args.output else os.path.join("output", output_filename)
    
    # Process the video
    output_path, frame_count, in_count, out_count, unique_count = process_video(
        video_path=args.video,
        line_start=args.line_start,
        line_end=args.line_end,
        model_path=args.model,
        confidence=args.confidence,
        classes=args.classes,
        output_path=output_path_arg,
        show=args.show,
        verbose=args.verbose,
        output_height=args.output_height,
        use_reid=not args.no_reid,
        reid_threshold=args.reid_threshold
    )
    
    # Print results
    if output_path:
        print(f"Processing complete. {frame_count} frames processed.")
        print(f"People count - In: {in_count}, Out: {out_count}, Inside: {max(0, in_count - out_count)}, Unique: {unique_count}")

if __name__ == "__main__":
    main()
