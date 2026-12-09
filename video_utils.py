import os
import shutil
import cv2
from pathlib import Path
import math
import concurrent.futures
import subprocess
# pyrefly: ignore [missing-import]
from tinytag import TinyTag


def extract_metadata(file_path):
    """
    Extracts metadata from a video file using optimized OpenCV methods.
    Returns a dictionary with filename, duration, dimension, size, and ratio.
    """
    if not os.path.exists(file_path):
        return None

    file_name = os.path.basename(file_path)
    file_size_bytes = os.path.getsize(file_path)
    file_size_mb = file_size_bytes / (1024 * 1024)
    size_str = f"{file_size_mb:.1f} MB"
    
    try:
        # Optimized metadata extraction
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            return {
                "File name": file_name,
                "Duration": "Unknown",
                "Dimension": "Unknown",
                "Size": size_str,
                "Ratio": "Unknown",
                "FPS": "Unknown",
                "_raw": {"duration": 0, "width": 0, "height": 0, "size_mb": file_size_mb, "extension": os.path.splitext(file_name)[1].lower(), "fps": 0}
            }

        # Get metadata without decoding frames
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        duration_sec = frame_count / fps if fps > 0 else 0
        duration_str = f"{int(duration_sec)} sec"
        dimension_str = f"{width} x {height}"

        # Calculate aspect ratio
        ratio_str = "Unknown"
        if width > 0 and height > 0:
            # Use math.gcd instead of custom implementation
            divisor = math.gcd(width, height)
            ratio_val = width / height
            
            # Common ratios with tolerance
            common_ratios = {
                (16/9): "16 : 9",
                (9/16): "9 : 16",
                (3/4): "3 : 4",
                (4/3): "4 : 3"
            }
            
            for ratio, label in common_ratios.items():
                if abs(ratio_val - ratio) < 0.1:
                    ratio_str = label
                    break
            else:
                ratio_str = f"{width // divisor} : {height // divisor}"

        return {
            "File name": file_name,
            "Duration": duration_str,
            "Dimension": dimension_str,
            "Size": size_str,
            "Ratio": ratio_str,
            "FPS": f"{fps:.2f} fps" if fps > 0 else "Unknown",
            "_raw": {
                "duration": int(duration_sec),
                "width": width,
                "height": height,
                "size_mb": file_size_mb,
                "extension": os.path.splitext(file_name)[1].lower(),
                "fps": fps
            }
        }
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


def batch_extract_metadata(file_paths, max_workers=16):
    """
    Extract metadata from multiple files in parallel using ThreadPoolExecutor
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(extract_metadata, fp): fp for fp in file_paths}
        results = []
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
                if result:
                    results.append(result)
            except Exception as e:
                print(f"Error processing {futures[future]}: {e}")
        return results


def has_audio_track(file_path):
    """Detects if a video file contains an audio track with actual sound using moviepy."""
    # Default to False - no audio
    has_audio = False
    
    try:
        # Import moviepy here to avoid issues if not installed
        from moviepy.editor import VideoFileClip
        
        # Load video clip
        clip = VideoFileClip(file_path)
        
        # Check if audio exists and has duration
        if clip.audio is not None and clip.audio.duration is not None and clip.audio.duration > 0:
            # Optional: Check if audio is not silent by sampling a frame
            # For simplicity, we'll consider any audio track with duration > 0 as having audio
            # More sophisticated silence detection could be added here if needed
            has_audio = True
        
        # Close the clip to free resources
        clip.close()
        
    except Exception as e:
        # If anything goes wrong, default to False to avoid false positives
        has_audio = False
        print(f"Error checking audio for {file_path}: {e}")
    
    return has_audio


def infer_video_type(raw_meta):
    """
    Infers video type based on raw metadata.
    
    Guidelines:
    - Catalog: 960x1280, 3:4, MP4, 10-45 sec
    - List view: 960x1280, 3:4, MP4, ≤9 sec, no audio
    - Brand video: 1920x1080 or 1280x720, 16:9, MP4, 25-120 sec
    """
    w, h, d = raw_meta['width'], raw_meta['height'], raw_meta['duration']
    if w == 960 and h == 1280:
        if d <= 9:
            return "List view"
        elif 10 <= d <= 45:
            return "Catalog"
        else:
            return "Unknown (960x1280)"
    elif (w == 1920 and h == 1080) or (w == 1280 and h == 720):
        if 25 <= d <= 120:
            return "Brand video"
        else:
            return "Unknown (16:9)"
    return "Unknown"


def evaluate_qc(raw_meta, inferred_type, file_path=None):
    """
    Evaluates video against Myntra QC rules.
    Returns (status, list_of_reasons).
    
    Updated Guidelines:
    - Catalog: 960x1280, 3:4, MP4, 10-45 sec
    - List view: 960x1280, 3:4, MP4, 9 sec, no audio/music/songs
    - Brand video: 1920x1080 or 1280x720, 16:9, MP4, 25-120 sec
    """
    reasons = []
    w, h, d, ext = raw_meta['width'], raw_meta['height'], raw_meta['duration'], raw_meta['extension']
    
    if ext != '.mp4':
        reasons.append(f"Wrong file format: {ext} (Must be .mp4)")
    
    if inferred_type == "Catalog":
        if w != 960 or h != 1280:
            reasons.append(f"Dimension mismatch: {w}x{h} (Expected 960x1280)")
        if not (10 <= d <= 45):
            reasons.append(f"Duration out of bounds: {d:.1f}s (Expected 10-45s)")
    elif inferred_type == "List view":
        if w != 960 or h != 1280:
            reasons.append(f"Dimension mismatch: {w}x{h} (Expected 960x1280)")
        if d > 9:
            reasons.append(f"Duration out of bounds: {d:.1f}s (Expected ≤9s)")
        # Audio/music is NOT allowed for List view videos
        if file_path and has_audio_track(file_path):
            reasons.append("🔊 Audio/Music detected! List view videos must NOT contain any audio or background music.")
    elif inferred_type == "Brand video":
        if not ((w == 1920 and h == 1080) or (w == 1280 and h == 720)):
            reasons.append(f"Dimension mismatch: {w}x{h} (Expected 1920x1080 or 1280x720)")
        if not (25 <= d <= 120):
            reasons.append(f"Duration out of bounds: {d:.1f}s (Expected 25-120s)")
    else:
        reasons.append("Could not confidently infer video type; manual check required.")
    
    status = "PASS" if not reasons else "FAIL"
    return status, reasons


def flatten_directory(root_dir):
    """
    Copies all video files from subdirectories to a dedicated 'Separated_Videos' directory.
    Handles duplicate filenames by appending a suffix.
    Does not delete the original folders or files.
    """
    video_extensions = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
    copied_count = 0
    root_path = Path(root_dir)
    
    if not root_path.exists():
        return 0
    
    dest_folder_name = "Separated_Videos"
    dest_path = root_path / dest_folder_name
    dest_path.mkdir(exist_ok=True)
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Skip the destination directory itself to avoid recursive moving
        if dest_folder_name in dirnames:
            dirnames.remove(dest_folder_name)
            
        current_dir = Path(dirpath)
        
        for filename in filenames:
            ext = os.path.splitext(filename)[1].lower()
            if ext in video_extensions:
                src_file = current_dir / filename
                dest_file = dest_path / filename
                
                # If the file is already in the destination folder, skip it
                if src_file == dest_file:
                    continue
                    
                # Handle duplicates
                counter = 1
                while dest_file.exists():
                    name, e = os.path.splitext(filename)
                    dest_file = dest_path / f"{name}_{counter}{e}"
                    counter += 1
                
                try:
                    shutil.copy2(str(src_file), str(dest_file))
                    copied_count += 1
                except Exception as e:
                    print(f"Failed to copy {src_file}: {e}")
                    
    return copied_count


def sort_into_category_folders(video_data_list, root_dir):
    """
    Sorts videos into 3 category folders based on their detected type:
    - Catalog/ 
    - List_View/
    - Brand_Video/
    
    Copies matching videos into the appropriate subfolder inside root_dir.
    Returns a dict with counts per category.
    """
    category_map = {
        "Catalog": "Catalog",
        "List view": "List_View",
        "Brand video": "Brand_Video",
    }
    
    counts = {"Catalog": 0, "List_View": 0, "Brand_Video": 0, "Uncategorized": 0}
    root_path = Path(root_dir)
    
    # Create category folders
    for folder_name in category_map.values():
        (root_path / folder_name).mkdir(exist_ok=True)
    
    for video in video_data_list:
        video_type = video.get("Type of video", "Unknown")
        file_path = video.get("File path", "")
        filename = os.path.basename(file_path)
        
        if video_type in category_map:
            dest_folder = category_map[video_type]
            dest_path = root_path / dest_folder / filename
            
            # Handle duplicates
            counter = 1
            while dest_path.exists():
                name, ext = os.path.splitext(filename)
                dest_path = root_path / dest_folder / f"{name}_{counter}{ext}"
                counter += 1
            
            try:
                shutil.copy2(file_path, str(dest_path))
                counts[dest_folder] += 1
            except Exception as e:
                print(f"Failed to copy {file_path} to {dest_folder}: {e}")
        else:
            counts["Uncategorized"] += 1
    
    return counts
