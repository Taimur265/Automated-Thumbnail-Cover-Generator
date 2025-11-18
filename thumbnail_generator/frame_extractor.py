"""
Video frame extraction module with intelligent highlight detection.
"""

import os
import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from pathlib import Path
from dataclasses import dataclass
from tqdm import tqdm


@dataclass
class FrameScore:
    """Score for a video frame."""
    frame_number: int
    timestamp: float
    sharpness: float
    brightness: float
    contrast: float
    motion_score: float
    face_count: int
    composite_score: float


class FrameExtractor:
    """
    Extract optimal frames from videos for thumbnail generation.

    Uses multiple metrics to identify the best frames:
    - Sharpness (Laplacian variance)
    - Brightness distribution
    - Contrast
    - Motion (scene changes)
    - Face presence
    """

    def __init__(self,
                 min_sharpness: float = 100.0,
                 target_brightness: float = 127.0,
                 min_contrast: float = 50.0):
        """
        Initialize frame extractor.

        Args:
            min_sharpness: Minimum acceptable sharpness score
            target_brightness: Target average brightness (0-255)
            min_contrast: Minimum contrast threshold
        """
        self.min_sharpness = min_sharpness
        self.target_brightness = target_brightness
        self.min_contrast = min_contrast

        # Load face cascade for basic face detection
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def extract_frames(self,
                       video_path: str,
                       num_frames: int = 10,
                       method: str = "smart") -> List[Tuple[np.ndarray, FrameScore]]:
        """
        Extract the best frames from a video.

        Args:
            video_path: Path to video file
            num_frames: Number of frames to extract
            method: Extraction method - 'smart', 'uniform', 'scene_change'

        Returns:
            List of (frame, score) tuples sorted by score
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if method == "uniform":
            frames = self._extract_uniform(cap, total_frames, fps, num_frames)
        elif method == "scene_change":
            frames = self._extract_scene_changes(cap, total_frames, fps, num_frames)
        else:  # smart
            frames = self._extract_smart(cap, total_frames, fps, num_frames)

        cap.release()
        return frames

    def _extract_smart(self,
                       cap: cv2.VideoCapture,
                       total_frames: int,
                       fps: float,
                       num_frames: int) -> List[Tuple[np.ndarray, FrameScore]]:
        """Smart extraction using composite scoring."""
        # Sample frames throughout the video
        sample_interval = max(1, total_frames // (num_frames * 10))
        scored_frames = []

        prev_frame = None

        for i in tqdm(range(0, total_frames, sample_interval), desc="Analyzing frames"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                continue

            score = self._score_frame(frame, i, fps, prev_frame)

            # Filter out very poor quality frames
            if score.sharpness >= self.min_sharpness * 0.5:
                scored_frames.append((frame.copy(), score))

            prev_frame = frame

        # Sort by composite score and return top frames
        scored_frames.sort(key=lambda x: x[1].composite_score, reverse=True)

        # Ensure temporal diversity - don't pick frames too close together
        selected = []
        min_frame_gap = total_frames // (num_frames * 2)

        for frame, score in scored_frames:
            if len(selected) >= num_frames:
                break

            # Check if this frame is far enough from already selected frames
            too_close = False
            for _, existing_score in selected:
                if abs(score.frame_number - existing_score.frame_number) < min_frame_gap:
                    too_close = True
                    break

            if not too_close:
                selected.append((frame, score))

        return selected

    def _extract_uniform(self,
                         cap: cv2.VideoCapture,
                         total_frames: int,
                         fps: float,
                         num_frames: int) -> List[Tuple[np.ndarray, FrameScore]]:
        """Extract frames at uniform intervals."""
        interval = total_frames // num_frames
        frames = []

        for i in range(num_frames):
            frame_num = i * interval
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if ret:
                score = self._score_frame(frame, frame_num, fps)
                frames.append((frame, score))

        return frames

    def _extract_scene_changes(self,
                               cap: cv2.VideoCapture,
                               total_frames: int,
                               fps: float,
                               num_frames: int) -> List[Tuple[np.ndarray, FrameScore]]:
        """Extract frames at scene changes."""
        scene_changes = self._detect_scene_changes(cap, total_frames)

        # Sample from scene changes
        if len(scene_changes) > num_frames:
            indices = np.linspace(0, len(scene_changes) - 1, num_frames, dtype=int)
            scene_changes = [scene_changes[i] for i in indices]

        frames = []
        for frame_num in scene_changes:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if ret:
                score = self._score_frame(frame, frame_num, fps)
                frames.append((frame, score))

        return frames

    def _detect_scene_changes(self,
                              cap: cv2.VideoCapture,
                              total_frames: int,
                              threshold: float = 30.0) -> List[int]:
        """Detect scene changes in video."""
        scene_changes = [0]  # Always include first frame
        prev_hist = None

        sample_interval = max(1, total_frames // 500)  # Sample ~500 frames

        for i in range(0, total_frames, sample_interval):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                continue

            # Calculate histogram
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()

            if prev_hist is not None:
                # Compare histograms
                diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CHISQR)
                if diff > threshold:
                    scene_changes.append(i)

            prev_hist = hist

        return scene_changes

    def _score_frame(self,
                     frame: np.ndarray,
                     frame_number: int,
                     fps: float,
                     prev_frame: Optional[np.ndarray] = None) -> FrameScore:
        """Calculate quality score for a frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Sharpness using Laplacian variance
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        sharpness = laplacian.var()

        # Brightness
        brightness = np.mean(gray)

        # Contrast (standard deviation)
        contrast = np.std(gray)

        # Motion score (difference from previous frame)
        motion_score = 0.0
        if prev_frame is not None:
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(gray, prev_gray)
            motion_score = np.mean(diff)

        # Face detection
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        face_count = len(faces)

        # Calculate composite score
        composite_score = self._calculate_composite_score(
            sharpness, brightness, contrast, motion_score, face_count
        )

        return FrameScore(
            frame_number=frame_number,
            timestamp=frame_number / fps if fps > 0 else 0,
            sharpness=sharpness,
            brightness=brightness,
            contrast=contrast,
            motion_score=motion_score,
            face_count=face_count,
            composite_score=composite_score
        )

    def _calculate_composite_score(self,
                                   sharpness: float,
                                   brightness: float,
                                   contrast: float,
                                   motion_score: float,
                                   face_count: int) -> float:
        """Calculate weighted composite score."""
        # Normalize scores
        sharpness_norm = min(sharpness / 500.0, 1.0)

        # Brightness score (prefer middle range)
        brightness_diff = abs(brightness - self.target_brightness)
        brightness_norm = 1.0 - (brightness_diff / 127.0)

        contrast_norm = min(contrast / 100.0, 1.0)

        # Some motion is good (action), but not too much (blur)
        motion_norm = min(motion_score / 30.0, 1.0) if motion_score < 50 else 0.5

        # Face bonus
        face_bonus = min(face_count * 0.2, 0.4)

        # Weighted combination
        score = (
            sharpness_norm * 0.35 +
            brightness_norm * 0.20 +
            contrast_norm * 0.20 +
            motion_norm * 0.10 +
            face_bonus * 0.15
        )

        return score

    def extract_at_timestamps(self,
                              video_path: str,
                              timestamps: List[float]) -> List[Tuple[np.ndarray, FrameScore]]:
        """
        Extract frames at specific timestamps.

        Args:
            video_path: Path to video file
            timestamps: List of timestamps in seconds

        Returns:
            List of (frame, score) tuples
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = []

        for ts in timestamps:
            frame_num = int(ts * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if ret:
                score = self._score_frame(frame, frame_num, fps)
                frames.append((frame, score))

        cap.release()
        return frames

    def save_frames(self,
                    frames: List[Tuple[np.ndarray, FrameScore]],
                    output_dir: str,
                    prefix: str = "frame") -> List[str]:
        """
        Save extracted frames to disk.

        Args:
            frames: List of (frame, score) tuples
            output_dir: Directory to save frames
            prefix: Filename prefix

        Returns:
            List of saved file paths
        """
        os.makedirs(output_dir, exist_ok=True)
        saved_paths = []

        for i, (frame, score) in enumerate(frames):
            filename = f"{prefix}_{i:03d}_t{score.timestamp:.1f}s_s{score.composite_score:.2f}.png"
            path = os.path.join(output_dir, filename)
            cv2.imwrite(path, frame)
            saved_paths.append(path)

        return saved_paths

    def get_video_info(self, video_path: str) -> Dict:
        """Get video metadata."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        info = {
            "path": video_path,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "duration": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS),
            "codec": int(cap.get(cv2.CAP_PROP_FOURCC))
        }

        cap.release()
        return info
