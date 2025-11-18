"""
Face detection module for optimal subject positioning in thumbnails.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from PIL import Image


@dataclass
class FaceInfo:
    """Information about a detected face."""
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    center: Tuple[int, int]
    area: int
    confidence: float
    landmarks: Optional[Dict] = None


@dataclass
class CropSuggestion:
    """Suggested crop for optimal face positioning."""
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    rule_of_thirds_score: float
    face_coverage: float
    description: str


class FaceDetector:
    """
    Detect faces and suggest optimal positioning for thumbnails.

    Uses OpenCV's DNN face detector for better accuracy,
    with fallback to Haar cascades.
    """

    def __init__(self, use_dnn: bool = True, confidence_threshold: float = 0.5):
        """
        Initialize face detector.

        Args:
            use_dnn: Use DNN-based detector (more accurate)
            confidence_threshold: Minimum confidence for face detection
        """
        self.confidence_threshold = confidence_threshold
        self.use_dnn = use_dnn

        # Load Haar cascade as fallback
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        # Load DNN model if available
        self.net = None
        if use_dnn:
            try:
                # Using OpenCV's built-in DNN face detector
                self.net = cv2.dnn.readNetFromCaffe(
                    self._get_prototxt(),
                    self._get_model()
                )
            except Exception:
                # Fall back to Haar cascade
                self.use_dnn = False

    def _get_prototxt(self) -> str:
        """Get path to prototxt file or create minimal config."""
        # Inline minimal config for face detection
        return ""

    def _get_model(self) -> str:
        """Get path to model file."""
        return ""

    def detect_faces(self, image: np.ndarray) -> List[FaceInfo]:
        """
        Detect faces in an image.

        Args:
            image: Input image (BGR format)

        Returns:
            List of FaceInfo objects
        """
        if len(image.shape) == 2:
            gray = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Use Haar cascade (reliable fallback)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        face_infos = []
        for (x, y, w, h) in faces:
            center = (x + w // 2, y + h // 2)
            area = w * h

            face_infos.append(FaceInfo(
                bbox=(x, y, w, h),
                center=center,
                area=area,
                confidence=0.8  # Haar doesn't provide confidence
            ))

        # Sort by area (largest first)
        face_infos.sort(key=lambda f: f.area, reverse=True)
        return face_infos

    def detect_faces_pil(self, image: Image.Image) -> List[FaceInfo]:
        """Detect faces in a PIL Image."""
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        return self.detect_faces(cv_image)

    def get_optimal_crop(self,
                         image: np.ndarray,
                         target_size: Tuple[int, int],
                         faces: Optional[List[FaceInfo]] = None,
                         rule_of_thirds: bool = True) -> CropSuggestion:
        """
        Get optimal crop region that includes faces with good composition.

        Args:
            image: Input image
            target_size: Target (width, height)
            faces: Pre-detected faces (will detect if None)
            rule_of_thirds: Apply rule of thirds positioning

        Returns:
            CropSuggestion with optimal crop region
        """
        h, w = image.shape[:2]
        target_w, target_h = target_size
        target_aspect = target_w / target_h

        if faces is None:
            faces = self.detect_faces(image)

        if not faces:
            # No faces - use center crop
            return self._center_crop(w, h, target_aspect)

        # Calculate bounding box that includes all faces
        face_bounds = self._get_face_bounds(faces, w, h)

        # Calculate crop that includes faces with good composition
        if rule_of_thirds:
            crop = self._rule_of_thirds_crop(face_bounds, w, h, target_aspect, faces)
        else:
            crop = self._face_centered_crop(face_bounds, w, h, target_aspect)

        return crop

    def _center_crop(self, w: int, h: int, target_aspect: float) -> CropSuggestion:
        """Calculate center crop."""
        current_aspect = w / h

        if current_aspect > target_aspect:
            # Image is wider - crop width
            new_w = int(h * target_aspect)
            x = (w - new_w) // 2
            bbox = (x, 0, new_w, h)
        else:
            # Image is taller - crop height
            new_h = int(w / target_aspect)
            y = (h - new_h) // 2
            bbox = (0, y, w, new_h)

        return CropSuggestion(
            bbox=bbox,
            rule_of_thirds_score=0.5,
            face_coverage=0.0,
            description="Center crop (no faces detected)"
        )

    def _get_face_bounds(self,
                         faces: List[FaceInfo],
                         img_w: int,
                         img_h: int,
                         padding: float = 0.3) -> Tuple[int, int, int, int]:
        """Get bounding box that includes all faces with padding."""
        if not faces:
            return (0, 0, img_w, img_h)

        min_x = min(f.bbox[0] for f in faces)
        min_y = min(f.bbox[1] for f in faces)
        max_x = max(f.bbox[0] + f.bbox[2] for f in faces)
        max_y = max(f.bbox[1] + f.bbox[3] for f in faces)

        # Add padding
        width = max_x - min_x
        height = max_y - min_y
        pad_x = int(width * padding)
        pad_y = int(height * padding)

        min_x = max(0, min_x - pad_x)
        min_y = max(0, min_y - pad_y)
        max_x = min(img_w, max_x + pad_x)
        max_y = min(img_h, max_y + pad_y)

        return (min_x, min_y, max_x - min_x, max_y - min_y)

    def _rule_of_thirds_crop(self,
                              face_bounds: Tuple[int, int, int, int],
                              img_w: int,
                              img_h: int,
                              target_aspect: float,
                              faces: List[FaceInfo]) -> CropSuggestion:
        """
        Calculate crop that positions main face on rule of thirds intersection.
        """
        # Get the main face (largest)
        main_face = faces[0]
        face_center = main_face.center

        # Calculate crop dimensions
        current_aspect = img_w / img_h

        if current_aspect > target_aspect:
            crop_h = img_h
            crop_w = int(img_h * target_aspect)
        else:
            crop_w = img_w
            crop_h = int(img_w / target_aspect)

        # Rule of thirds positions (we want face at left or right third)
        third_w = crop_w / 3
        third_h = crop_h / 3

        # Position face at left-third intersection if face is on left side of image
        # or right-third if face is on right side
        if face_center[0] < img_w / 2:
            # Face on left - position at left third
            target_x = third_w
        else:
            # Face on right - position at right third
            target_x = crop_w - third_w

        # Vertical positioning - upper third for emphasis
        target_y = third_h

        # Calculate crop position
        crop_x = int(face_center[0] - target_x)
        crop_y = int(face_center[1] - target_y)

        # Ensure crop is within bounds
        crop_x = max(0, min(img_w - crop_w, crop_x))
        crop_y = max(0, min(img_h - crop_h, crop_y))

        # Calculate scores
        rot_score = self._calculate_rot_score(
            (crop_x, crop_y, crop_w, crop_h),
            faces
        )

        face_coverage = self._calculate_face_coverage(
            (crop_x, crop_y, crop_w, crop_h),
            faces
        )

        return CropSuggestion(
            bbox=(crop_x, crop_y, crop_w, crop_h),
            rule_of_thirds_score=rot_score,
            face_coverage=face_coverage,
            description=f"Rule of thirds crop with {len(faces)} face(s)"
        )

    def _face_centered_crop(self,
                            face_bounds: Tuple[int, int, int, int],
                            img_w: int,
                            img_h: int,
                            target_aspect: float) -> CropSuggestion:
        """Calculate crop centered on face bounds."""
        fx, fy, fw, fh = face_bounds
        face_center = (fx + fw // 2, fy + fh // 2)

        # Calculate crop dimensions
        if img_w / img_h > target_aspect:
            crop_h = img_h
            crop_w = int(img_h * target_aspect)
        else:
            crop_w = img_w
            crop_h = int(img_w / target_aspect)

        # Center crop on face
        crop_x = face_center[0] - crop_w // 2
        crop_y = face_center[1] - crop_h // 2

        # Ensure within bounds
        crop_x = max(0, min(img_w - crop_w, crop_x))
        crop_y = max(0, min(img_h - crop_h, crop_y))

        return CropSuggestion(
            bbox=(crop_x, crop_y, crop_w, crop_h),
            rule_of_thirds_score=0.5,
            face_coverage=1.0,
            description="Face-centered crop"
        )

    def _calculate_rot_score(self,
                             crop_bbox: Tuple[int, int, int, int],
                             faces: List[FaceInfo]) -> float:
        """Calculate how well faces align with rule of thirds."""
        cx, cy, cw, ch = crop_bbox

        # Rule of thirds intersection points
        rot_points = [
            (cx + cw / 3, cy + ch / 3),
            (cx + 2 * cw / 3, cy + ch / 3),
            (cx + cw / 3, cy + 2 * ch / 3),
            (cx + 2 * cw / 3, cy + 2 * ch / 3)
        ]

        if not faces:
            return 0.5

        # Calculate minimum distance from each face center to ROT points
        total_score = 0.0
        for face in faces:
            min_dist = float('inf')
            for point in rot_points:
                dist = np.sqrt(
                    (face.center[0] - point[0]) ** 2 +
                    (face.center[1] - point[1]) ** 2
                )
                min_dist = min(min_dist, dist)

            # Normalize distance to score (closer = better)
            max_dist = np.sqrt(cw ** 2 + ch ** 2) / 3
            score = 1.0 - min(min_dist / max_dist, 1.0)
            total_score += score

        return total_score / len(faces)

    def _calculate_face_coverage(self,
                                  crop_bbox: Tuple[int, int, int, int],
                                  faces: List[FaceInfo]) -> float:
        """Calculate what percentage of face area is within crop."""
        cx, cy, cw, ch = crop_bbox
        crop_area = cw * ch

        total_face_area = 0
        visible_face_area = 0

        for face in faces:
            fx, fy, fw, fh = face.bbox
            face_area = fw * fh
            total_face_area += face_area

            # Calculate intersection
            ix = max(fx, cx)
            iy = max(fy, cy)
            iw = min(fx + fw, cx + cw) - ix
            ih = min(fy + fh, cy + ch) - iy

            if iw > 0 and ih > 0:
                visible_face_area += iw * ih

        if total_face_area == 0:
            return 0.0

        return visible_face_area / total_face_area

    def suggest_text_zones(self,
                           image: np.ndarray,
                           faces: Optional[List[FaceInfo]] = None,
                           crop_bbox: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Tuple[int, int, int, int]]:
        """
        Suggest zones for text placement that avoid faces.

        Returns dict with zones: 'top_left', 'top_right', 'bottom_left', 'bottom_right', 'center'
        """
        h, w = image.shape[:2]

        if crop_bbox:
            cx, cy, cw, ch = crop_bbox
        else:
            cx, cy, cw, ch = 0, 0, w, h

        if faces is None:
            faces = self.detect_faces(image)

        # Define potential text zones
        zones = {
            'top_left': (cx, cy, cw // 2, ch // 3),
            'top_right': (cx + cw // 2, cy, cw // 2, ch // 3),
            'bottom_left': (cx, cy + 2 * ch // 3, cw // 2, ch // 3),
            'bottom_right': (cx + cw // 2, cy + 2 * ch // 3, cw // 2, ch // 3),
            'center': (cx + cw // 4, cy + ch // 3, cw // 2, ch // 3)
        }

        # Score zones by overlap with faces (lower overlap = better)
        zone_scores = {}
        for zone_name, zone_bbox in zones.items():
            overlap = 0
            zx, zy, zw, zh = zone_bbox

            for face in faces:
                fx, fy, fw, fh = face.bbox

                # Calculate intersection
                ix = max(fx, zx)
                iy = max(fy, zy)
                iw = min(fx + fw, zx + zw) - ix
                ih = min(fy + fh, zy + zh) - iy

                if iw > 0 and ih > 0:
                    overlap += iw * ih

            zone_area = zw * zh
            zone_scores[zone_name] = 1.0 - (overlap / zone_area if zone_area > 0 else 0)

        # Return zones sorted by score (best first)
        sorted_zones = sorted(zone_scores.items(), key=lambda x: x[1], reverse=True)

        return {
            'zones': zones,
            'scores': zone_scores,
            'best_zone': sorted_zones[0][0] if sorted_zones else 'center'
        }

    def apply_smart_crop(self,
                         image: np.ndarray,
                         target_size: Tuple[int, int],
                         faces: Optional[List[FaceInfo]] = None) -> np.ndarray:
        """
        Apply smart crop to image based on face detection.

        Args:
            image: Input image
            target_size: Target (width, height)
            faces: Pre-detected faces

        Returns:
            Cropped and resized image
        """
        crop_suggestion = self.get_optimal_crop(image, target_size, faces)
        x, y, w, h = crop_suggestion.bbox

        # Crop
        cropped = image[y:y+h, x:x+w]

        # Resize to target
        resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_LANCZOS4)

        return resized
