"""
Automated Thumbnail & Cover Generator

A comprehensive toolkit for generating platform-optimized thumbnails and covers
using AI-powered enhancements, face detection, and smart text overlay.
"""

__version__ = "1.0.0"
__author__ = "Thumbnail Generator Team"

from .config import PlatformConfig, BrandTemplate
from .frame_extractor import FrameExtractor
from .face_detector import FaceDetector
from .text_overlay import TextOverlay
from .variant_generator import VariantGenerator
from .bulk_processor import BulkProcessor
from .ai_enhancer import AIEnhancer

__all__ = [
    "PlatformConfig",
    "BrandTemplate",
    "FrameExtractor",
    "FaceDetector",
    "TextOverlay",
    "VariantGenerator",
    "BulkProcessor",
    "AIEnhancer",
]
