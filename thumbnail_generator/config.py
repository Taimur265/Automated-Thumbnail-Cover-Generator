"""
Configuration module for platform specifications and brand templates.
"""

import os
import yaml
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from pathlib import Path


@dataclass
class PlatformSpec:
    """Platform-specific thumbnail specifications."""
    name: str
    width: int
    height: int
    max_file_size_kb: int
    recommended_formats: List[str]
    text_safe_zones: Dict[str, int]  # margins for text placement
    aspect_ratio: str

    @property
    def dimensions(self) -> Tuple[int, int]:
        return (self.width, self.height)


# Platform specifications based on 2024 best practices
PLATFORM_SPECS = {
    "youtube": PlatformSpec(
        name="YouTube",
        width=1280,
        height=720,
        max_file_size_kb=2048,
        recommended_formats=["jpg", "png"],
        text_safe_zones={"top": 50, "bottom": 100, "left": 50, "right": 200},
        aspect_ratio="16:9"
    ),
    "youtube_shorts": PlatformSpec(
        name="YouTube Shorts",
        width=1080,
        height=1920,
        max_file_size_kb=2048,
        recommended_formats=["jpg", "png"],
        text_safe_zones={"top": 150, "bottom": 200, "left": 40, "right": 40},
        aspect_ratio="9:16"
    ),
    "instagram_post": PlatformSpec(
        name="Instagram Post",
        width=1080,
        height=1080,
        max_file_size_kb=1024,
        recommended_formats=["jpg", "png"],
        text_safe_zones={"top": 60, "bottom": 120, "left": 40, "right": 40},
        aspect_ratio="1:1"
    ),
    "instagram_story": PlatformSpec(
        name="Instagram Story",
        width=1080,
        height=1920,
        max_file_size_kb=1024,
        recommended_formats=["jpg", "png"],
        text_safe_zones={"top": 200, "bottom": 250, "left": 40, "right": 40},
        aspect_ratio="9:16"
    ),
    "tiktok": PlatformSpec(
        name="TikTok",
        width=1080,
        height=1920,
        max_file_size_kb=1024,
        recommended_formats=["jpg", "png"],
        text_safe_zones={"top": 150, "bottom": 300, "left": 40, "right": 40},
        aspect_ratio="9:16"
    ),
    "twitter": PlatformSpec(
        name="Twitter/X",
        width=1200,
        height=675,
        max_file_size_kb=5120,
        recommended_formats=["jpg", "png", "gif"],
        text_safe_zones={"top": 40, "bottom": 40, "left": 40, "right": 40},
        aspect_ratio="16:9"
    ),
    "facebook": PlatformSpec(
        name="Facebook",
        width=1200,
        height=630,
        max_file_size_kb=1024,
        recommended_formats=["jpg", "png"],
        text_safe_zones={"top": 40, "bottom": 80, "left": 40, "right": 40},
        aspect_ratio="1.91:1"
    ),
    "linkedin": PlatformSpec(
        name="LinkedIn",
        width=1200,
        height=627,
        max_file_size_kb=5120,
        recommended_formats=["jpg", "png"],
        text_safe_zones={"top": 40, "bottom": 60, "left": 40, "right": 40},
        aspect_ratio="1.91:1"
    ),
    "twitch": PlatformSpec(
        name="Twitch",
        width=1280,
        height=720,
        max_file_size_kb=10240,
        recommended_formats=["jpg", "png"],
        text_safe_zones={"top": 50, "bottom": 50, "left": 50, "right": 50},
        aspect_ratio="16:9"
    ),
    "podcast": PlatformSpec(
        name="Podcast Cover",
        width=3000,
        height=3000,
        max_file_size_kb=512,
        recommended_formats=["jpg", "png"],
        text_safe_zones={"top": 100, "bottom": 100, "left": 100, "right": 100},
        aspect_ratio="1:1"
    ),
}


@dataclass
class ColorScheme:
    """Brand color scheme."""
    primary: str
    secondary: str
    accent: str
    text_primary: str
    text_secondary: str
    background: str


@dataclass
class BrandTemplate:
    """Brand consistency template."""
    name: str
    colors: ColorScheme
    fonts: Dict[str, str]  # font_type: font_path
    logo_path: Optional[str] = None
    logo_position: str = "bottom_right"
    logo_scale: float = 0.15
    text_styles: Dict[str, Dict] = field(default_factory=dict)
    overlay_opacity: float = 0.3

    def __post_init__(self):
        if not self.text_styles:
            self.text_styles = {
                "title": {
                    "font_size_ratio": 0.08,  # relative to image height
                    "font_weight": "bold",
                    "color": self.colors.text_primary,
                    "stroke_width": 3,
                    "stroke_color": "#000000"
                },
                "subtitle": {
                    "font_size_ratio": 0.04,
                    "font_weight": "regular",
                    "color": self.colors.text_secondary,
                    "stroke_width": 2,
                    "stroke_color": "#000000"
                }
            }

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "BrandTemplate":
        """Load brand template from YAML file."""
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)

        colors = ColorScheme(**data['colors'])
        return cls(
            name=data['name'],
            colors=colors,
            fonts=data.get('fonts', {}),
            logo_path=data.get('logo_path'),
            logo_position=data.get('logo_position', 'bottom_right'),
            logo_scale=data.get('logo_scale', 0.15),
            text_styles=data.get('text_styles', {}),
            overlay_opacity=data.get('overlay_opacity', 0.3)
        )

    def to_yaml(self, yaml_path: str):
        """Save brand template to YAML file."""
        data = {
            'name': self.name,
            'colors': {
                'primary': self.colors.primary,
                'secondary': self.colors.secondary,
                'accent': self.colors.accent,
                'text_primary': self.colors.text_primary,
                'text_secondary': self.colors.text_secondary,
                'background': self.colors.background
            },
            'fonts': self.fonts,
            'logo_path': self.logo_path,
            'logo_position': self.logo_position,
            'logo_scale': self.logo_scale,
            'text_styles': self.text_styles,
            'overlay_opacity': self.overlay_opacity
        }

        with open(yaml_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)


class PlatformConfig:
    """Manager for platform configurations."""

    def __init__(self):
        self.specs = PLATFORM_SPECS.copy()
        self.custom_specs = {}

    def get_spec(self, platform: str) -> PlatformSpec:
        """Get specification for a platform."""
        platform = platform.lower().replace(" ", "_")
        if platform in self.specs:
            return self.specs[platform]
        if platform in self.custom_specs:
            return self.custom_specs[platform]
        raise ValueError(f"Unknown platform: {platform}. Available: {list(self.specs.keys())}")

    def add_custom_spec(self, spec: PlatformSpec):
        """Add a custom platform specification."""
        key = spec.name.lower().replace(" ", "_")
        self.custom_specs[key] = spec

    def list_platforms(self) -> List[str]:
        """List all available platforms."""
        return list(self.specs.keys()) + list(self.custom_specs.keys())

    @staticmethod
    def get_text_best_practices(platform: str) -> Dict:
        """Get text overlay best practices for a platform."""
        practices = {
            "youtube": {
                "max_words": 6,
                "font_size_range": (48, 96),
                "recommended_position": "bottom_left",
                "avoid_zones": ["top_right"],  # timestamp/duration overlay
                "contrast_min": 4.5,
                "tips": [
                    "Use bold, high-contrast text",
                    "Avoid text in top-right (timestamp area)",
                    "3-6 words maximum for readability",
                    "Use expressions/emotions in faces"
                ]
            },
            "instagram_post": {
                "max_words": 8,
                "font_size_range": (36, 72),
                "recommended_position": "center",
                "avoid_zones": ["bottom"],  # caption preview
                "contrast_min": 4.5,
                "tips": [
                    "Minimal text, let image speak",
                    "Use branded fonts consistently",
                    "Consider carousel indicators at bottom"
                ]
            },
            "tiktok": {
                "max_words": 5,
                "font_size_range": (48, 84),
                "recommended_position": "center",
                "avoid_zones": ["bottom", "right"],  # UI elements
                "contrast_min": 4.5,
                "tips": [
                    "Keep text in center-top area",
                    "Avoid bottom 20% (captions/buttons)",
                    "Use trending fonts/styles"
                ]
            },
            "twitter": {
                "max_words": 10,
                "font_size_range": (32, 64),
                "recommended_position": "center",
                "avoid_zones": [],
                "contrast_min": 4.5,
                "tips": [
                    "Text should be readable in feed",
                    "Consider dark mode appearance"
                ]
            }
        }

        platform = platform.lower().replace(" ", "_")
        return practices.get(platform, {
            "max_words": 8,
            "font_size_range": (36, 72),
            "recommended_position": "center",
            "avoid_zones": [],
            "contrast_min": 4.5,
            "tips": ["Use high contrast text", "Keep it simple and readable"]
        })


# Default brand templates
DEFAULT_TEMPLATES = {
    "modern_minimal": BrandTemplate(
        name="Modern Minimal",
        colors=ColorScheme(
            primary="#2563EB",
            secondary="#1E40AF",
            accent="#F59E0B",
            text_primary="#FFFFFF",
            text_secondary="#E5E7EB",
            background="#111827"
        ),
        fonts={
            "title": "Inter-Bold.ttf",
            "subtitle": "Inter-Regular.ttf"
        }
    ),
    "vibrant_energy": BrandTemplate(
        name="Vibrant Energy",
        colors=ColorScheme(
            primary="#EC4899",
            secondary="#8B5CF6",
            accent="#10B981",
            text_primary="#FFFFFF",
            text_secondary="#FDF2F8",
            background="#1F2937"
        ),
        fonts={
            "title": "Poppins-Bold.ttf",
            "subtitle": "Poppins-Regular.ttf"
        }
    ),
    "professional_dark": BrandTemplate(
        name="Professional Dark",
        colors=ColorScheme(
            primary="#3B82F6",
            secondary="#6366F1",
            accent="#F97316",
            text_primary="#F9FAFB",
            text_secondary="#D1D5DB",
            background="#0F172A"
        ),
        fonts={
            "title": "Roboto-Bold.ttf",
            "subtitle": "Roboto-Regular.ttf"
        }
    ),
    "warm_friendly": BrandTemplate(
        name="Warm Friendly",
        colors=ColorScheme(
            primary="#F59E0B",
            secondary="#D97706",
            accent="#EF4444",
            text_primary="#FFFFFF",
            text_secondary="#FEF3C7",
            background="#292524"
        ),
        fonts={
            "title": "Nunito-Bold.ttf",
            "subtitle": "Nunito-Regular.ttf"
        }
    )
}
