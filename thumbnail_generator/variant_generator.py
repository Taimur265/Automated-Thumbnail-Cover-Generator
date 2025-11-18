"""
A/B testing variant generator for thumbnails.
"""

import os
import random
from typing import List, Dict, Optional, Tuple
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
from dataclasses import dataclass, field

from .text_overlay import TextOverlay
from .config import BrandTemplate


@dataclass
class VariantConfig:
    """Configuration for a thumbnail variant."""
    name: str
    text_position: str
    color_scheme: str
    filter_type: Optional[str]
    text_style: Dict
    overlay_opacity: float
    brightness_adjust: float = 1.0
    contrast_adjust: float = 1.0
    saturation_adjust: float = 1.0


@dataclass
class GeneratedVariant:
    """A generated thumbnail variant."""
    image: Image.Image
    config: VariantConfig
    variant_id: str
    metadata: Dict = field(default_factory=dict)


class VariantGenerator:
    """
    Generate multiple thumbnail variants for A/B testing.

    Creates variations in:
    - Text positioning
    - Color schemes
    - Filters and effects
    - Brightness/contrast
    - Layout styles
    """

    # Predefined text positions for testing
    TEXT_POSITIONS = [
        "top_left", "top_right", "bottom_left", "bottom_right", "center"
    ]

    # Color scheme variations
    COLOR_SCHEMES = {
        "high_contrast": {
            "text_primary": "#FFFFFF",
            "text_secondary": "#F0F0F0",
            "stroke": "#000000",
            "overlay": "#000000"
        },
        "warm": {
            "text_primary": "#FFF8E1",
            "text_secondary": "#FFE0B2",
            "stroke": "#BF360C",
            "overlay": "#3E2723"
        },
        "cool": {
            "text_primary": "#E3F2FD",
            "text_secondary": "#BBDEFB",
            "stroke": "#0D47A1",
            "overlay": "#1A237E"
        },
        "vibrant": {
            "text_primary": "#FFFF00",
            "text_secondary": "#FF4081",
            "stroke": "#000000",
            "overlay": "#311B92"
        },
        "minimal": {
            "text_primary": "#FFFFFF",
            "text_secondary": "#BDBDBD",
            "stroke": "#424242",
            "overlay": "#212121"
        }
    }

    # Filter presets
    FILTER_PRESETS = {
        "none": None,
        "sharpen": ImageFilter.SHARPEN,
        "edge_enhance": ImageFilter.EDGE_ENHANCE,
        "smooth": ImageFilter.SMOOTH,
        "detail": ImageFilter.DETAIL
    }

    def __init__(self, text_overlay: Optional[TextOverlay] = None):
        """
        Initialize variant generator.

        Args:
            text_overlay: TextOverlay instance for adding text
        """
        self.text_overlay = text_overlay or TextOverlay()

    def generate_variants(self,
                          base_image: Image.Image,
                          title: str,
                          subtitle: Optional[str] = None,
                          num_variants: int = 5,
                          strategies: Optional[List[str]] = None) -> List[GeneratedVariant]:
        """
        Generate multiple thumbnail variants.

        Args:
            base_image: Base image for thumbnails
            title: Title text
            subtitle: Optional subtitle
            num_variants: Number of variants to generate
            strategies: Variation strategies to use

        Returns:
            List of GeneratedVariant objects
        """
        if strategies is None:
            strategies = ["position", "color", "filter", "exposure"]

        variants = []
        configs = self._generate_configs(num_variants, strategies)

        for i, config in enumerate(configs):
            variant = self._create_variant(
                base_image, title, subtitle, config
            )
            variants.append(GeneratedVariant(
                image=variant,
                config=config,
                variant_id=f"variant_{i+1:02d}",
                metadata={
                    "title": title,
                    "subtitle": subtitle,
                    "strategies": strategies
                }
            ))

        return variants

    def generate_systematic_variants(self,
                                     base_image: Image.Image,
                                     title: str,
                                     subtitle: Optional[str] = None) -> List[GeneratedVariant]:
        """
        Generate systematic A/B test variants covering key variations.

        Creates a comprehensive set of variants for thorough testing.
        """
        variants = []

        # Variant 1: Classic high contrast, bottom left
        configs = [
            VariantConfig(
                name="Classic",
                text_position="bottom_left",
                color_scheme="high_contrast",
                filter_type="none",
                text_style={"font_size_ratio": 0.08},
                overlay_opacity=0.5
            ),
            VariantConfig(
                name="Top Heavy",
                text_position="top_left",
                color_scheme="high_contrast",
                filter_type="none",
                text_style={"font_size_ratio": 0.08},
                overlay_opacity=0.5
            ),
            VariantConfig(
                name="Centered Bold",
                text_position="center",
                color_scheme="vibrant",
                filter_type="none",
                text_style={"font_size_ratio": 0.10},
                overlay_opacity=0.6
            ),
            VariantConfig(
                name="Warm Tones",
                text_position="bottom_left",
                color_scheme="warm",
                filter_type="none",
                text_style={"font_size_ratio": 0.08},
                overlay_opacity=0.5,
                saturation_adjust=1.2
            ),
            VariantConfig(
                name="Cool Professional",
                text_position="bottom_right",
                color_scheme="cool",
                filter_type="sharpen",
                text_style={"font_size_ratio": 0.07},
                overlay_opacity=0.4
            ),
            VariantConfig(
                name="High Energy",
                text_position="center",
                color_scheme="vibrant",
                filter_type="edge_enhance",
                text_style={"font_size_ratio": 0.09},
                overlay_opacity=0.6,
                contrast_adjust=1.2,
                saturation_adjust=1.3
            ),
            VariantConfig(
                name="Minimal Clean",
                text_position="bottom_left",
                color_scheme="minimal",
                filter_type="none",
                text_style={"font_size_ratio": 0.06},
                overlay_opacity=0.3,
                brightness_adjust=1.05
            ),
            VariantConfig(
                name="Dark Dramatic",
                text_position="bottom_left",
                color_scheme="high_contrast",
                filter_type="detail",
                text_style={"font_size_ratio": 0.08},
                overlay_opacity=0.7,
                brightness_adjust=0.9,
                contrast_adjust=1.3
            )
        ]

        for i, config in enumerate(configs):
            variant = self._create_variant(base_image, title, subtitle, config)
            variants.append(GeneratedVariant(
                image=variant,
                config=config,
                variant_id=f"systematic_{i+1:02d}_{config.name.lower().replace(' ', '_')}",
                metadata={
                    "title": title,
                    "subtitle": subtitle,
                    "type": "systematic"
                }
            ))

        return variants

    def generate_brand_variants(self,
                                base_image: Image.Image,
                                title: str,
                                subtitle: Optional[str] = None,
                                brand: BrandTemplate = None,
                                num_variants: int = 4) -> List[GeneratedVariant]:
        """
        Generate variants using brand template.
        """
        variants = []

        positions = ["bottom_left", "bottom_right", "top_left", "center"]

        for i in range(min(num_variants, len(positions))):
            config = VariantConfig(
                name=f"{brand.name} - {positions[i]}",
                text_position=positions[i],
                color_scheme="custom",
                filter_type="none",
                text_style={
                    "font_size_ratio": 0.08,
                    "color": brand.colors.text_primary,
                    "stroke_color": "#000000"
                },
                overlay_opacity=brand.overlay_opacity
            )

            # Apply brand colors
            colors = {
                "text_primary": brand.colors.text_primary,
                "text_secondary": brand.colors.text_secondary,
                "stroke": "#000000",
                "overlay": brand.colors.background
            }

            variant = self._create_variant_with_colors(
                base_image, title, subtitle, config, colors
            )

            # Add logo if available
            if brand.logo_path and os.path.exists(brand.logo_path):
                variant = self.text_overlay.add_logo(
                    variant,
                    brand.logo_path,
                    position=brand.logo_position,
                    scale=brand.logo_scale
                )

            variants.append(GeneratedVariant(
                image=variant,
                config=config,
                variant_id=f"brand_{i+1:02d}",
                metadata={
                    "title": title,
                    "subtitle": subtitle,
                    "brand": brand.name
                }
            ))

        return variants

    def _generate_configs(self,
                          num_variants: int,
                          strategies: List[str]) -> List[VariantConfig]:
        """Generate variant configurations based on strategies."""
        configs = []

        for i in range(num_variants):
            config = VariantConfig(
                name=f"Variant {i+1}",
                text_position=random.choice(self.TEXT_POSITIONS) if "position" in strategies else "bottom_left",
                color_scheme=random.choice(list(self.COLOR_SCHEMES.keys())) if "color" in strategies else "high_contrast",
                filter_type=random.choice(list(self.FILTER_PRESETS.keys())) if "filter" in strategies else "none",
                text_style={"font_size_ratio": random.uniform(0.06, 0.10)},
                overlay_opacity=random.uniform(0.3, 0.6),
                brightness_adjust=random.uniform(0.9, 1.1) if "exposure" in strategies else 1.0,
                contrast_adjust=random.uniform(0.9, 1.2) if "exposure" in strategies else 1.0,
                saturation_adjust=random.uniform(0.9, 1.3) if "exposure" in strategies else 1.0
            )
            configs.append(config)

        return configs

    def _create_variant(self,
                        base_image: Image.Image,
                        title: str,
                        subtitle: Optional[str],
                        config: VariantConfig) -> Image.Image:
        """Create a single variant from configuration."""
        colors = self.COLOR_SCHEMES.get(
            config.color_scheme,
            self.COLOR_SCHEMES["high_contrast"]
        )
        return self._create_variant_with_colors(
            base_image, title, subtitle, config, colors
        )

    def _create_variant_with_colors(self,
                                    base_image: Image.Image,
                                    title: str,
                                    subtitle: Optional[str],
                                    config: VariantConfig,
                                    colors: Dict) -> Image.Image:
        """Create variant with specific colors."""
        img = base_image.copy()

        # Apply image adjustments
        if config.brightness_adjust != 1.0:
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(config.brightness_adjust)

        if config.contrast_adjust != 1.0:
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(config.contrast_adjust)

        if config.saturation_adjust != 1.0:
            enhancer = ImageEnhance.Color(img)
            img = enhancer.enhance(config.saturation_adjust)

        # Apply filter
        if config.filter_type and config.filter_type != "none":
            filter_obj = self.FILTER_PRESETS.get(config.filter_type)
            if filter_obj:
                img = img.filter(filter_obj)

        # Add gradient overlay
        gradient_dir = "bottom" if "bottom" in config.text_position else "top"
        img = self.text_overlay.add_gradient_overlay(
            img,
            direction=gradient_dir,
            color=colors["overlay"],
            opacity=config.overlay_opacity
        )

        # Add text
        font_size = int(img.height * config.text_style.get("font_size_ratio", 0.08))

        img = self.text_overlay.add_text(
            img,
            title,
            position=config.text_position,
            font_size=font_size,
            color=colors["text_primary"],
            stroke_color=colors["stroke"],
            stroke_width=3,
            auto_contrast=False
        )

        # Add subtitle if provided
        if subtitle:
            subtitle_size = int(font_size * 0.5)
            # Calculate subtitle position offset
            padding = 30
            if "bottom" in config.text_position:
                padding = 30 + font_size + 10

            img = self.text_overlay.add_text(
                img,
                subtitle,
                position=config.text_position,
                font_size=subtitle_size,
                color=colors["text_secondary"],
                stroke_color=colors["stroke"],
                stroke_width=1,
                padding=padding,
                auto_contrast=False
            )

        return img

    def save_variants(self,
                      variants: List[GeneratedVariant],
                      output_dir: str,
                      format: str = "png",
                      quality: int = 95) -> List[str]:
        """
        Save generated variants to disk.

        Args:
            variants: List of GeneratedVariant objects
            output_dir: Output directory
            format: Image format
            quality: JPEG quality (if applicable)

        Returns:
            List of saved file paths
        """
        os.makedirs(output_dir, exist_ok=True)
        saved_paths = []

        for variant in variants:
            filename = f"{variant.variant_id}.{format}"
            path = os.path.join(output_dir, filename)

            if format.lower() == "jpg" or format.lower() == "jpeg":
                variant.image.convert("RGB").save(path, quality=quality)
            else:
                variant.image.save(path)

            saved_paths.append(path)

        return saved_paths

    def create_comparison_grid(self,
                               variants: List[GeneratedVariant],
                               cols: int = 4,
                               padding: int = 10,
                               label_height: int = 30) -> Image.Image:
        """
        Create a comparison grid of all variants.

        Args:
            variants: List of variants
            cols: Number of columns
            padding: Padding between images
            label_height: Height of label area

        Returns:
            Grid image
        """
        if not variants:
            raise ValueError("No variants to create grid")

        # Calculate grid dimensions
        rows = (len(variants) + cols - 1) // cols
        thumb_width = variants[0].image.width
        thumb_height = variants[0].image.height

        grid_width = cols * thumb_width + (cols + 1) * padding
        grid_height = rows * (thumb_height + label_height) + (rows + 1) * padding

        # Create grid image
        grid = Image.new("RGB", (grid_width, grid_height), (240, 240, 240))

        # Paste variants
        for i, variant in enumerate(variants):
            row = i // cols
            col = i % cols

            x = padding + col * (thumb_width + padding)
            y = padding + row * (thumb_height + label_height + padding)

            # Paste image
            grid.paste(variant.image, (x, y))

            # Add label (would need TextOverlay or ImageDraw)
            # For now, just position the images

        return grid
