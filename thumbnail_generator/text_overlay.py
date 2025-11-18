"""
Text overlay system with platform-specific best practices and contrast optimization.
"""

import os
import math
from typing import Tuple, Optional, Dict, List
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import numpy as np


class TextOverlay:
    """
    Apply text overlays to images with smart contrast optimization.

    Features:
    - Auto-contrast text colors
    - Text shadows and outlines
    - Platform-specific positioning
    - Multi-line text support
    - Gradient overlays for readability
    """

    def __init__(self, default_font_path: Optional[str] = None):
        """
        Initialize text overlay system.

        Args:
            default_font_path: Path to default font file
        """
        self.default_font_path = default_font_path

    def add_text(self,
                 image: Image.Image,
                 text: str,
                 position: str = "bottom_left",
                 font_path: Optional[str] = None,
                 font_size: Optional[int] = None,
                 color: str = "#FFFFFF",
                 stroke_color: str = "#000000",
                 stroke_width: int = 2,
                 shadow: bool = True,
                 auto_contrast: bool = True,
                 padding: int = 20,
                 max_width_ratio: float = 0.8) -> Image.Image:
        """
        Add text overlay to image.

        Args:
            image: Input PIL Image
            text: Text to add
            position: Position - 'top_left', 'top_right', 'bottom_left', 'bottom_right', 'center'
            font_path: Path to font file
            font_size: Font size (auto-calculated if None)
            color: Text color
            stroke_color: Outline color
            stroke_width: Outline width
            shadow: Add drop shadow
            auto_contrast: Auto-adjust text color for contrast
            padding: Padding from edges
            max_width_ratio: Maximum width of text as ratio of image width

        Returns:
            Image with text overlay
        """
        img = image.copy()
        draw = ImageDraw.Draw(img)

        # Get font
        if font_size is None:
            font_size = int(img.height * 0.06)  # 6% of image height

        font = self._get_font(font_path, font_size)

        # Calculate text position and wrap text
        max_width = int(img.width * max_width_ratio)
        wrapped_text = self._wrap_text(text, font, max_width, draw)

        # Get text bounding box
        bbox = draw.multiline_textbbox((0, 0), wrapped_text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        # Calculate position
        x, y = self._calculate_position(
            position, img.width, img.height,
            text_width, text_height, padding
        )

        # Auto-contrast adjustment
        if auto_contrast:
            region = img.crop((
                max(0, x - 10),
                max(0, y - 10),
                min(img.width, x + text_width + 10),
                min(img.height, y + text_height + 10)
            ))
            color, stroke_color = self._get_contrast_colors(region, color)

        # Add shadow
        if shadow:
            shadow_offset = max(2, stroke_width)
            draw.multiline_text(
                (x + shadow_offset, y + shadow_offset),
                wrapped_text,
                font=font,
                fill=(0, 0, 0, 128),
                align="left"
            )

        # Add stroke/outline
        if stroke_width > 0:
            # Draw text multiple times offset for outline effect
            for dx in range(-stroke_width, stroke_width + 1):
                for dy in range(-stroke_width, stroke_width + 1):
                    if dx != 0 or dy != 0:
                        draw.multiline_text(
                            (x + dx, y + dy),
                            wrapped_text,
                            font=font,
                            fill=stroke_color,
                            align="left"
                        )

        # Draw main text
        draw.multiline_text(
            (x, y),
            wrapped_text,
            font=font,
            fill=color,
            align="left"
        )

        return img

    def add_gradient_overlay(self,
                             image: Image.Image,
                             direction: str = "bottom",
                             color: str = "#000000",
                             opacity: float = 0.5,
                             size_ratio: float = 0.4) -> Image.Image:
        """
        Add gradient overlay for better text readability.

        Args:
            image: Input image
            direction: Gradient direction - 'top', 'bottom', 'left', 'right'
            color: Overlay color
            opacity: Maximum opacity (0-1)
            size_ratio: Size of gradient as ratio of image dimension

        Returns:
            Image with gradient overlay
        """
        img = image.copy().convert("RGBA")
        width, height = img.size

        # Create gradient
        gradient = Image.new("RGBA", (width, height), (0, 0, 0, 0))

        # Parse color
        r, g, b = self._hex_to_rgb(color)

        # Calculate gradient based on direction
        if direction == "bottom":
            for y in range(height):
                ratio = y / height
                if ratio > (1 - size_ratio):
                    alpha = int(255 * opacity * (ratio - (1 - size_ratio)) / size_ratio)
                    for x in range(width):
                        gradient.putpixel((x, y), (r, g, b, alpha))
        elif direction == "top":
            for y in range(height):
                ratio = 1 - (y / height)
                if ratio > (1 - size_ratio):
                    alpha = int(255 * opacity * (ratio - (1 - size_ratio)) / size_ratio)
                    for x in range(width):
                        gradient.putpixel((x, y), (r, g, b, alpha))
        elif direction == "left":
            for x in range(width):
                ratio = 1 - (x / width)
                if ratio > (1 - size_ratio):
                    alpha = int(255 * opacity * (ratio - (1 - size_ratio)) / size_ratio)
                    for y in range(height):
                        gradient.putpixel((x, y), (r, g, b, alpha))
        elif direction == "right":
            for x in range(width):
                ratio = x / width
                if ratio > (1 - size_ratio):
                    alpha = int(255 * opacity * (ratio - (1 - size_ratio)) / size_ratio)
                    for y in range(height):
                        gradient.putpixel((x, y), (r, g, b, alpha))

        # Composite
        img = Image.alpha_composite(img, gradient)
        return img.convert("RGB")

    def add_title_subtitle(self,
                           image: Image.Image,
                           title: str,
                           subtitle: Optional[str] = None,
                           position: str = "bottom_left",
                           title_font_path: Optional[str] = None,
                           subtitle_font_path: Optional[str] = None,
                           title_size_ratio: float = 0.08,
                           subtitle_size_ratio: float = 0.04,
                           title_color: str = "#FFFFFF",
                           subtitle_color: str = "#E0E0E0",
                           add_gradient: bool = True,
                           padding: int = 30) -> Image.Image:
        """
        Add title and subtitle to image.

        Args:
            image: Input image
            title: Main title text
            subtitle: Secondary text
            position: Text position
            title_font_path: Font for title
            subtitle_font_path: Font for subtitle
            title_size_ratio: Title font size as ratio of image height
            subtitle_size_ratio: Subtitle font size ratio
            title_color: Title text color
            subtitle_color: Subtitle text color
            add_gradient: Add gradient overlay behind text
            padding: Padding from edges

        Returns:
            Image with title and subtitle
        """
        img = image.copy()

        # Add gradient overlay for readability
        if add_gradient:
            if "bottom" in position:
                img = self.add_gradient_overlay(img, "bottom", "#000000", 0.6, 0.5)
            elif "top" in position:
                img = self.add_gradient_overlay(img, "top", "#000000", 0.6, 0.5)

        # Calculate font sizes
        title_size = int(img.height * title_size_ratio)
        subtitle_size = int(img.height * subtitle_size_ratio)

        # Add subtitle first (if it goes below title)
        if subtitle and "bottom" in position:
            # Calculate subtitle position (above the bottom padding)
            img = self.add_text(
                img, subtitle,
                position=position,
                font_path=subtitle_font_path,
                font_size=subtitle_size,
                color=subtitle_color,
                stroke_width=1,
                padding=padding,
                auto_contrast=False
            )

        # Add title
        title_padding = padding
        if subtitle and "bottom" in position:
            # Adjust title position above subtitle
            title_padding = padding + subtitle_size + 15

        img = self.add_text(
            img, title,
            position=position,
            font_path=title_font_path,
            font_size=title_size,
            color=title_color,
            stroke_width=3,
            padding=title_padding,
            auto_contrast=False
        )

        # Add subtitle above for top positions
        if subtitle and "top" in position:
            subtitle_padding = padding + title_size + 10
            img = self.add_text(
                img, subtitle,
                position=position,
                font_path=subtitle_font_path,
                font_size=subtitle_size,
                color=subtitle_color,
                stroke_width=1,
                padding=subtitle_padding,
                auto_contrast=False
            )

        return img

    def add_logo(self,
                 image: Image.Image,
                 logo_path: str,
                 position: str = "bottom_right",
                 scale: float = 0.15,
                 padding: int = 20,
                 opacity: float = 1.0) -> Image.Image:
        """
        Add logo to image.

        Args:
            image: Input image
            logo_path: Path to logo file
            position: Logo position
            scale: Logo scale relative to image width
            padding: Padding from edges
            opacity: Logo opacity (0-1)

        Returns:
            Image with logo
        """
        if not os.path.exists(logo_path):
            raise FileNotFoundError(f"Logo not found: {logo_path}")

        img = image.copy().convert("RGBA")
        logo = Image.open(logo_path).convert("RGBA")

        # Scale logo
        logo_width = int(img.width * scale)
        logo_height = int(logo.height * (logo_width / logo.width))
        logo = logo.resize((logo_width, logo_height), Image.Resampling.LANCZOS)

        # Apply opacity
        if opacity < 1.0:
            logo_arr = np.array(logo)
            logo_arr[:, :, 3] = (logo_arr[:, :, 3] * opacity).astype(np.uint8)
            logo = Image.fromarray(logo_arr)

        # Calculate position
        if "right" in position:
            x = img.width - logo_width - padding
        elif "left" in position:
            x = padding
        else:  # center
            x = (img.width - logo_width) // 2

        if "bottom" in position:
            y = img.height - logo_height - padding
        elif "top" in position:
            y = padding
        else:  # center
            y = (img.height - logo_height) // 2

        # Paste logo
        img.paste(logo, (x, y), logo)
        return img.convert("RGB")

    def _get_font(self, font_path: Optional[str], size: int) -> ImageFont.FreeTypeFont:
        """Get PIL font object."""
        if font_path and os.path.exists(font_path):
            return ImageFont.truetype(font_path, size)
        elif self.default_font_path and os.path.exists(self.default_font_path):
            return ImageFont.truetype(self.default_font_path, size)
        else:
            # Fall back to default font
            try:
                return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
            except OSError:
                return ImageFont.load_default()

    def _wrap_text(self, text: str, font: ImageFont.FreeTypeFont, max_width: int, draw: ImageDraw.Draw) -> str:
        """Wrap text to fit within max width."""
        words = text.split()
        lines = []
        current_line = []

        for word in words:
            test_line = ' '.join(current_line + [word])
            bbox = draw.textbbox((0, 0), test_line, font=font)
            width = bbox[2] - bbox[0]

            if width <= max_width:
                current_line.append(word)
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                current_line = [word]

        if current_line:
            lines.append(' '.join(current_line))

        return '\n'.join(lines)

    def _calculate_position(self,
                            position: str,
                            img_width: int,
                            img_height: int,
                            text_width: int,
                            text_height: int,
                            padding: int) -> Tuple[int, int]:
        """Calculate text position based on position string."""
        if "right" in position:
            x = img_width - text_width - padding
        elif "left" in position:
            x = padding
        else:  # center
            x = (img_width - text_width) // 2

        if "bottom" in position:
            y = img_height - text_height - padding
        elif "top" in position:
            y = padding
        else:  # center
            y = (img_height - text_height) // 2

        return x, y

    def _get_contrast_colors(self,
                             region: Image.Image,
                             preferred_color: str) -> Tuple[str, str]:
        """
        Get text and stroke colors that contrast well with the image region.

        Uses WCAG contrast ratio guidelines.
        """
        # Calculate average luminance of region
        arr = np.array(region.convert("RGB"))
        avg_color = arr.mean(axis=(0, 1))

        # Calculate relative luminance
        luminance = self._calculate_luminance(avg_color)

        # If background is light, use dark text; if dark, use light text
        if luminance > 0.5:
            text_color = "#000000"
            stroke_color = "#FFFFFF"
        else:
            text_color = "#FFFFFF"
            stroke_color = "#000000"

        # Check if preferred color has sufficient contrast
        preferred_rgb = self._hex_to_rgb(preferred_color)
        preferred_luminance = self._calculate_luminance(preferred_rgb)
        contrast_ratio = self._calculate_contrast_ratio(luminance, preferred_luminance)

        # WCAG AA requires 4.5:1 for normal text
        if contrast_ratio >= 4.5:
            text_color = preferred_color

        return text_color, stroke_color

    def _calculate_luminance(self, rgb: Tuple[float, float, float]) -> float:
        """Calculate relative luminance of a color."""
        r, g, b = [x / 255.0 for x in rgb]

        def adjust(c):
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        return 0.2126 * adjust(r) + 0.7152 * adjust(g) + 0.0722 * adjust(b)

    def _calculate_contrast_ratio(self, l1: float, l2: float) -> float:
        """Calculate contrast ratio between two luminance values."""
        lighter = max(l1, l2)
        darker = min(l1, l2)
        return (lighter + 0.05) / (darker + 0.05)

    def _hex_to_rgb(self, hex_color: str) -> Tuple[int, int, int]:
        """Convert hex color to RGB tuple."""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

    def check_contrast(self,
                       image: Image.Image,
                       text_color: str,
                       region: Optional[Tuple[int, int, int, int]] = None) -> Dict:
        """
        Check contrast ratio of text color against image region.

        Returns contrast analysis with WCAG compliance info.
        """
        if region:
            sample = image.crop(region)
        else:
            sample = image

        arr = np.array(sample.convert("RGB"))
        avg_color = arr.mean(axis=(0, 1))

        bg_luminance = self._calculate_luminance(avg_color)
        text_rgb = self._hex_to_rgb(text_color)
        text_luminance = self._calculate_luminance(text_rgb)

        ratio = self._calculate_contrast_ratio(bg_luminance, text_luminance)

        return {
            "contrast_ratio": ratio,
            "wcag_aa_normal": ratio >= 4.5,
            "wcag_aa_large": ratio >= 3.0,
            "wcag_aaa_normal": ratio >= 7.0,
            "wcag_aaa_large": ratio >= 4.5,
            "background_luminance": bg_luminance,
            "text_luminance": text_luminance,
            "recommendation": "Good contrast" if ratio >= 4.5 else "Consider adjusting text color"
        }
