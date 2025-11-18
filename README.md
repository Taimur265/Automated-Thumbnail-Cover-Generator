# Automated Thumbnail & Cover Generator

A comprehensive Python toolkit for generating platform-optimized thumbnails and cover images using AI-powered enhancements, face detection, and smart text overlay.

## Features

- **Frame Extraction**: Intelligent extraction of best frames from videos based on sharpness, composition, and face presence
- **Face Detection**: Automatic face detection for optimal subject positioning using rule of thirds
- **Text Overlay**: Smart text placement with contrast optimization and WCAG compliance checking
- **A/B Testing Variants**: Generate multiple thumbnail variations for testing
- **Brand Templates**: Maintain brand consistency across all thumbnails
- **Bulk Processing**: Process entire content libraries with parallel execution
- **AI Enhancement**: Optional DALL-E/Stable Diffusion integration for image improvements
- **Multi-Platform Support**: Pre-configured for YouTube, Instagram, TikTok, Twitter, LinkedIn, and more

## Installation

### Basic Installation

```bash
pip install -e .
```

### Full Installation (with all features)

```bash
pip install -e ".[full]"
```

### With AI Enhancement Support

```bash
pip install -e ".[ai]"
```

## Quick Start

### Generate a Single Thumbnail

```bash
thumbnail-gen generate video.mp4 ./output --title "Amazing Video Title" -p youtube
```

### Generate with A/B Test Variants

```bash
thumbnail-gen generate video.mp4 ./output \
    --title "My Video" \
    --subtitle "Watch Now!" \
    --platform youtube \
    --platform instagram_post \
    --variants \
    --num-variants 8
```

### Bulk Process a Directory

```bash
thumbnail-gen bulk ./videos ./thumbnails \
    --platform youtube \
    --platform tiktok \
    --title-template "{filename}" \
    --variants \
    --workers 8 \
    --report report.json
```

### Extract Best Frames from Video

```bash
thumbnail-gen extract-frames video.mp4 ./frames --num-frames 10 --method smart
```

### Apply Smart Crop with Face Detection

```bash
thumbnail-gen smart-crop image.jpg --platform youtube --output cropped.png
```

### Add Text to Image

```bash
thumbnail-gen add-text image.jpg "YOUR TEXT HERE" \
    --position bottom_left \
    --gradient \
    --output result.png
```

## Python API Usage

### Basic Thumbnail Generation

```python
from thumbnail_generator import (
    FrameExtractor, FaceDetector, TextOverlay,
    PlatformConfig, VariantGenerator
)
from PIL import Image
import cv2
import numpy as np

# Initialize components
config = PlatformConfig()
extractor = FrameExtractor()
detector = FaceDetector()
overlay = TextOverlay()

# Extract best frame from video
frames = extractor.extract_frames("video.mp4", num_frames=1, method="smart")
frame_cv, score = frames[0]
image = Image.fromarray(cv2.cvtColor(frame_cv, cv2.COLOR_BGR2RGB))

# Get platform spec
spec = config.get_spec("youtube")

# Detect faces and apply smart crop
faces = detector.detect_faces_pil(image)
cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
cropped = detector.apply_smart_crop(cv_image, spec.dimensions, faces)
final_image = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))

# Add text
thumbnail = overlay.add_title_subtitle(
    final_image,
    title="AMAZING CONTENT",
    subtitle="Watch Now!",
    position="bottom_left"
)

thumbnail.save("thumbnail.png")
```

### Generate A/B Test Variants

```python
from thumbnail_generator import VariantGenerator, TextOverlay
from PIL import Image

overlay = TextOverlay()
generator = VariantGenerator(overlay)

image = Image.open("base_image.jpg")

# Generate systematic variants for testing
variants = generator.generate_systematic_variants(
    image,
    title="Click Here!",
    subtitle="You won't believe what happens"
)

# Save all variants
paths = generator.save_variants(variants, "./variants")
print(f"Generated {len(paths)} variants")
```

### Using Brand Templates

```python
from thumbnail_generator import BrandTemplate, VariantGenerator, TextOverlay
from thumbnail_generator.config import ColorScheme

# Create a brand template
colors = ColorScheme(
    primary="#FF6B6B",
    secondary="#4ECDC4",
    accent="#FFE66D",
    text_primary="#FFFFFF",
    text_secondary="#F7F7F7",
    background="#2C3E50"
)

brand = BrandTemplate(
    name="My Brand",
    colors=colors,
    fonts={"title": "/path/to/font.ttf"},
    logo_path="/path/to/logo.png",
    logo_position="bottom_right",
    logo_scale=0.12
)

# Save template for reuse
brand.to_yaml("my_brand.yaml")

# Generate branded variants
generator = VariantGenerator(TextOverlay())
variants = generator.generate_brand_variants(
    image, "Title", "Subtitle", brand, num_variants=4
)
```

### Bulk Processing

```python
from thumbnail_generator import BulkProcessor

processor = BulkProcessor(max_workers=8)

# Estimate processing time
estimate = processor.estimate_processing_time(
    "./videos",
    platforms=["youtube", "instagram_post"],
    generate_variants=True
)
print(f"Estimated time: {estimate['estimated_minutes']:.1f} minutes")

# Process directory
results = processor.process_directory(
    input_dir="./videos",
    output_dir="./thumbnails",
    platforms=["youtube", "instagram_post"],
    title_template="{filename}",
    generate_variants=True
)

# Generate report
processor.generate_report(results, "processing_report.json")
```

### AI Enhancement (requires OpenAI API key)

```python
import os
from thumbnail_generator import AIEnhancer
from PIL import Image

os.environ["OPENAI_API_KEY"] = "your-api-key"

enhancer = AIEnhancer()

# Check API status
status = enhancer.check_api_status()
print(f"OpenAI available: {status['openai_available']}")

# Generate thumbnail concept
concept = enhancer.generate_thumbnail_concept(
    topic="Python Tutorial for Beginners",
    style="youtube",
    elements=["code editor", "python logo"]
)
print(f"Suggested title: {concept['title_text']}")

# Enhance image colors
image = Image.open("thumbnail.png")
enhanced = enhancer.enhance_colors(image, style="vibrant")
enhanced.save("enhanced.png")
```

## Supported Platforms

| Platform | Dimensions | Aspect Ratio | Notes |
|----------|------------|--------------|-------|
| YouTube | 1280x720 | 16:9 | Standard thumbnail |
| YouTube Shorts | 1080x1920 | 9:16 | Vertical format |
| Instagram Post | 1080x1080 | 1:1 | Square format |
| Instagram Story | 1080x1920 | 9:16 | Full screen |
| TikTok | 1080x1920 | 9:16 | Vertical video |
| Twitter/X | 1200x675 | 16:9 | In-feed display |
| Facebook | 1200x630 | 1.91:1 | Link preview |
| LinkedIn | 1200x627 | 1.91:1 | Article thumbnail |
| Twitch | 1280x720 | 16:9 | Stream thumbnail |
| Podcast | 3000x3000 | 1:1 | Cover art |

## CLI Commands

```bash
# List all commands
thumbnail-gen --help

# Generate thumbnails
thumbnail-gen generate [OPTIONS] SOURCE OUTPUT

# Bulk process
thumbnail-gen bulk [OPTIONS] INPUT_DIR OUTPUT_DIR

# Extract frames
thumbnail-gen extract-frames [OPTIONS] VIDEO_PATH OUTPUT_DIR

# List platforms
thumbnail-gen list-platforms

# List templates
thumbnail-gen list-templates

# Create brand template
thumbnail-gen create-template [OPTIONS] OUTPUT_PATH

# Smart crop
thumbnail-gen smart-crop [OPTIONS] IMAGE_PATH

# Add text
thumbnail-gen add-text [OPTIONS] IMAGE_PATH TEXT

# AI enhance
thumbnail-gen ai-enhance [OPTIONS] IMAGE_PATH
```

## Configuration

### Environment Variables

- `OPENAI_API_KEY`: Required for AI enhancement features

### Brand Template Structure

```yaml
name: My Brand
colors:
  primary: "#FF6B6B"
  secondary: "#4ECDC4"
  accent: "#FFE66D"
  text_primary: "#FFFFFF"
  text_secondary: "#F7F7F7"
  background: "#2C3E50"
fonts:
  title: "path/to/title-font.ttf"
  subtitle: "path/to/subtitle-font.ttf"
logo_path: "path/to/logo.png"
logo_position: bottom_right
logo_scale: 0.12
overlay_opacity: 0.4
```

## Best Practices

### YouTube Thumbnails
- Use 3-6 words maximum
- High contrast text (WCAG 4.5:1 minimum)
- Face expressions draw attention
- Avoid text in top-right corner (timestamp area)
- Bold, readable fonts

### Instagram
- Minimal text - let image speak
- Consistent brand colors
- Consider carousel indicators at bottom

### TikTok
- Keep text in center-top area
- Avoid bottom 20% (UI elements)
- Use trending fonts/styles

## Project Structure

```
thumbnail_generator/
├── __init__.py          # Package initialization
├── config.py            # Platform specs and templates
├── frame_extractor.py   # Video frame extraction
├── face_detector.py     # Face detection and cropping
├── text_overlay.py      # Text rendering
├── variant_generator.py # A/B test variants
├── bulk_processor.py    # Batch processing
├── ai_enhancer.py       # AI integration
└── cli.py               # Command-line interface
```

## Dependencies

### Core
- Pillow >= 10.0.0
- OpenCV >= 4.8.0
- NumPy >= 1.24.0
- Click >= 8.1.0
- PyYAML >= 6.0.0
- tqdm >= 4.65.0

### Optional
- face-recognition (for advanced face detection)
- moviepy (for video processing)
- openai (for AI enhancement)
- diffusers, torch (for local Stable Diffusion)

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
