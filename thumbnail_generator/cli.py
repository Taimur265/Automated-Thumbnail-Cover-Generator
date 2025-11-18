"""
Command-line interface for the Thumbnail Generator.
"""

import os
import sys
import click
from pathlib import Path
from PIL import Image
import cv2
import numpy as np

from .config import PlatformConfig, BrandTemplate, PLATFORM_SPECS, DEFAULT_TEMPLATES
from .frame_extractor import FrameExtractor
from .face_detector import FaceDetector
from .text_overlay import TextOverlay
from .variant_generator import VariantGenerator
from .bulk_processor import BulkProcessor, BulkJob
from .ai_enhancer import AIEnhancer


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """Automated Thumbnail & Cover Generator

    Generate platform-optimized thumbnails with AI-powered enhancements,
    face detection, and smart text overlay.
    """
    pass


@cli.command()
@click.argument('source', type=click.Path(exists=True))
@click.argument('output', type=click.Path())
@click.option('--platform', '-p', multiple=True, default=['youtube'],
              help='Target platform(s)')
@click.option('--title', '-t', required=True, help='Thumbnail title text')
@click.option('--subtitle', '-s', help='Subtitle text')
@click.option('--brand', '-b', type=click.Path(exists=True),
              help='Brand template YAML file')
@click.option('--variants', '-v', is_flag=True, help='Generate A/B test variants')
@click.option('--num-variants', default=5, help='Number of variants to generate')
def generate(source, output, platform, title, subtitle, brand, variants, num_variants):
    """Generate thumbnails from video or image.

    SOURCE: Path to video or image file
    OUTPUT: Output directory
    """
    click.echo(f"Generating thumbnails from: {source}")

    # Initialize components
    config = PlatformConfig()
    frame_extractor = FrameExtractor()
    face_detector = FaceDetector()
    text_overlay = TextOverlay()
    variant_generator = VariantGenerator(text_overlay)

    # Load source
    ext = Path(source).suffix.lower()
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

    if ext in video_extensions:
        click.echo("Extracting best frame from video...")
        frames = frame_extractor.extract_frames(source, num_frames=1, method="smart")
        if not frames:
            click.echo("Error: Could not extract frames from video", err=True)
            return

        frame_cv, score = frames[0]
        base_image = Image.fromarray(cv2.cvtColor(frame_cv, cv2.COLOR_BGR2RGB))
        click.echo(f"Selected frame at {score.timestamp:.1f}s (score: {score.composite_score:.2f})")
    else:
        base_image = Image.open(source).convert("RGB")

    # Detect faces
    faces = face_detector.detect_faces_pil(base_image)
    click.echo(f"Detected {len(faces)} face(s)")

    # Load brand template
    brand_template = None
    if brand:
        brand_template = BrandTemplate.from_yaml(brand)
        click.echo(f"Using brand template: {brand_template.name}")

    # Process for each platform
    os.makedirs(output, exist_ok=True)

    for plat in platform:
        try:
            spec = config.get_spec(plat)
            click.echo(f"\nProcessing for {spec.name} ({spec.width}x{spec.height})...")

            platform_dir = os.path.join(output, plat)
            os.makedirs(platform_dir, exist_ok=True)

            # Smart crop
            cv_image = cv2.cvtColor(np.array(base_image), cv2.COLOR_RGB2BGR)
            cropped = face_detector.apply_smart_crop(cv_image, spec.dimensions, faces)
            platform_image = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))

            if variants:
                # Generate variants
                click.echo(f"Generating {num_variants} variants...")
                if brand_template:
                    generated = variant_generator.generate_brand_variants(
                        platform_image, title, subtitle, brand_template, num_variants
                    )
                else:
                    generated = variant_generator.generate_systematic_variants(
                        platform_image, title, subtitle
                    )

                paths = variant_generator.save_variants(generated, platform_dir)
                click.echo(f"Saved {len(paths)} variants to {platform_dir}")
            else:
                # Single thumbnail
                thumbnail = text_overlay.add_title_subtitle(
                    platform_image, title, subtitle,
                    position="bottom_left"
                )

                if brand_template and brand_template.logo_path:
                    if os.path.exists(brand_template.logo_path):
                        thumbnail = text_overlay.add_logo(
                            thumbnail,
                            brand_template.logo_path,
                            position=brand_template.logo_position,
                            scale=brand_template.logo_scale
                        )

                output_path = os.path.join(platform_dir, "thumbnail.png")
                thumbnail.save(output_path)
                click.echo(f"Saved: {output_path}")

        except ValueError as e:
            click.echo(f"Error for platform {plat}: {e}", err=True)

    click.echo("\nDone!")


@cli.command()
@click.argument('input_dir', type=click.Path(exists=True))
@click.argument('output_dir', type=click.Path())
@click.option('--platform', '-p', multiple=True, default=['youtube'],
              help='Target platform(s)')
@click.option('--title-template', '-t',
              help='Title template (use {filename} for source filename)')
@click.option('--brand', '-b', type=click.Path(exists=True),
              help='Brand template YAML')
@click.option('--variants', '-v', is_flag=True, help='Generate variants')
@click.option('--workers', '-w', default=4, help='Number of parallel workers')
@click.option('--report', '-r', type=click.Path(), help='Output report path')
def bulk(input_dir, output_dir, platform, title_template, brand, variants, workers, report):
    """Bulk process a directory of videos/images.

    INPUT_DIR: Directory containing source files
    OUTPUT_DIR: Output directory for thumbnails
    """
    click.echo(f"Bulk processing: {input_dir}")

    processor = BulkProcessor(max_workers=workers)

    # Estimate time
    estimate = processor.estimate_processing_time(
        input_dir, list(platform), variants
    )
    click.echo(f"Found {estimate['total_items']} items")
    click.echo(f"Estimated time: {estimate['estimated_minutes']:.1f} minutes")

    if not click.confirm("Continue?"):
        return

    # Load brand if specified
    brand_template = None
    if brand:
        brand_template = BrandTemplate.from_yaml(brand)

    # Process
    results = processor.process_directory(
        input_dir,
        output_dir,
        list(platform),
        title_template,
        brand_template,
        variants
    )

    # Summary
    successful = sum(1 for r in results if r.success)
    failed = sum(1 for r in results if not r.success)

    click.echo(f"\nCompleted: {successful} successful, {failed} failed")

    if failed > 0:
        click.echo("\nFailed items:")
        for r in results:
            if not r.success:
                click.echo(f"  - {r.source}: {r.error}")

    # Generate report
    if report:
        processor.generate_report(results, report)
        click.echo(f"Report saved to: {report}")


@cli.command()
@click.argument('video_path', type=click.Path(exists=True))
@click.argument('output_dir', type=click.Path())
@click.option('--num-frames', '-n', default=10, help='Number of frames to extract')
@click.option('--method', '-m', default='smart',
              type=click.Choice(['smart', 'uniform', 'scene_change']))
def extract_frames(video_path, output_dir, num_frames, method):
    """Extract best frames from a video.

    VIDEO_PATH: Path to video file
    OUTPUT_DIR: Directory to save extracted frames
    """
    click.echo(f"Extracting {num_frames} frames from: {video_path}")

    extractor = FrameExtractor()

    # Get video info
    info = extractor.get_video_info(video_path)
    click.echo(f"Video: {info['width']}x{info['height']}, {info['duration']:.1f}s")

    # Extract frames
    frames = extractor.extract_frames(video_path, num_frames, method)

    # Save
    paths = extractor.save_frames(frames, output_dir)
    click.echo(f"\nSaved {len(paths)} frames to {output_dir}")

    # Show scores
    click.echo("\nFrame scores:")
    for frame, score in frames:
        click.echo(f"  {score.timestamp:.1f}s: {score.composite_score:.3f} "
                  f"(sharp={score.sharpness:.0f}, faces={score.face_count})")


@cli.command()
def list_platforms():
    """List all available platforms and their specifications."""
    config = PlatformConfig()

    click.echo("Available platforms:\n")
    for name, spec in PLATFORM_SPECS.items():
        click.echo(f"  {name}:")
        click.echo(f"    Dimensions: {spec.width}x{spec.height}")
        click.echo(f"    Aspect ratio: {spec.aspect_ratio}")
        click.echo(f"    Max file size: {spec.max_file_size_kb}KB")
        click.echo()


@cli.command()
def list_templates():
    """List available brand templates."""
    click.echo("Default brand templates:\n")

    for name, template in DEFAULT_TEMPLATES.items():
        click.echo(f"  {name}:")
        click.echo(f"    Primary: {template.colors.primary}")
        click.echo(f"    Secondary: {template.colors.secondary}")
        click.echo(f"    Text: {template.colors.text_primary}")
        click.echo()


@cli.command()
@click.argument('output_path', type=click.Path())
@click.option('--name', '-n', required=True, help='Template name')
@click.option('--primary', default='#2563EB', help='Primary color')
@click.option('--secondary', default='#1E40AF', help='Secondary color')
@click.option('--accent', default='#F59E0B', help='Accent color')
@click.option('--text-primary', default='#FFFFFF', help='Primary text color')
@click.option('--text-secondary', default='#E5E7EB', help='Secondary text color')
@click.option('--background', default='#111827', help='Background color')
@click.option('--logo', type=click.Path(exists=True), help='Logo file path')
def create_template(output_path, name, primary, secondary, accent,
                    text_primary, text_secondary, background, logo):
    """Create a new brand template.

    OUTPUT_PATH: Path to save the YAML template
    """
    from .config import ColorScheme

    colors = ColorScheme(
        primary=primary,
        secondary=secondary,
        accent=accent,
        text_primary=text_primary,
        text_secondary=text_secondary,
        background=background
    )

    template = BrandTemplate(
        name=name,
        colors=colors,
        fonts={},
        logo_path=logo
    )

    template.to_yaml(output_path)
    click.echo(f"Template saved to: {output_path}")


@cli.command()
@click.argument('image_path', type=click.Path(exists=True))
@click.option('--prompt', '-p', required=True, help='Enhancement prompt')
@click.option('--output', '-o', type=click.Path(), help='Output path')
def ai_enhance(image_path, prompt, output):
    """Enhance an image using AI (requires OPENAI_API_KEY).

    IMAGE_PATH: Path to image file
    """
    if not os.getenv('OPENAI_API_KEY'):
        click.echo("Error: OPENAI_API_KEY environment variable not set", err=True)
        return

    enhancer = AIEnhancer()

    status = enhancer.check_api_status()
    if not status['openai_available']:
        click.echo("Error: OpenAI API not available", err=True)
        return

    click.echo(f"Enhancing image with prompt: {prompt}")

    image = Image.open(image_path)
    result = enhancer.enhance_with_dalle(image, prompt)

    if output:
        result.save(output)
        click.echo(f"Saved to: {output}")
    else:
        output_path = str(Path(image_path).stem) + "_enhanced.png"
        result.save(output_path)
        click.echo(f"Saved to: {output_path}")


@cli.command()
@click.argument('image_path', type=click.Path(exists=True))
@click.argument('text', type=str)
@click.option('--output', '-o', type=click.Path(), help='Output path')
@click.option('--position', default='bottom_left',
              type=click.Choice(['top_left', 'top_right', 'bottom_left', 'bottom_right', 'center']))
@click.option('--font-size', type=int, help='Font size (auto if not set)')
@click.option('--color', default='#FFFFFF', help='Text color')
@click.option('--gradient/--no-gradient', default=True, help='Add gradient overlay')
def add_text(image_path, text, output, position, font_size, color, gradient):
    """Add text overlay to an image.

    IMAGE_PATH: Path to image file
    TEXT: Text to add
    """
    overlay = TextOverlay()
    image = Image.open(image_path).convert("RGB")

    if gradient:
        direction = "bottom" if "bottom" in position else "top"
        image = overlay.add_gradient_overlay(image, direction)

    result = overlay.add_text(
        image, text,
        position=position,
        font_size=font_size,
        color=color
    )

    if output:
        result.save(output)
        click.echo(f"Saved to: {output}")
    else:
        output_path = str(Path(image_path).stem) + "_text.png"
        result.save(output_path)
        click.echo(f"Saved to: {output_path}")


@cli.command()
@click.argument('image_path', type=click.Path(exists=True))
@click.option('--platform', '-p', default='youtube', help='Target platform')
@click.option('--output', '-o', type=click.Path(), help='Output path')
def smart_crop(image_path, platform, output):
    """Apply smart crop with face detection.

    IMAGE_PATH: Path to image file
    """
    config = PlatformConfig()
    detector = FaceDetector()

    spec = config.get_spec(platform)
    click.echo(f"Cropping for {spec.name}: {spec.width}x{spec.height}")

    image = Image.open(image_path)
    cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    # Detect faces
    faces = detector.detect_faces(cv_image)
    click.echo(f"Detected {len(faces)} face(s)")

    # Smart crop
    cropped = detector.apply_smart_crop(cv_image, spec.dimensions, faces)
    result = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))

    if output:
        result.save(output)
        click.echo(f"Saved to: {output}")
    else:
        output_path = str(Path(image_path).stem) + f"_{platform}.png"
        result.save(output_path)
        click.echo(f"Saved to: {output_path}")


def main():
    """Main entry point."""
    cli()


if __name__ == '__main__':
    main()
