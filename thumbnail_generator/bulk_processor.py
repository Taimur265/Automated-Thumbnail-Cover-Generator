"""
Bulk processing pipeline for generating thumbnails at scale.
"""

import os
import json
import csv
from typing import List, Dict, Optional, Callable
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from datetime import datetime
from tqdm import tqdm
from PIL import Image
import cv2

from .config import PlatformConfig, BrandTemplate, PLATFORM_SPECS
from .frame_extractor import FrameExtractor
from .face_detector import FaceDetector
from .text_overlay import TextOverlay
from .variant_generator import VariantGenerator


@dataclass
class BulkJob:
    """Configuration for a bulk thumbnail generation job."""
    job_id: str
    input_source: str  # file path or directory
    output_dir: str
    platforms: List[str]
    title: Optional[str] = None
    subtitle: Optional[str] = None
    brand_template: Optional[str] = None
    generate_variants: bool = False
    num_variants: int = 5
    metadata: Dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class ProcessingResult:
    """Result of processing a single item."""
    source: str
    success: bool
    output_files: List[str]
    error: Optional[str] = None
    processing_time: float = 0.0
    metadata: Dict = None


class BulkProcessor:
    """
    Process multiple videos/images to generate thumbnails at scale.

    Features:
    - Batch processing of videos and images
    - Multi-platform output
    - Progress tracking
    - Error handling and retry
    - Report generation
    """

    def __init__(self,
                 max_workers: int = 4,
                 platform_config: Optional[PlatformConfig] = None):
        """
        Initialize bulk processor.

        Args:
            max_workers: Maximum concurrent processing threads
            platform_config: Platform configuration
        """
        self.max_workers = max_workers
        self.platform_config = platform_config or PlatformConfig()

        # Initialize processing components
        self.frame_extractor = FrameExtractor()
        self.face_detector = FaceDetector()
        self.text_overlay = TextOverlay()
        self.variant_generator = VariantGenerator(self.text_overlay)

    def process_directory(self,
                          input_dir: str,
                          output_dir: str,
                          platforms: List[str],
                          title_template: Optional[str] = None,
                          brand: Optional[BrandTemplate] = None,
                          generate_variants: bool = False,
                          progress_callback: Optional[Callable] = None) -> List[ProcessingResult]:
        """
        Process all videos/images in a directory.

        Args:
            input_dir: Input directory
            output_dir: Output directory
            platforms: Target platforms
            title_template: Template for titles (can use {filename})
            brand: Brand template to apply
            generate_variants: Generate A/B test variants
            progress_callback: Callback for progress updates

        Returns:
            List of ProcessingResult objects
        """
        # Find all processable files
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
        image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
        all_extensions = video_extensions | image_extensions

        input_path = Path(input_dir)
        files = [
            f for f in input_path.rglob('*')
            if f.suffix.lower() in all_extensions
        ]

        if not files:
            return []

        results = []
        total = len(files)

        # Process files
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {}

            for file_path in files:
                # Generate title from template
                if title_template:
                    title = title_template.format(
                        filename=file_path.stem,
                        parent=file_path.parent.name
                    )
                else:
                    title = file_path.stem.replace('_', ' ').replace('-', ' ').title()

                # Create output subdirectory
                rel_path = file_path.relative_to(input_path)
                item_output_dir = Path(output_dir) / rel_path.parent / file_path.stem

                future = executor.submit(
                    self._process_single,
                    str(file_path),
                    str(item_output_dir),
                    platforms,
                    title,
                    None,  # subtitle
                    brand,
                    generate_variants
                )
                futures[future] = file_path

            # Collect results with progress
            completed = 0
            for future in tqdm(as_completed(futures), total=total, desc="Processing"):
                file_path = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    results.append(ProcessingResult(
                        source=str(file_path),
                        success=False,
                        output_files=[],
                        error=str(e)
                    ))

                completed += 1
                if progress_callback:
                    progress_callback(completed, total, str(file_path))

        return results

    def process_batch(self,
                      jobs: List[BulkJob],
                      progress_callback: Optional[Callable] = None) -> Dict[str, List[ProcessingResult]]:
        """
        Process a batch of jobs.

        Args:
            jobs: List of BulkJob configurations
            progress_callback: Progress callback

        Returns:
            Dict mapping job_id to results
        """
        all_results = {}

        for job in jobs:
            results = self._process_job(job, progress_callback)
            all_results[job.job_id] = results

        return all_results

    def process_from_csv(self,
                         csv_path: str,
                         output_dir: str,
                         platforms: List[str]) -> List[ProcessingResult]:
        """
        Process items from a CSV file.

        CSV format: source_path, title, subtitle (optional)

        Args:
            csv_path: Path to CSV file
            output_dir: Output directory
            platforms: Target platforms

        Returns:
            List of ProcessingResult objects
        """
        results = []

        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)

            for row in reader:
                source = row.get('source_path', row.get('source', ''))
                title = row.get('title', Path(source).stem)
                subtitle = row.get('subtitle', None)

                result = self._process_single(
                    source,
                    os.path.join(output_dir, Path(source).stem),
                    platforms,
                    title,
                    subtitle
                )
                results.append(result)

        return results

    def _process_job(self,
                     job: BulkJob,
                     progress_callback: Optional[Callable] = None) -> List[ProcessingResult]:
        """Process a single bulk job."""
        # Load brand template if specified
        brand = None
        if job.brand_template:
            if os.path.exists(job.brand_template):
                brand = BrandTemplate.from_yaml(job.brand_template)

        # Check if input is directory or file
        if os.path.isdir(job.input_source):
            return self.process_directory(
                job.input_source,
                job.output_dir,
                job.platforms,
                job.title,
                brand,
                job.generate_variants,
                progress_callback
            )
        else:
            # Single file
            result = self._process_single(
                job.input_source,
                job.output_dir,
                job.platforms,
                job.title,
                job.subtitle,
                brand,
                job.generate_variants
            )
            return [result]

    def _process_single(self,
                        source_path: str,
                        output_dir: str,
                        platforms: List[str],
                        title: str,
                        subtitle: Optional[str] = None,
                        brand: Optional[BrandTemplate] = None,
                        generate_variants: bool = False) -> ProcessingResult:
        """Process a single video or image."""
        start_time = datetime.now()
        output_files = []

        try:
            os.makedirs(output_dir, exist_ok=True)

            # Determine source type
            ext = Path(source_path).suffix.lower()
            video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

            if ext in video_extensions:
                # Extract best frame from video
                frames = self.frame_extractor.extract_frames(
                    source_path, num_frames=1, method="smart"
                )
                if not frames:
                    raise ValueError("Could not extract frames from video")

                frame_cv, score = frames[0]
                # Convert to PIL
                base_image = Image.fromarray(
                    cv2.cvtColor(frame_cv, cv2.COLOR_BGR2RGB)
                )
            else:
                # Load image directly
                base_image = Image.open(source_path).convert("RGB")

            # Detect faces for smart cropping
            faces = self.face_detector.detect_faces_pil(base_image)

            # Process for each platform
            for platform in platforms:
                spec = self.platform_config.get_spec(platform)
                platform_dir = os.path.join(output_dir, platform)
                os.makedirs(platform_dir, exist_ok=True)

                # Smart crop for platform
                cv_image = cv2.cvtColor(
                    np.array(base_image),
                    cv2.COLOR_RGB2BGR
                )
                cropped = self.face_detector.apply_smart_crop(
                    cv_image, spec.dimensions, faces
                )
                platform_image = Image.fromarray(
                    cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
                )

                if generate_variants:
                    # Generate variants
                    if brand:
                        variants = self.variant_generator.generate_brand_variants(
                            platform_image, title, subtitle, brand
                        )
                    else:
                        variants = self.variant_generator.generate_systematic_variants(
                            platform_image, title, subtitle
                        )

                    # Save variants
                    paths = self.variant_generator.save_variants(
                        variants, platform_dir
                    )
                    output_files.extend(paths)
                else:
                    # Generate single thumbnail
                    thumbnail = self.text_overlay.add_title_subtitle(
                        platform_image, title, subtitle
                    )

                    # Add logo if brand specified
                    if brand and brand.logo_path and os.path.exists(brand.logo_path):
                        thumbnail = self.text_overlay.add_logo(
                            thumbnail,
                            brand.logo_path,
                            position=brand.logo_position,
                            scale=brand.logo_scale
                        )

                    # Save
                    output_path = os.path.join(platform_dir, "thumbnail.png")
                    thumbnail.save(output_path)
                    output_files.append(output_path)

            processing_time = (datetime.now() - start_time).total_seconds()

            return ProcessingResult(
                source=source_path,
                success=True,
                output_files=output_files,
                processing_time=processing_time,
                metadata={
                    "title": title,
                    "subtitle": subtitle,
                    "platforms": platforms,
                    "face_count": len(faces)
                }
            )

        except Exception as e:
            processing_time = (datetime.now() - start_time).total_seconds()
            return ProcessingResult(
                source=source_path,
                success=False,
                output_files=output_files,
                error=str(e),
                processing_time=processing_time
            )

    def generate_report(self,
                        results: List[ProcessingResult],
                        output_path: str,
                        format: str = "json"):
        """
        Generate processing report.

        Args:
            results: Processing results
            output_path: Report output path
            format: Report format ('json' or 'csv')
        """
        if format == "json":
            report = {
                "generated_at": datetime.now().isoformat(),
                "total_items": len(results),
                "successful": sum(1 for r in results if r.success),
                "failed": sum(1 for r in results if not r.success),
                "total_time": sum(r.processing_time for r in results),
                "results": [
                    {
                        "source": r.source,
                        "success": r.success,
                        "output_files": r.output_files,
                        "error": r.error,
                        "processing_time": r.processing_time,
                        "metadata": r.metadata
                    }
                    for r in results
                ]
            }

            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)

        elif format == "csv":
            with open(output_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "source", "success", "output_count",
                    "error", "processing_time"
                ])
                for r in results:
                    writer.writerow([
                        r.source,
                        r.success,
                        len(r.output_files),
                        r.error or "",
                        f"{r.processing_time:.2f}"
                    ])

    def estimate_processing_time(self,
                                 input_dir: str,
                                 platforms: List[str],
                                 generate_variants: bool = False) -> Dict:
        """
        Estimate processing time for a directory.

        Returns estimate based on file count and type.
        """
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
        image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

        input_path = Path(input_dir)

        video_count = sum(
            1 for f in input_path.rglob('*')
            if f.suffix.lower() in video_extensions
        )
        image_count = sum(
            1 for f in input_path.rglob('*')
            if f.suffix.lower() in image_extensions
        )

        # Rough estimates (seconds per item)
        video_time = 5.0  # Video frame extraction + processing
        image_time = 1.0  # Direct processing
        variant_multiplier = 3.0 if generate_variants else 1.0
        platform_multiplier = len(platforms)

        total_time = (
            (video_count * video_time + image_count * image_time) *
            variant_multiplier * platform_multiplier
        )

        # Account for parallelization
        parallel_time = total_time / self.max_workers

        return {
            "video_count": video_count,
            "image_count": image_count,
            "total_items": video_count + image_count,
            "platforms": len(platforms),
            "generate_variants": generate_variants,
            "estimated_seconds": parallel_time,
            "estimated_minutes": parallel_time / 60,
            "estimated_output_files": (
                (video_count + image_count) *
                len(platforms) *
                (8 if generate_variants else 1)
            )
        }


# Import numpy for array operations
import numpy as np
