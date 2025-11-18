"""
Setup configuration for Automated Thumbnail & Cover Generator.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text() if readme_path.exists() else ""

setup(
    name="thumbnail-generator",
    version="1.0.0",
    author="Thumbnail Generator Team",
    author_email="team@thumbnailgenerator.dev",
    description="Generate platform-optimized thumbnails with AI-powered enhancements",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/example/thumbnail-generator",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: End Users/Desktop",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Multimedia :: Graphics",
        "Topic :: Multimedia :: Video",
    ],
    python_requires=">=3.8",
    install_requires=[
        "pillow>=10.0.0",
        "opencv-python>=4.8.0",
        "numpy>=1.24.0",
        "click>=8.1.0",
        "pyyaml>=6.0.0",
        "tqdm>=4.65.0",
        "requests>=2.31.0",
    ],
    extras_require={
        "full": [
            "face-recognition>=1.3.0",
            "moviepy>=1.0.3",
            "openai>=1.0.0",
        ],
        "ai": [
            "openai>=1.0.0",
            "diffusers>=0.21.0",
            "torch>=2.0.0",
            "transformers>=4.30.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "thumbnail-gen=thumbnail_generator.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "thumbnail_generator": [
            "templates/*.yaml",
            "assets/fonts/*.ttf",
        ],
    },
)
