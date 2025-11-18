"""
AI enhancement module using DALL-E or Stable Diffusion for image improvements.
"""

import os
import base64
import requests
from typing import Optional, Dict, List
from PIL import Image
from io import BytesIO
import json


class AIEnhancer:
    """
    Enhance thumbnails using AI image generation/editing APIs.

    Supports:
    - OpenAI DALL-E for image editing and variations
    - Stable Diffusion for local generation (optional)
    """

    def __init__(self,
                 openai_api_key: Optional[str] = None,
                 use_local_sd: bool = False):
        """
        Initialize AI enhancer.

        Args:
            openai_api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            use_local_sd: Use local Stable Diffusion model
        """
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.use_local_sd = use_local_sd

        # Initialize Stable Diffusion if requested
        self.sd_pipe = None
        if use_local_sd:
            self._init_stable_diffusion()

    def _init_stable_diffusion(self):
        """Initialize local Stable Diffusion pipeline."""
        try:
            from diffusers import StableDiffusionImg2ImgPipeline
            import torch

            model_id = "runwayml/stable-diffusion-v1-5"

            self.sd_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )

            if torch.cuda.is_available():
                self.sd_pipe = self.sd_pipe.to("cuda")

        except ImportError:
            print("Warning: diffusers/torch not installed. Local SD not available.")
            self.use_local_sd = False

    def enhance_with_dalle(self,
                           image: Image.Image,
                           prompt: str,
                           size: str = "1024x1024") -> Image.Image:
        """
        Enhance image using DALL-E image editing.

        Args:
            image: Input image
            prompt: Enhancement prompt
            size: Output size

        Returns:
            Enhanced image
        """
        if not self.openai_api_key:
            raise ValueError("OpenAI API key not set")

        # Convert image to PNG bytes
        img_byte_arr = BytesIO()
        image.convert("RGBA").save(img_byte_arr, format='PNG')
        img_byte_arr.seek(0)

        # Call DALL-E API
        headers = {
            "Authorization": f"Bearer {self.openai_api_key}"
        }

        response = requests.post(
            "https://api.openai.com/v1/images/edits",
            headers=headers,
            files={
                "image": ("image.png", img_byte_arr, "image/png")
            },
            data={
                "prompt": prompt,
                "n": 1,
                "size": size
            }
        )

        if response.status_code != 200:
            raise Exception(f"DALL-E API error: {response.text}")

        result = response.json()
        image_url = result["data"][0]["url"]

        # Download result
        img_response = requests.get(image_url)
        return Image.open(BytesIO(img_response.content))

    def generate_background(self,
                            prompt: str,
                            size: tuple = (1280, 720),
                            style: str = "photorealistic") -> Image.Image:
        """
        Generate a background image using AI.

        Args:
            prompt: Description of background
            size: Output size (width, height)
            style: Style modifier

        Returns:
            Generated background image
        """
        full_prompt = f"{prompt}, {style}, high quality, detailed"

        if self.use_local_sd and self.sd_pipe:
            return self._generate_sd(full_prompt, size)
        elif self.openai_api_key:
            return self._generate_dalle(full_prompt, size)
        else:
            raise ValueError("No AI backend available")

    def _generate_dalle(self, prompt: str, size: tuple) -> Image.Image:
        """Generate image with DALL-E."""
        # Map size to DALL-E supported sizes
        if size[0] == size[1]:
            dalle_size = "1024x1024"
        elif size[0] > size[1]:
            dalle_size = "1792x1024"
        else:
            dalle_size = "1024x1792"

        headers = {
            "Authorization": f"Bearer {self.openai_api_key}",
            "Content-Type": "application/json"
        }

        response = requests.post(
            "https://api.openai.com/v1/images/generations",
            headers=headers,
            json={
                "model": "dall-e-3",
                "prompt": prompt,
                "n": 1,
                "size": dalle_size,
                "quality": "standard"
            }
        )

        if response.status_code != 200:
            raise Exception(f"DALL-E API error: {response.text}")

        result = response.json()
        image_url = result["data"][0]["url"]

        # Download and resize
        img_response = requests.get(image_url)
        img = Image.open(BytesIO(img_response.content))

        # Resize to exact dimensions
        return img.resize(size, Image.Resampling.LANCZOS)

    def _generate_sd(self, prompt: str, size: tuple) -> Image.Image:
        """Generate image with local Stable Diffusion."""
        if not self.sd_pipe:
            raise ValueError("Stable Diffusion not initialized")

        # Create initial noise image
        init_image = Image.new("RGB", (512, 512), (128, 128, 128))

        result = self.sd_pipe(
            prompt=prompt,
            image=init_image,
            strength=0.95,
            guidance_scale=7.5
        ).images[0]

        return result.resize(size, Image.Resampling.LANCZOS)

    def create_variations(self,
                          image: Image.Image,
                          num_variations: int = 4) -> List[Image.Image]:
        """
        Create AI-powered variations of an image.

        Args:
            image: Input image
            num_variations: Number of variations

        Returns:
            List of variation images
        """
        if not self.openai_api_key:
            raise ValueError("OpenAI API key not set")

        # Convert and resize image
        img = image.copy()
        img = img.resize((1024, 1024), Image.Resampling.LANCZOS)

        img_byte_arr = BytesIO()
        img.convert("RGBA").save(img_byte_arr, format='PNG')
        img_byte_arr.seek(0)

        headers = {
            "Authorization": f"Bearer {self.openai_api_key}"
        }

        response = requests.post(
            "https://api.openai.com/v1/images/variations",
            headers=headers,
            files={
                "image": ("image.png", img_byte_arr, "image/png")
            },
            data={
                "n": num_variations,
                "size": "1024x1024"
            }
        )

        if response.status_code != 200:
            raise Exception(f"DALL-E API error: {response.text}")

        result = response.json()
        variations = []

        for item in result["data"]:
            img_response = requests.get(item["url"])
            var_img = Image.open(BytesIO(img_response.content))
            variations.append(var_img)

        return variations

    def upscale_image(self,
                      image: Image.Image,
                      scale: int = 2) -> Image.Image:
        """
        Upscale image using AI (if available) or high-quality resize.

        Args:
            image: Input image
            scale: Scale factor

        Returns:
            Upscaled image
        """
        new_size = (image.width * scale, image.height * scale)

        # Use high-quality Lanczos resampling
        # In production, could integrate Real-ESRGAN or similar
        return image.resize(new_size, Image.Resampling.LANCZOS)

    def enhance_colors(self,
                       image: Image.Image,
                       style: str = "vibrant") -> Image.Image:
        """
        Enhance image colors using AI suggestions.

        Args:
            image: Input image
            style: Color style - 'vibrant', 'cinematic', 'natural', 'warm', 'cool'

        Returns:
            Color-enhanced image
        """
        from PIL import ImageEnhance

        img = image.copy()

        # Apply style-based enhancements
        if style == "vibrant":
            img = ImageEnhance.Color(img).enhance(1.3)
            img = ImageEnhance.Contrast(img).enhance(1.15)
        elif style == "cinematic":
            img = ImageEnhance.Contrast(img).enhance(1.2)
            img = ImageEnhance.Color(img).enhance(0.9)
            # Add slight blue tint to shadows (would need more complex processing)
        elif style == "warm":
            img = ImageEnhance.Color(img).enhance(1.1)
            # Warm filter would need color channel manipulation
        elif style == "cool":
            img = ImageEnhance.Color(img).enhance(1.1)
            # Cool filter would need color channel manipulation
        else:  # natural
            img = ImageEnhance.Color(img).enhance(1.05)
            img = ImageEnhance.Contrast(img).enhance(1.05)

        return img

    def remove_background(self,
                          image: Image.Image) -> Image.Image:
        """
        Remove background from image (placeholder for rembg integration).

        Args:
            image: Input image

        Returns:
            Image with transparent background
        """
        # This would integrate with rembg or similar
        # For now, return original
        try:
            from rembg import remove
            return remove(image)
        except ImportError:
            print("Warning: rembg not installed. Returning original image.")
            return image

    def generate_thumbnail_concept(self,
                                   topic: str,
                                   style: str = "youtube",
                                   elements: Optional[List[str]] = None) -> Dict:
        """
        Use AI to generate thumbnail concept suggestions.

        Args:
            topic: Video/content topic
            style: Platform style
            elements: Required visual elements

        Returns:
            Dict with concept suggestions
        """
        if not self.openai_api_key:
            return self._default_concept(topic, style)

        # Use GPT for concept generation
        headers = {
            "Authorization": f"Bearer {self.openai_api_key}",
            "Content-Type": "application/json"
        }

        element_str = ", ".join(elements) if elements else "relevant imagery"

        prompt = f"""Generate a thumbnail concept for a {style} video about: {topic}

Include:
1. Recommended text (max 6 words)
2. Color scheme suggestion
3. Visual elements to include: {element_str}
4. Composition advice
5. Emotion/mood to convey

Format as JSON with keys: title_text, subtitle_text, colors, visual_elements, composition, mood"""

        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json={
                "model": "gpt-4",
                "messages": [
                    {"role": "system", "content": "You are a thumbnail design expert."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.7
            }
        )

        if response.status_code != 200:
            return self._default_concept(topic, style)

        result = response.json()
        try:
            content = result["choices"][0]["message"]["content"]
            # Extract JSON from response
            start = content.find("{")
            end = content.rfind("}") + 1
            if start != -1 and end != 0:
                return json.loads(content[start:end])
        except (KeyError, json.JSONDecodeError):
            pass

        return self._default_concept(topic, style)

    def _default_concept(self, topic: str, style: str) -> Dict:
        """Generate default concept without AI."""
        # Simple word extraction for title
        words = topic.split()[:4]
        title = " ".join(words).upper()

        return {
            "title_text": title,
            "subtitle_text": "",
            "colors": {
                "primary": "#FFFFFF",
                "background": "#1a1a1a",
                "accent": "#FF6B6B"
            },
            "visual_elements": ["relevant imagery", "clear focal point"],
            "composition": "Rule of thirds with text on left",
            "mood": "Engaging and professional"
        }

    def check_api_status(self) -> Dict:
        """Check status of AI APIs."""
        status = {
            "openai_available": False,
            "local_sd_available": self.use_local_sd and self.sd_pipe is not None
        }

        if self.openai_api_key:
            try:
                headers = {"Authorization": f"Bearer {self.openai_api_key}"}
                response = requests.get(
                    "https://api.openai.com/v1/models",
                    headers=headers,
                    timeout=5
                )
                status["openai_available"] = response.status_code == 200
            except Exception:
                pass

        return status
