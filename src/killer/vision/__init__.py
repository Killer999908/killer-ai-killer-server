"""Multi-Modal Vision — Image Analysis, Document Understanding, Visual QA.

Provides vision capabilities for agents:
- Image classification, detection, segmentation
- Document understanding (layout analysis, table extraction, form parsing)
- Visual Question Answering (VQA)
- OCR with layout preservation
- Chart/graph understanding
- Video frame analysis
- Support for local models (LLaVA, Moondream, BLIP) and cloud APIs
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

logger = logging.getLogger(__name__)


class VisionModelType(Enum):
    LLAVA = "llava"
    MOONDREAM = "moondream"
    BLIP = "blip"
    GPT4V = "gpt4v"
    CLAUDE_VISION = "claude_vision"
    GEMINI_VISION = "gemini_vision"
    CUSTOM = "custom"


@dataclass
class BoundingBox:
    """Bounding box with normalized coordinates (0-1)."""
    x: float
    y: float
    width: float
    height: float
    label: str = ""
    confidence: float = 1.0

    def to_pixels(self, img_width: int, img_height: int) -> Tuple[int, int, int, int]:
        return (
            int(self.x * img_width),
            int(self.y * img_height),
            int(self.width * img_width),
            int(self.height * img_height),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x": self.x, "y": self.y,
            "width": self.width, "height": self.height,
            "label": self.label, "confidence": self.confidence,
        }


@dataclass
class DetectionResult:
    """Object detection result."""
    boxes: List[BoundingBox]
    image_width: int
    image_height: int


@dataclass
class DocumentElement:
    """Document layout element."""
    type: str  # text, title, table, figure, list, header, footer
    bbox: BoundingBox
    content: str = ""
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentAnalysisResult:
    """Document understanding result."""
    elements: List[DocumentElement]
    full_text: str
    tables: List[Dict[str, Any]] = field(default_factory=list)
    key_value_pairs: Dict[str, str] = field(default_factory=dict)
    page_count: int = 1


@dataclass
class VQAResult:
    """Visual Question Answering result."""
    question: str
    answer: str
    confidence: float
    reasoning: str = ""


@dataclass
class ImageAnalysisResult:
    """General image analysis result."""
    description: str
    tags: List[str] = field(default_factory=list)
    objects: List[BoundingBox] = field(default_factory=list)
    colors: List[str] = field(default_factory=list)
    text_content: str = ""
    nsfw_score: float = 0.0


class VisionBackend(ABC):
    """Abstract vision model backend."""

    @abstractmethod
    async def analyze(self, image: "ImageInput", prompt: str = None) -> ImageAnalysisResult:
        pass

    @abstractmethod
    async def answer_question(self, image: "ImageInput", question: str) -> VQAResult:
        pass

    @abstractmethod
    async def detect_objects(self, image: "ImageInput", classes: List[str] = None) -> DetectionResult:
        pass

    @abstractmethod
    async def analyze_document(self, image: "ImageInput") -> DocumentAnalysisResult:
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        pass

    @property
    @abstractmethod
    def supports_vqa(self) -> bool:
        pass

    @property
    @abstractmethod
    def supports_detection(self) -> bool:
        pass

    @property
    @abstractmethod
    def supports_document(self) -> bool:
        pass


@dataclass
class ImageInput:
    """Image input for vision models."""
    data: bytes
    format: str = "PNG"
    width: int = 0
    height: int = 0

    @classmethod
    def from_path(cls, path: Union[str, Path]) -> "ImageInput":
        with open(path, 'rb') as f:
            data = f.read()
        ext = Path(path).suffix.lower().lstrip('.')
        if HAS_PIL:
            img = Image.open(io.BytesIO(data))
            return cls(data=data, format=ext.upper(), width=img.width, height=img.height)
        return cls(data=data, format=ext.upper())

    @classmethod
    def from_pil(cls, img: "Image.Image") -> "ImageInput":
        buf = io.BytesIO()
        fmt = img.format or "PNG"
        img.save(buf, format=fmt)
        return cls(data=buf.getvalue(), format=fmt, width=img.width, height=img.height)

    @classmethod
    def from_base64(cls, b64: str) -> "ImageInput":
        data = base64.b64decode(b64)
        if HAS_PIL:
            img = Image.open(io.BytesIO(data))
            return cls(data=data, format=(img.format or "PNG").upper(), width=img.width, height=img.height)
        return cls(data=data)

    def to_base64(self) -> str:
        return base64.b64encode(self.data).decode()

    def to_data_uri(self) -> str:
        return f"data:image/{self.format.lower()};base64,{self.to_base64()}"

    @property
    def pil_image(self) -> "Image.Image":
        if not HAS_PIL:
            raise RuntimeError("PIL not available")
        return Image.open(io.BytesIO(self.data))


class LLaVABackend(VisionBackend):
    """LLaVA (Local) via Ollama or llama.cpp."""

    def __init__(
        self,
        model: str = "llava:7b",
        endpoint: str = "http://localhost:11434",
        temperature: float = 0.2,
    ):
        self.model = model
        self.endpoint = endpoint
        self.temperature = temperature

    @property
    def model_name(self) -> str:
        return self.model

    @property
    def supports_vqa(self) -> bool:
        return True

    @property
    def supports_detection(self) -> bool:
        return False

    @property
    def supports_document(self) -> bool:
        return True

    async def _generate(self, prompt: str, image: ImageInput, **kwargs) -> str:
        if not HAS_REQUESTS:
            raise RuntimeError("requests not installed")

        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [image.to_base64()],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        payload.update(kwargs)

        async with asyncio.timeout(120):
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: requests.post(f"{self.endpoint}/api/generate", json=payload, timeout=120),
            )
        response.raise_for_status()
        return response.json().get("response", "")

    async def analyze(self, image: ImageInput, prompt: str = None) -> ImageAnalysisResult:
        prompt = prompt or "Describe this image in detail. List objects, colors, text, and any notable elements."
        response = await self._generate(prompt, image)

        # Parse structured response
        return ImageAnalysisResult(
            description=response,
            text_content=response,  # LLaVA includes text in description
        )

    async def answer_question(self, image: ImageInput, question: str) -> VQAResult:
        prompt = f"Answer this question about the image: {question}"
        response = await self._generate(prompt, image)
        return VQAResult(question=question, answer=response, confidence=0.8)

    async def detect_objects(self, image: ImageInput, classes: List[str] = None) -> DetectionResult:
        prompt = "List all objects in this image with their approximate locations (top-left, top-right, bottom-left, bottom-right, center)."
        if classes:
            prompt += f" Focus on these classes: {', '.join(classes)}"
        response = await self._generate(prompt, image)

        # LLaVA doesn't return structured boxes, return empty
        return DetectionResult(boxes=[], image_width=image.width, image_height=image.height)

    async def analyze_document(self, image: ImageInput) -> DocumentAnalysisResult:
        prompt = """Analyze this document image. Extract:
1. Full text content
2. Document structure (headings, paragraphs, lists)
3. Any tables (describe rows/columns)
4. Key-value pairs (forms)
5. Figures/charts description"""
        response = await self._generate(prompt, image)

        return DocumentAnalysisResult(
            elements=[],
            full_text=response,
            tables=[],
            key_value_pairs={},
        )


class MoondreamBackend(VisionBackend):
    """Moondream (small, fast vision model) via Ollama."""

    def __init__(
        self,
        model: str = "moondream:latest",
        endpoint: str = "http://localhost:11434",
        temperature: float = 0.2,
    ):
        self.model = model
        self.endpoint = endpoint
        self.temperature = temperature

    @property
    def model_name(self) -> str:
        return self.model

    @property
    def supports_vqa(self) -> bool:
        return True

    @property
    def supports_detection(self) -> bool:
        return True  # Moondream has detect capability

    @property
    def supports_document(self) -> bool:
        return True

    async def _generate(self, prompt: str, image: ImageInput, **kwargs) -> str:
        if not HAS_REQUESTS:
            raise RuntimeError("requests not installed")

        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [image.to_base64()],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        payload.update(kwargs)

        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: requests.post(f"{self.endpoint}/api/generate", json=payload, timeout=120),
        )
        response.raise_for_status()
        return response.json().get("response", "")

    async def analyze(self, image: ImageInput, prompt: str = None) -> ImageAnalysisResult:
        prompt = prompt or "Describe this image concisely."
        response = await self._generate(prompt, image)
        return ImageAnalysisResult(description=response)

    async def answer_question(self, image: ImageInput, question: str) -> VQAResult:
        prompt = f"Question: {question}\nAnswer:"
        response = await self._generate(prompt, image)
        return VQAResult(question=question, answer=response, confidence=0.85)

    async def detect_objects(self, image: ImageInput, classes: List[str] = None) -> DetectionResult:
        prompt = "Detect objects in this image. For each object, provide: label, x, y, width, height (normalized 0-1)."
        if classes:
            prompt += f" Look for: {', '.join(classes)}"
        response = await self._generate(prompt, image)

        boxes = []
        # Try to parse structured output
        for line in response.split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 5:
                try:
                    boxes.append(BoundingBox(
                        x=float(parts[1]), y=float(parts[2]),
                        width=float(parts[3]), height=float(parts[4]),
                        label=parts[0],
                    ))
                except ValueError:
                    pass

        return DetectionResult(boxes=boxes, image_width=image.width, image_height=image.height)

    async def analyze_document(self, image: ImageInput) -> DocumentAnalysisResult:
        prompt = "Extract all text from this document. Preserve structure."
        response = await self._generate(prompt, image)
        return DocumentAnalysisResult(
            elements=[],
            full_text=response,
            tables=[],
            key_value_pairs={},
        )


class CloudVisionBackend(VisionBackend):
    """Cloud vision APIs (GPT-4V, Claude, Gemini)."""

    def __init__(
        self,
        provider: str,
        api_key: str,
        model: str = None,
    ):
        self.provider = provider.lower()
        self.api_key = api_key
        self.model = model or self._default_model()

    def _default_model(self) -> str:
        defaults = {
            "openai": "gpt-4o",
            "anthropic": "claude-3-5-sonnet-20241022",
            "google": "gemini-1.5-pro",
        }
        return defaults.get(self.provider, "gpt-4o")

    @property
    def model_name(self) -> str:
        return f"{self.provider}:{self.model}"

    @property
    def supports_vqa(self) -> bool:
        return True

    @property
    def supports_detection(self) -> bool:
        return self.provider in ["openai", "google"]

    @property
    def supports_document(self) -> bool:
        return True

    async def _call_openai(self, messages: List[Dict]) -> str:
        if not HAS_REQUESTS:
            raise RuntimeError("requests not installed")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 2048,
            "temperature": 0.2,
        }

        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=120,
            ),
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    async def _call_anthropic(self, messages: List[Dict]) -> str:
        if not HAS_REQUESTS:
            raise RuntimeError("requests not installed")

        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }

        # Convert to Anthropic format
        system = ""
        user_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            else:
                user_messages.append(msg)

        payload = {
            "model": self.model,
            "system": system,
            "messages": user_messages,
            "max_tokens": 2048,
            "temperature": 0.2,
        }

        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: requests.post(
                "https://api.anthropic.com/v1/messages",
                headers=headers,
                json=payload,
                timeout=120,
            ),
        )
        response.raise_for_status()
        return response.json()["content"][0]["text"]

    async def _call_google(self, messages: List[Dict]) -> str:
        if not HAS_REQUESTS:
            raise RuntimeError("requests not installed")

        # Convert to Gemini format
        prompt_parts = []
        for msg in messages:
            if msg["role"] == "user":
                content = msg["content"]
                if isinstance(content, list):
                    for part in content:
                        if part["type"] == "text":
                            prompt_parts.append({"text": part["text"]})
                        elif part["type"] == "image_url":
                            prompt_parts.append({
                                "inline_data": {
                                    "mime_type": "image/png",
                                    "data": part["image_url"]["url"].split(",")[1]
                                }
                            })
                else:
                    prompt_parts.append({"text": content})

        payload = {
            "contents": [{"parts": prompt_parts}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 2048,
            },
        }

        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}",
                json=payload,
                timeout=120,
            ),
        )
        response.raise_for_status()
        return response.json()["candidates"][0]["content"]["parts"][0]["text"]

    async def _generate(self, prompt: str, image: ImageInput, system: str = None) -> str:
        image_uri = image.to_data_uri()

        if self.provider == "openai":
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_uri}},
                ],
            })
            return await self._call_openai(messages)

        elif self.provider == "anthropic":
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image.to_base64()}},
                    {"type": "text", "text": prompt},
                ],
            })
            return await self._call_anthropic(messages)

        elif self.provider == "google":
            messages = []
            if system:
                messages.append({"role": "user", "content": system})
                messages.append({"role": "model", "content": "Understood."})
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_uri}},
                ],
            })
            return await self._call_google(messages)

        raise ValueError(f"Unknown provider: {self.provider}")

    async def analyze(self, image: ImageInput, prompt: str = None) -> ImageAnalysisResult:
        prompt = prompt or "Analyze this image in detail."
        response = await self._generate(prompt, image)
        return ImageAnalysisResult(description=response)

    async def answer_question(self, image: ImageInput, question: str) -> VQAResult:
        response = await self._generate(question, image)
        return VQAResult(question=question, answer=response, confidence=0.9)

    async def detect_objects(self, image: ImageInput, classes: List[str] = None) -> DetectionResult:
        prompt = "Detect objects with bounding boxes. Return JSON: [{\"label\": \"\", \"bbox\": [x, y, w, h], \"confidence\": 0.0}]"
        if classes:
            prompt += f" Classes: {', '.join(classes)}"
        response = await self._generate(prompt, image)

        boxes = []
        try:
            detections = json.loads(response)
            for det in detections:
                bbox = det.get("bbox", [0, 0, 0, 0])
                boxes.append(BoundingBox(
                    x=bbox[0], y=bbox[1], width=bbox[2], height=bbox[3],
                    label=det.get("label", ""), confidence=det.get("confidence", 1.0),
                ))
        except json.JSONDecodeError:
            pass

        return DetectionResult(boxes=boxes, image_width=image.width, image_height=image.height)

    async def analyze_document(self, image: ImageInput) -> DocumentAnalysisResult:
        prompt = """Analyze this document. Return JSON:
{
  "full_text": "",
  "elements": [{"type": "text|table|figure|title", "bbox": [x,y,w,h], "content": "", "confidence": 0.0}],
  "tables": [{"rows": [], "headers": []}],
  "key_value_pairs": {}
}"""
        response = await self._generate(prompt, image)

        try:
            data = json.loads(response)
            elements = [
                DocumentElement(
                    type=e["type"],
                    bbox=BoundingBox(*e["bbox"]),
                    content=e.get("content", ""),
                    confidence=e.get("confidence", 1.0),
                )
                for e in data.get("elements", [])
            ]
            return DocumentAnalysisResult(
                elements=elements,
                full_text=data.get("full_text", ""),
                tables=data.get("tables", []),
                key_value_pairs=data.get("key_value_pairs", {}),
            )
        except json.JSONDecodeError:
            return DocumentAnalysisResult(
                elements=[],
                full_text=response,
                tables=[],
                key_value_pairs={},
            )


class VisionManager:
    """Manager for vision capabilities with multiple backends."""

    def __init__(self):
        self.backends: Dict[str, VisionBackend] = {}
        self.default_backend: Optional[str] = None

    def register_backend(self, name: str, backend: VisionBackend, default: bool = False):
        """Register a vision backend."""
        self.backends[name] = backend
        if default or not self.default_backend:
            self.default_backend = name

    def get_backend(self, name: str = None) -> VisionBackend:
        """Get a backend by name or default."""
        name = name or self.default_backend
        if not name or name not in self.backends:
            raise RuntimeError(f"No vision backend available. Registered: {list(self.backends.keys())}")
        return self.backends[name]

    def list_backends(self) -> Dict[str, Dict[str, bool]]:
        """List all backends with capabilities."""
        return {
            name: {
                "model": b.model_name,
                "vqa": b.supports_vqa,
                "detection": b.supports_detection,
                "document": b.supports_document,
            }
            for name, b in self.backends.items()
        }

    async def analyze(
        self,
        image: ImageInput,
        backend: str = None,
        prompt: str = None,
    ) -> ImageAnalysisResult:
        return await self.get_backend(backend).analyze(image, prompt)

    async def answer_question(
        self,
        image: ImageInput,
        question: str,
        backend: str = None,
    ) -> VQAResult:
        return await self.get_backend(backend).answer_question(image, question)

    async def detect_objects(
        self,
        image: ImageInput,
        classes: List[str] = None,
        backend: str = None,
    ) -> DetectionResult:
        return await self.get_backend(backend).detect_objects(image, classes)

    async def analyze_document(
        self,
        image: ImageInput,
        backend: str = None,
    ) -> DocumentAnalysisResult:
        return await self.get_backend(backend).analyze_document(image)


# Auto-setup from environment
def create_vision_manager() -> VisionManager:
    """Create vision manager with available backends."""
    manager = VisionManager()

    # Local LLaVA via Ollama
    try:
        manager.register_backend("llava", LLaVABackend(), default=True)
    except Exception:
        pass

    # Local Moondream via Ollama
    try:
        manager.register_backend("moondream", MoondreamBackend())
    except Exception:
        pass

    # Cloud backends
    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        manager.register_backend("gpt4v", CloudVisionBackend("openai", openai_key))

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    if anthropic_key:
        manager.register_backend("claude_vision", CloudVisionBackend("anthropic", anthropic_key))

    google_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if google_key:
        manager.register_backend("gemini_vision", CloudVisionBackend("google", google_key))

    return manager


# Tool integration
class VisionTools:
    """Tools for agent integration."""

    def __init__(self, manager: VisionManager):
        self.manager = manager

    async def analyze_image(
        self,
        base64_image: str = None,
        image_path: str = None,
        prompt: str = None,
        backend: str = None,
    ) -> Dict[str, Any]:
        """Analyze an image."""
        if base64_image:
            image = ImageInput.from_base64(base64_image)
        elif image_path:
            image = ImageInput.from_path(image_path)
        else:
            raise ValueError("Either base64_image or image_path required")

        result = await self.manager.analyze(image, backend, prompt)
        return {
            "success": True,
            "description": result.description,
            "tags": result.tags,
            "objects": [obj.to_dict() for obj in result.objects],
            "colors": result.colors,
            "text_content": result.text_content,
        }

    async def visual_qa(
        self,
        base64_image: str = None,
        image_path: str = None,
        question: str = "",
        backend: str = None,
    ) -> Dict[str, Any]:
        """Visual Question Answering."""
        if base64_image:
            image = ImageInput.from_base64(base64_image)
        elif image_path:
            image = ImageInput.from_path(image_path)
        else:
            raise ValueError("Either base64_image or image_path required")

        result = await self.manager.answer_question(image, question, backend)
        return {
            "success": True,
            "question": result.question,
            "answer": result.answer,
            "confidence": result.confidence,
        }

    async def detect_objects(
        self,
        base64_image: str = None,
        image_path: str = None,
        classes: List[str] = None,
        backend: str = None,
    ) -> Dict[str, Any]:
        """Object detection."""
        if base64_image:
            image = ImageInput.from_base64(base64_image)
        elif image_path:
            image = ImageInput.from_path(image_path)
        else:
            raise ValueError("Either base64_image or image_path required")

        result = await self.manager.detect_objects(image, classes, backend)
        return {
            "success": True,
            "objects": [box.to_dict() for box in result.boxes],
            "image_size": {"width": result.image_width, "height": result.image_height},
        }

    async def analyze_document(
        self,
        base64_image: str = None,
        image_path: str = None,
        backend: str = None,
    ) -> Dict[str, Any]:
        """Document understanding."""
        if base64_image:
            image = ImageInput.from_base64(base64_image)
        elif image_path:
            image = ImageInput.from_path(image_path)
        else:
            raise ValueError("Either base64_image or image_path required")

        result = await self.manager.analyze_document(image, backend)
        return {
            "success": True,
            "full_text": result.full_text,
            "elements": [
                {
                    "type": e.type,
                    "bbox": e.bbox.to_dict(),
                    "content": e.content,
                    "confidence": e.confidence,
                }
                for e in result.elements
            ],
            "tables": result.tables,
            "key_value_pairs": result.key_value_pairs,
        }


__all__ = [
    "VisionModelType",
    "BoundingBox",
    "DetectionResult",
    "DocumentElement",
    "DocumentAnalysisResult",
    "VQAResult",
    "ImageAnalysisResult",
    "VisionBackend",
    "ImageInput",
    "LLaVABackend",
    "MoondreamBackend",
    "CloudVisionBackend",
    "VisionManager",
    "create_vision_manager",
    "VisionTools",
]