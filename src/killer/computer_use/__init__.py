"""Computer Use — Screen Capture, OCR, Mouse/Keyboard Control, Window Management.

Provides cross-platform desktop automation capabilities:
- Screen capture (full, region, window)
- OCR via Tesseract, PaddleOCR, or cloud APIs
- Mouse/keyboard control with human-like movements
- Window management (list, focus, resize, move)
- Application launching and control
- Accessibility tree inspection
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import platform
import subprocess
import time
import uuid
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
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from PIL import Image, ImageGrab
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

try:
    import pyautogui
    HAS_PYAUTOGUI = True
except ImportError:
    HAS_PYAUTOGUI = False

try:
    import mss
    HAS_MSS = True
except ImportError:
    HAS_MSS = False

logger = logging.getLogger(__name__)


class Platform(Enum):
    LINUX = "linux"
    MACOS = "darwin"
    WINDOWS = "windows"
    UNKNOWN = "unknown"


def get_platform() -> Platform:
    system = platform.system().lower()
    if system == "linux":
        return Platform.LINUX
    elif system == "darwin":
        return Platform.MACOS
    elif system == "windows":
        return Platform.WINDOWS
    return Platform.UNKNOWN


@dataclass
class Region:
    """Screen region: x, y, width, height."""
    x: int
    y: int
    width: int
    height: int

    def to_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)

    def contains(self, x: int, y: int) -> bool:
        return self.x <= x < self.x + self.width and self.y <= y < self.y + self.height


@dataclass
class Point:
    """Screen point."""
    x: int
    y: int


@dataclass
class WindowInfo:
    """Window information."""
    id: str
    title: str
    app_name: str
    bounds: Region
    is_minimized: bool
    is_maximized: bool
    is_active: bool
    pid: Optional[int] = None


@dataclass
class OCRResult:
    """OCR result with bounding boxes."""
    text: str
    confidence: float
    language: str
    regions: List[Dict[str, Any]] = field(default_factory=list)
    full_data: Optional[Dict] = None


@dataclass
class ScreenCapture:
    """Screen capture result."""
    image_data: bytes  # PNG bytes
    width: int
    height: int
    region: Optional[Region] = None
    timestamp: float = field(default_factory=time.time)
    format: str = "PNG"

    def to_base64(self) -> str:
        return base64.b64encode(self.image_data).decode()

    def save(self, path: Union[str, Path]):
        with open(path, 'wb') as f:
            f.write(self.image_data)

    @property
    def pil_image(self) -> "Image.Image":
        if not HAS_PIL:
            raise RuntimeError("PIL not available")
        from io import BytesIO
        return Image.open(BytesIO(self.image_data))

    @property
    def numpy_array(self) -> "np.ndarray":
        if not HAS_NUMPY or not HAS_PIL:
            raise RuntimeError("NumPy/PIL not available")
        from io import BytesIO
        return np.array(Image.open(BytesIO(self.image_data)))


class ScreenCaptureBackend(ABC):
    """Abstract screen capture backend."""

    @abstractmethod
    async def capture(self, region: Optional[Region] = None) -> ScreenCapture:
        pass

    @abstractmethod
    async def capture_window(self, window_id: str) -> ScreenCapture:
        pass

    @abstractmethod
    def list_monitors(self) -> List[Region]:
        pass


class MSSCaptureBackend(ScreenCaptureBackend):
    """Screen capture using mss (cross-platform, fast)."""

    def __init__(self):
        if not HAS_MSS:
            raise RuntimeError("mss not installed. Run: pip install mss")
        self.sct = mss.mss()

    async def capture(self, region: Optional[Region] = None) -> ScreenCapture:
        loop = asyncio.get_event_loop()
        if region:
            monitor = {"left": region.x, "top": region.y, "width": region.width, "height": region.height}
            screenshot = await loop.run_in_executor(None, self.sct.grab, monitor)
        else:
            # Capture all monitors
            screenshot = await loop.run_in_executor(None, self.sct.grab, self.sct.monitors[0])

        img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)
        from io import BytesIO
        buf = BytesIO()
        img.save(buf, format="PNG")
        return ScreenCapture(
            image_data=buf.getvalue(),
            width=screenshot.width,
            height=screenshot.height,
            region=region,
        )

    async def capture_window(self, window_id: str) -> ScreenCapture:
        # mss doesn't directly support window capture
        # Would need platform-specific window bounds lookup
        raise NotImplementedError("Window capture not directly supported by mss backend")

    def list_monitors(self) -> List[Region]:
        monitors = []
        for i, mon in enumerate(self.sct.monitors[1:], 1):  # Skip "all monitors" entry
            monitors.append(Region(mon["left"], mon["top"], mon["width"], mon["height"]))
        return monitors


class PILCaptureBackend(ScreenCaptureBackend):
    """Screen capture using PIL (fallback)."""

    def __init__(self):
        if not HAS_PIL:
            raise RuntimeError("PIL not installed. Run: pip install pillow")

    async def capture(self, region: Optional[Region] = None) -> ScreenCapture:
        loop = asyncio.get_event_loop()
        if region:
            bbox = (region.x, region.y, region.x + region.width, region.y + region.height)
            img = await loop.run_in_executor(None, ImageGrab.grab, bbox)
        else:
            img = await loop.run_in_executor(None, ImageGrab.grab)

        from io import BytesIO
        buf = BytesIO()
        img.save(buf, format="PNG")
        return ScreenCapture(
            image_data=buf.getvalue(),
            width=img.width,
            height=img.height,
            region=region,
        )

    async def capture_window(self, window_id: str) -> ScreenCapture:
        raise NotImplementedError("Window capture not supported by PIL backend")

    def list_monitors(self) -> List[Region]:
        # PIL doesn't expose monitor info easily
        return []


class ScreenCaptureManager:
    """Manager for screen capture with backend selection."""

    def __init__(self):
        self.backend: Optional[ScreenCaptureBackend] = None
        self._init_backend()

    def _init_backend(self):
        if HAS_MSS:
            self.backend = MSSCaptureBackend()
        elif HAS_PIL:
            self.backend = PILCaptureBackend()
        else:
            logger.warning("No screen capture backend available. Install mss or pillow.")

    async def capture(self, region: Optional[Region] = None) -> ScreenCapture:
        if not self.backend:
            raise RuntimeError("No screen capture backend available")
        return await self.backend.capture(region)

    async def capture_window(self, window_id: str) -> ScreenCapture:
        if not self.backend:
            raise RuntimeError("No screen capture backend available")
        return await self.backend.capture_window(window_id)

    def list_monitors(self) -> List[Region]:
        if not self.backend:
            return []
        return self.backend.list_monitors()


class OCREngine(ABC):
    """Abstract OCR engine."""

    @abstractmethod
    async def recognize(self, image: ScreenCapture, languages: List[str] = None) -> OCRResult:
        pass

    @abstractmethod
    def available_languages(self) -> List[str]:
        pass


class TesseractOCR(OCREngine):
    """Tesseract OCR engine."""

    def __init__(self, tesseract_cmd: str = "tesseract"):
        if not HAS_TESSERACT:
            raise RuntimeError("pytesseract not installed. Run: pip install pytesseract")
        self.tesseract_cmd = tesseract_cmd
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    async def recognize(self, image: ScreenCapture, languages: List[str] = None) -> OCRResult:
        loop = asyncio.get_event_loop()
        pil_img = image.pil_image

        lang = "+".join(languages) if languages else "eng"

        # Get detailed data
        data = await loop.run_in_executor(
            None,
            lambda: pytesseract.image_to_data(pil_img, lang=lang, output_type=pytesseract.Output.DICT)
        )

        # Extract text
        text = await loop.run_in_executor(
            None,
            lambda: pytesseract.image_to_string(pil_img, lang=lang)
        )

        # Parse regions
        regions = []
        n_boxes = len(data.get('text', []))
        for i in range(n_boxes):
            if int(data['conf'][i]) > 0:
                regions.append({
                    "text": data['text'][i],
                    "confidence": data['conf'][i] / 100.0,
                    "bbox": Region(
                        data['left'][i], data['top'][i],
                        data['width'][i], data['height'][i]
                    ),
                    "block_num": data['block_num'][i],
                    "line_num": data['line_num'][i],
                })

        avg_conf = sum(r["confidence"] for r in regions) / len(regions) if regions else 0

        return OCRResult(
            text=text.strip(),
            confidence=avg_conf,
            language=lang,
            regions=regions,
            full_data=data,
        )

    def available_languages(self) -> List[str]:
        try:
            output = subprocess.check_output([self.tesseract_cmd, "--list-langs"], text=True)
            return [l.strip() for l in output.split('\n')[1:] if l.strip()]
        except Exception:
            return ["eng"]


class PaddleOCREngine(OCREngine):
    """PaddleOCR engine (more accurate for complex layouts)."""

    def __init__(self, use_gpu: bool = False, lang: str = "en"):
        try:
            from paddleocr import PaddleOCR
            self.ocr = PaddleOCR(use_angle_cls=True, lang=lang, use_gpu=use_gpu)
        except ImportError:
            raise RuntimeError("paddleocr not installed. Run: pip install paddleocr")

    async def recognize(self, image: ScreenCapture, languages: List[str] = None) -> OCRResult:
        loop = asyncio.get_event_loop()
        img_array = image.numpy_array

        result = await loop.run_in_executor(None, lambda: self.ocr.ocr(img_array, cls=True))

        texts = []
        regions = []
        confidences = []

        if result and result[0]:
            for line in result[0]:
                bbox_points = line[0]
                text_info = line[1]
                text = text_info[0]
                confidence = text_info[1]

                # Convert 4-point bbox to Region
                xs = [p[0] for p in bbox_points]
                ys = [p[1] for p in bbox_points]
                x, y = int(min(xs)), int(min(ys))
                w, h = int(max(xs) - x), int(max(ys) - y)

                texts.append(text)
                confidences.append(confidence)
                regions.append({
                    "text": text,
                    "confidence": confidence,
                    "bbox": Region(x, y, w, h),
                })

        full_text = "\n".join(texts)
        avg_conf = sum(confidences) / len(confidences) if confidences else 0

        return OCRResult(
            text=full_text,
            confidence=avg_conf,
            language=languages[0] if languages else "en",
            regions=regions,
        )

    def available_languages(self) -> List[str]:
        return ["en", "ch", "fr", "de", "ko", "ja", "es", "ru"]


class OCRManager:
    """Manager for OCR with multiple engine support."""

    def __init__(self):
        self.engines: Dict[str, OCREngine] = {}
        self.default_engine: Optional[str] = None
        self._init_engines()

    def _init_engines(self):
        # Try Tesseract
        try:
            self.engines["tesseract"] = TesseractOCR()
            self.default_engine = "tesseract"
        except Exception as e:
            logger.debug(f"Tesseract not available: {e}")

        # Try PaddleOCR
        try:
            self.engines["paddleocr"] = PaddleOCREngine()
            if not self.default_engine:
                self.default_engine = "paddleocr"
        except Exception as e:
            logger.debug(f"PaddleOCR not available: {e}")

    async def recognize(
        self,
        image: ScreenCapture,
        engine: str = None,
        languages: List[str] = None,
    ) -> OCRResult:
        engine_name = engine or self.default_engine
        if not engine_name or engine_name not in self.engines:
            raise RuntimeError(f"No OCR engine available. Available: {list(self.engines.keys())}")

        return await self.engines[engine_name].recognize(image, languages)

    def list_engines(self) -> Dict[str, List[str]]:
        return {name: eng.available_languages() for name, eng in self.engines.items()}


class InputBackend(ABC):
    """Abstract input control backend."""

    @abstractmethod
    async def move_mouse(self, x: int, y: int, duration: float = 0.5) -> bool:
        pass

    @abstractmethod
    async def click(self, x: int = None, y: int = None, button: str = "left", clicks: int = 1) -> bool:
        pass

    @abstractmethod
    async def drag(self, start_x: int, start_y: int, end_x: int, end_y: int, duration: float = 0.5) -> bool:
        pass

    @abstractmethod
    async def scroll(self, x: int, y: int, clicks: int) -> bool:
        pass

    @abstractmethod
    async def type_text(self, text: str, interval: float = 0.01) -> bool:
        pass

    @abstractmethod
    async def key_down(self, key: str) -> bool:
        pass

    @abstractmethod
    async def key_up(self, key: str) -> bool:
        pass

    @abstractmethod
    async def hotkey(self, *keys: str) -> bool:
        pass

    @abstractmethod
    async def get_position(self) -> Point:
        pass


class PyAutoGUIBackend(InputBackend):
    """Input control using pyautogui."""

    def __init__(self):
        if not HAS_PYAUTOGUI:
            raise RuntimeError("pyautogui not installed. Run: pip install pyautogui")
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.01

    async def move_mouse(self, x: int, y: int, duration: float = 0.5) -> bool:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, pyautogui.moveTo, x, y, duration, pyautogui.easeOutQuad)
        return True

    async def click(self, x: int = None, y: int = None, button: str = "left", clicks: int = 1) -> bool:
        loop = asyncio.get_event_loop()
        if x is not None and y is not None:
            await loop.run_in_executor(None, pyautogui.click, x, y, clicks, 0.1, button)
        else:
            await loop.run_in_executor(None, pyautogui.click, clicks=clicks, button=button)
        return True

    async def drag(self, start_x: int, start_y: int, end_x: int, end_y: int, duration: float = 0.5) -> bool:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, pyautogui.dragTo, end_x, end_y, duration, button='left')
        return True

    async def scroll(self, x: int, y: int, clicks: int) -> bool:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, pyautogui.scroll, clicks, x, y)
        return True

    async def type_text(self, text: str, interval: float = 0.01) -> bool:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, pyautogui.write, text, interval)
        return True

    async def key_down(self, key: str) -> bool:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, pyautogui.keyDown, key)
        return True

    async def key_up(self, key: str) -> bool:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, pyautogui.keyUp, key)
        return True

    async def hotkey(self, *keys: str) -> bool:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, pyautogui.hotkey, *keys)
        return True

    async def get_position(self) -> Point:
        loop = asyncio.get_event_loop()
        x, y = await loop.run_in_executor(None, pyautogui.position)
        return Point(x, y)


class InputManager:
    """Manager for mouse/keyboard control."""

    def __init__(self):
        self.backend: Optional[InputBackend] = None
        self._init_backend()

    def _init_backend(self):
        if HAS_PYAUTOGUI:
            self.backend = PyAutoGUIBackend()
        else:
            logger.warning("pyautogui not available. Install for input control.")

    async def move_mouse(self, x: int, y: int, duration: float = 0.5) -> bool:
        if not self.backend:
            raise RuntimeError("No input backend available")
        return await self.backend.move_mouse(x, y, duration)

    async def click(self, x: int = None, y: int = None, button: str = "left", clicks: int = 1) -> bool:
        if not self.backend:
            raise RuntimeError("No input backend available")
        return await self.backend.click(x, y, button, clicks)

    async def drag(self, start_x: int, start_y: int, end_x: int, end_y: int, duration: float = 0.5) -> bool:
        if not self.backend:
            raise RuntimeError("No input backend available")
        return await self.backend.drag(start_x, start_y, end_x, end_y, duration)

    async def scroll(self, x: int, y: int, clicks: int) -> bool:
        if not self.backend:
            raise RuntimeError("No input backend available")
        return await self.backend.scroll(x, y, clicks)

    async def type_text(self, text: str, interval: float = 0.01) -> bool:
        if not self.backend:
            raise RuntimeError("No input backend available")
        return await self.backend.type_text(text, interval)

    async def hotkey(self, *keys: str) -> bool:
        if not self.backend:
            raise RuntimeError("No input backend available")
        return await self.backend.hotkey(*keys)

    async def get_position(self) -> Point:
        if not self.backend:
            raise RuntimeError("No input backend available")
        return await self.backend.get_position()


class WindowManager:
    """Cross-platform window management."""

    def __init__(self):
        self.platform = get_platform()

    async def list_windows(self) -> List[WindowInfo]:
        """List all visible windows."""
        if self.platform == Platform.LINUX:
            return await self._list_windows_linux()
        elif self.platform == Platform.MACOS:
            return await self._list_windows_macos()
        elif self.platform == Platform.WINDOWS:
            return await self._list_windows_windows()
        return []

    async def _list_windows_linux(self) -> List[WindowInfo]:
        """List windows using wmctrl or xdotool."""
        try:
            # Try wmctrl first
            proc = await asyncio.create_subprocess_exec(
                "wmctrl", "-lG",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
            if proc.returncode == 0:
                return self._parse_wmctrl(stdout.decode())
        except FileNotFoundError:
            pass

        try:
            # Try xdotool
            proc = await asyncio.create_subprocess_exec(
                "xdotool", "search", "--onlyvisible", "--name", ".*",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
            if proc.returncode == 0:
                window_ids = stdout.decode().strip().split('\n')
                windows = []
                for wid in window_ids:
                    if wid:
                        info = await self._get_window_info_linux(wid)
                        if info:
                            windows.append(info)
                return windows
        except FileNotFoundError:
            pass

        return []

    def _parse_wmctrl(self, output: str) -> List[WindowInfo]:
        windows = []
        for line in output.strip().split('\n'):
            parts = line.split()
            if len(parts) >= 7:
                win_id = parts[0]
                desktop = parts[1]
                x, y, w, h = map(int, parts[2:6])
                title = ' '.join(parts[6:])
                windows.append(WindowInfo(
                    id=win_id,
                    title=title,
                    app_name="",
                    bounds=Region(x, y, w, h),
                    is_minimized=False,
                    is_maximized=False,
                    is_active=False,
                ))
        return windows

    async def _get_window_info_linux(self, window_id: str) -> Optional[WindowInfo]:
        try:
            # Get title
            proc = await asyncio.create_subprocess_exec(
                "xdotool", "getwindowname", window_id,
                stdout=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
            title = stdout.decode().strip()

            # Get geometry
            proc = await asyncio.create_subprocess_exec(
                "xdotool", "getwindowgeometry", "--shell", window_id,
                stdout=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
            geom = {}
            for line in stdout.decode().strip().split('\n'):
                if '=' in line:
                    k, v = line.split('=', 1)
                    geom[k] = int(v)

            return WindowInfo(
                id=window_id,
                title=title,
                app_name="",
                bounds=Region(geom.get('X', 0), geom.get('Y', 0), geom.get('WIDTH', 0), geom.get('HEIGHT', 0)),
                is_minimized=False,
                is_maximized=False,
                is_active=False,
            )
        except Exception:
            return None

    async def _list_windows_macos(self) -> List[WindowInfo]:
        """List windows on macOS using Quartz/Accessibility."""
        # Would use Quartz or accessibility APIs
        # For now, use osascript
        script = '''
        tell application "System Events"
            set windowList to {}
            repeat with proc in (processes where background only is false)
                try
                    repeat with w in windows of proc
                        set end of windowList to {name of proc, name of w, position of w, size of w}
                    end repeat
                end try
            end repeat
            return windowList
        end tell
        '''
        proc = await asyncio.create_subprocess_exec(
            "osascript", "-e", script,
            stdout=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate()
        # Parse output
        return []

    async def _list_windows_windows(self) -> List[WindowInfo]:
        """List windows on Windows using pygetwindow or win32gui."""
        try:
            import pygetwindow as gw
            windows = []
            for win in gw.getAllWindows():
                if win.visible:
                    windows.append(WindowInfo(
                        id=str(win._hWnd),
                        title=win.title,
                        app_name="",
                        bounds=Region(win.left, win.top, win.width, win.height),
                        is_minimized=win.isMinimized,
                        is_maximized=win.isMaximized,
                        is_active=win.isActive,
                    ))
            return windows
        except ImportError:
            return []

    async def focus_window(self, window_id: str) -> bool:
        """Focus a window by ID."""
        if self.platform == Platform.LINUX:
            try:
                proc = await asyncio.create_subprocess_exec(
                    "xdotool", "windowactivate", window_id,
                )
                await proc.communicate()
                return proc.returncode == 0
            except FileNotFoundError:
                return False
        elif self.platform == Platform.MACOS:
            # Use osascript
            script = f'tell application "System Events" to set frontmost of first process whose unix id is {window_id} to true'
            proc = await asyncio.create_subprocess_exec("osascript", "-e", script)
            await proc.communicate()
            return proc.returncode == 0
        elif self.platform == Platform.WINDOWS:
            try:
                import pygetwindow as gw
                win = gw.getWindowsWithTitle(window_id)[0]
                win.activate()
                return True
            except Exception:
                return False
        return False

    async def get_active_window(self) -> Optional[WindowInfo]:
        """Get the currently active window."""
        windows = await self.list_windows()
        for w in windows:
            if w.is_active:
                return w
        return windows[0] if windows else None


class ApplicationLauncher:
    """Cross-platform application launching."""

    def __init__(self):
        self.platform = get_platform()

    async def launch(self, app: str, args: List[str] = None, wait: bool = False) -> subprocess.Popen:
        """Launch an application."""
        args = args or []
        if self.platform == Platform.LINUX:
            cmd = [app] + args
        elif self.platform == Platform.MACOS:
            if app.endswith(".app"):
                cmd = ["open", "-a", app] + args
            else:
                cmd = ["open", "-a", app] + args
        elif self.platform == Platform.WINDOWS:
            cmd = [app] + args
        else:
            cmd = [app] + args

        if wait:
            proc = await asyncio.create_subprocess_exec(*cmd)
            await proc.wait()
            return proc
        else:
            return await asyncio.create_subprocess_exec(*cmd)

    async def is_running(self, app_name: str) -> bool:
        """Check if an application is running."""
        if self.platform == Platform.LINUX:
            proc = await asyncio.create_subprocess_exec(
                "pgrep", "-f", app_name,
                stdout=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
            return bool(stdout.strip())
        elif self.platform == Platform.MACOS:
            proc = await asyncio.create_subprocess_exec(
                "pgrep", "-f", app_name,
                stdout=asyncio.subprocess.PIPE,
            )
            stdout, _ = await proc.communicate()
            return bool(stdout.strip())
        elif self.platform == Platform.WINDOWS:
            try:
                import psutil
                for proc in psutil.process_iter(['name']):
                    if app_name.lower() in proc.info['name'].lower():
                        return True
            except Exception:
                pass
        return False


class ComputerUseManager:
    """Unified manager for all computer use capabilities."""

    def __init__(self):
        self.screen = ScreenCaptureManager()
        self.ocr = OCRManager()
        self.input = InputManager()
        self.windows = WindowManager()
        self.apps = ApplicationLauncher()

    async def screenshot(self, region: Optional[Region] = None) -> ScreenCapture:
        """Take a screenshot."""
        return await self.screen.capture(region)

    async def screenshot_window(self, window_id: str) -> ScreenCapture:
        """Screenshot a specific window."""
        return await self.screen.capture_window(window_id)

    async def ocr(self, image: ScreenCapture, engine: str = None, languages: List[str] = None) -> OCRResult:
        """Run OCR on an image."""
        return await self.ocr.recognize(image, engine, languages)

    async def click(self, x: int, y: int, button: str = "left") -> bool:
        """Click at coordinates."""
        return await self.input.click(x, y, button)

    async def type(self, text: str) -> bool:
        """Type text."""
        return await self.input.type_text(text)

    async def hotkey(self, *keys: str) -> bool:
        """Press hotkey combination."""
        return await self.input.hotkey(*keys)

    async def find_text_on_screen(self, text: str, engine: str = None, languages: List[str] = None) -> List[Region]:
        """Find text on screen via OCR."""
        screenshot = await self.screenshot()
        result = await self.ocr(screenshot, engine, languages)

        matches = []
        for region in result.regions:
            if text.lower() in region["text"].lower():
                matches.append(region["bbox"])
        return matches

    async def click_text(self, text: str, engine: str = None, languages: List[str] = None) -> bool:
        """Find and click text on screen."""
        matches = await self.find_text_on_screen(text, engine, languages)
        if matches:
            bbox = matches[0]
            center_x = bbox.x + bbox.width // 2
            center_y = bbox.y + bbox.height // 2
            return await self.click(center_x, center_y)
        return False

    async def wait_for_text(self, text: str, timeout: float = 10.0, interval: float = 0.5) -> bool:
        """Wait for text to appear on screen."""
        start = time.time()
        while time.time() - start < timeout:
            if await self.click_text(text):
                return True
            await asyncio.sleep(interval)
        return False


# Tool definitions for agents
class ComputerUseTools:
    """Tools for agent integration."""

    def __init__(self, manager: ComputerUseManager):
        self.manager = manager

    async def screenshot(self, x: int = 0, y: int = 0, width: int = 0, height: int = 0) -> Dict[str, Any]:
        """Take a screenshot. If width/height are 0, capture full screen."""
        region = Region(x, y, width, height) if width > 0 and height > 0 else None
        capture = await self.manager.screenshot(region)
        return {
            "success": True,
            "base64": capture.to_base64(),
            "width": capture.width,
            "height": capture.height,
            "region": region.to_tuple() if region else None,
        }

    async def ocr(self, base64_image: str = None, languages: List[str] = None, engine: str = None) -> Dict[str, Any]:
        """Run OCR on an image (base64) or current screen."""
        if base64_image:
            # Decode and create ScreenCapture
            img_data = base64.b64decode(base64_image)
            capture = ScreenCapture(image_data=img_data, width=0, height=0)
        else:
            capture = await self.manager.screenshot()

        result = await self.manager.ocr(capture, engine, languages)
        return {
            "success": True,
            "text": result.text,
            "confidence": result.confidence,
            "language": result.language,
            "regions": [
                {"text": r["text"], "confidence": r["confidence"], "bbox": r["bbox"].to_tuple()}
                for r in result.regions
            ],
        }

    async def click(self, x: int, y: int, button: str = "left") -> Dict[str, Any]:
        """Click at coordinates."""
        success = await self.manager.click(x, y, button)
        return {"success": success}

    async def type(self, text: str) -> Dict[str, Any]:
        """Type text."""
        success = await self.manager.type(text)
        return {"success": success}

    async def hotkey(self, *keys: str) -> Dict[str, Any]:
        """Press hotkey combination."""
        success = await self.manager.hotkey(*keys)
        return {"success": success}

    async def find_and_click(self, text: str, languages: List[str] = None, engine: str = None) -> Dict[str, Any]:
        """Find text on screen and click it."""
        success = await self.manager.click_text(text, engine, languages)
        return {"success": success}

    async def list_windows(self) -> Dict[str, Any]:
        """List all windows."""
        windows = await self.manager.windows.list_windows()
        return {
            "success": True,
            "windows": [
                {
                    "id": w.id,
                    "title": w.title,
                    "app": w.app_name,
                    "bounds": w.bounds.to_tuple(),
                    "active": w.is_active,
                }
                for w in windows
            ],
        }

    async def focus_window(self, window_id: str) -> Dict[str, Any]:
        """Focus a window."""
        success = await self.manager.windows.focus_window(window_id)
        return {"success": success}

    async def launch_app(self, app: str, args: List[str] = None) -> Dict[str, Any]:
        """Launch an application."""
        proc = await self.manager.apps.launch(app, args)
        return {"success": True, "pid": proc.pid}


__all__ = [
    "Platform",
    "get_platform",
    "Region",
    "Point",
    "WindowInfo",
    "OCRResult",
    "ScreenCapture",
    "ScreenCaptureBackend",
    "MSSCaptureBackend",
    "PILCaptureBackend",
    "ScreenCaptureManager",
    "OCREngine",
    "TesseractOCR",
    "PaddleOCREngine",
    "OCRManager",
    "InputBackend",
    "PyAutoGUIBackend",
    "InputManager",
    "WindowManager",
    "ApplicationLauncher",
    "ComputerUseManager",
    "ComputerUseTools",
]