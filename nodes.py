"""Comfy Gateway standard input/output nodes.

All input/output recognition in comfy-gateway relies exclusively on the
CGW* node class names defined here. Other ComfyUI nodes are treated as plain
intermediate computation nodes.
"""

from __future__ import annotations

import os
import random
import subprocess
import tempfile
import time
import wave

import numpy as np
from PIL import Image, ImageOps

try:
    import folder_paths
except Exception:  # pragma: no cover - allows importing outside ComfyUI
    folder_paths = None

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


CONTRACT_VERSION = "1"


def _input_dir() -> str:
    if folder_paths is not None:
        return folder_paths.get_input_directory()
    return os.path.join(os.path.dirname(__file__), "input")


def _output_dir() -> str:
    if folder_paths is not None:
        return folder_paths.get_output_directory()
    return os.path.join(os.path.dirname(__file__), "output")


def _resolve_input_path(value: str) -> str:
    raw = (value or "").strip()
    if not raw:
        raise ValueError("CGW input file is empty")
    if os.path.isabs(raw):
        candidate = raw
    else:
        candidate = os.path.join(_input_dir(), raw)
    base = os.path.realpath(_input_dir())
    resolved = os.path.realpath(candidate)
    if resolved != base and not resolved.startswith(base + os.sep):
        raise ValueError(f"input file must be inside ComfyUI input directory: {raw}")
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"input file not found: {raw}")
    return resolved


def _save_output_file(filename: str, subfolder: str = "cgw") -> tuple[str, str]:
    out_root = _output_dir()
    target_dir = os.path.join(out_root, subfolder)
    os.makedirs(target_dir, exist_ok=True)
    base, ext = os.path.splitext(os.path.basename(filename))
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in base) or "output"
    candidate = safe + ext
    idx = 0
    while os.path.exists(os.path.join(target_dir, candidate)):
        idx += 1
        candidate = f"{safe}_{idx}{ext}"
    return candidate, subfolder


def _unique_prefix(prefix: str) -> str:
    raw = (prefix or "cgw").strip().strip("/\\")
    safe = "".join(ch if ch.isalnum() or ch in "-_/" else "_" for ch in raw).strip("/") or "cgw"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return f"{safe}_{stamp}_{random.randint(1000, 9999)}"


def _tensor_to_pil(image) -> Image.Image:
    if torch is not None and hasattr(image, "detach"):
        array = image.detach().cpu().numpy()
    else:
        array = np.asarray(image)
    array = np.clip(array, 0.0, 1.0)
    array = (array * 255.0).astype(np.uint8)
    if array.ndim == 2:
        return Image.fromarray(array, mode="L")
    return Image.fromarray(array, mode="RGB")


class _CGWInputBase:
    CATEGORY = "Comfy Gateway/Input"
    FUNCTION = "run"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")


class CGWInputText(_CGWInputBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "prompt"}),
                "value": ("STRING", {"multiline": True, "default": ""}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("value",)

    def run(self, name, value):
        return (value,)


class CGWInputInt(_CGWInputBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "value"}),
                "value": ("INT", {"default": 0, "min": -2147483648, "max": 2147483647}),
            }
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("value",)

    def run(self, name, value):
        return (int(value),)


class CGWInputFloat(_CGWInputBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "value"}),
                "value": ("FLOAT", {"default": 0.0, "min": -1e9, "max": 1e9, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("FLOAT",)
    RETURN_NAMES = ("value",)

    def run(self, name, value):
        return (float(value),)


class CGWInputBool(_CGWInputBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "value"}),
                "value": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("BOOLEAN",)
    RETURN_NAMES = ("value",)

    def run(self, name, value):
        return (bool(value),)


class CGWInputEnum(_CGWInputBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "option"}),
                "value": ("STRING", {"default": ""}),
                "options": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("value",)

    def run(self, name, value, options=""):
        return (value,)


class CGWInputImage(_CGWInputBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "image0"}),
                "value": ("STRING", {"default": "", "image_upload": True}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    def run(self, name, value):
        path = _resolve_input_path(value)
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        array = np.asarray(img).astype(np.float32) / 255.0
        if torch is not None:
            tensor = torch.from_numpy(array)[None, ...]
        else:
            tensor = array[None, ...]
        return (tensor,)


class CGWInputImages(_CGWInputBase):
    MAX_IMAGES = 9

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "images"}),
                "value": ("STRING", {"multiline": True, "default": ""}),
            }
        }

    RETURN_TYPES = ("IMAGE",) * MAX_IMAGES
    RETURN_NAMES = tuple(f"image{i}" for i in range(MAX_IMAGES))

    def run(self, name, value):
        import re

        items = [item.strip() for item in re.split(r"[\n,]", value or "") if item.strip()]
        if not items:
            raise ValueError("CGWInputImages value is empty")
        images = []
        for item in items[: self.MAX_IMAGES]:
            path = _resolve_input_path(item)
            img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            array = np.asarray(img).astype(np.float32) / 255.0
            if torch is not None:
                tensor = torch.from_numpy(array)[None, ...]
            else:
                tensor = array[None, ...]
            images.append(tensor)
        while len(images) < self.MAX_IMAGES:
            images.append(None)
        return tuple(images)


class CGWInputMask(_CGWInputBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "mask"}),
                "value": ("STRING", {"default": "", "image_upload": True}),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)

    def run(self, name, value):
        path = _resolve_input_path(value)
        img = Image.open(path).convert("L")
        array = np.asarray(img).astype(np.float32) / 255.0
        if torch is not None:
            tensor = torch.from_numpy(array)[None, ...]
        else:
            tensor = array[None, ...]
        return (tensor,)


class CGWInputAudio(_CGWInputBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "audio"}),
                "value": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)

    def run(self, name, value):
        path = _resolve_input_path(value)
        with wave.open(path, "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())
        if width == 2:
            data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 1:
            data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 4:
            data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"unsupported wav sample width: {width}")
        data = data.reshape(-1, channels).T
        if torch is not None:
            waveform = torch.from_numpy(data)[None, ...]
        else:
            waveform = data[None, ...]
        return ({"waveform": waveform, "sample_rate": rate},)


class CGWInputVideo(_CGWInputBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "video"}),
                "value": ("STRING", {"default": ""}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames",)

    def run(self, name, value, fps=24.0):
        path = _resolve_input_path(value)
        try:
            import cv2
        except Exception as exc:
            raise RuntimeError("CGWInputVideo requires opencv-python (cv2) in the ComfyUI environment") from exc
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"unable to open video: {value}")
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            frames.append(rgb)
        cap.release()
        if not frames:
            raise RuntimeError(f"video has no frames: {value}")
        array = np.stack(frames, axis=0)
        if torch is not None:
            tensor = torch.from_numpy(array)
        else:
            tensor = array
        return (tensor,)


class CGWOutputImage:
    CATEGORY = "Comfy Gateway/Output"
    FUNCTION = "run"
    OUTPUT_NODE = True
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "cgw/image"}),
                "format": (["PNG", "JPEG", "WEBP"], {"default": "PNG"}),
            }
        }

    def run(self, images, filename_prefix="cgw/image", format="PNG"):
        prefix = _unique_prefix(filename_prefix)
        subfolder = os.path.dirname(prefix) or "cgw"
        stem = os.path.basename(prefix)
        ext = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}.get(str(format).upper(), ".png")
        output_root = _output_dir()
        os.makedirs(os.path.join(output_root, subfolder), exist_ok=True)
        saved = []
        total = int(images.shape[0]) if hasattr(images, "shape") else len(images)
        for index in range(max(1, total)):
            item = images[index]
            pil = _tensor_to_pil(item)
            filename = f"{stem}_{index + 1:05d}{ext}"
            target = os.path.join(output_root, subfolder, filename)
            idx = 0
            while os.path.exists(target):
                idx += 1
                filename = f"{stem}_{index + 1:05d}_{idx}{ext}"
                target = os.path.join(output_root, subfolder, filename)
            if ext == ".jpg":
                pil.convert("RGB").save(target, format="JPEG", quality=95)
            else:
                pil.save(target, format=str(format).upper())
            saved.append({"filename": filename, "subfolder": subfolder, "type": "output"})
        return {"ui": {"images": saved}}


class CGWOutputText:
    CATEGORY = "Comfy Gateway/Output"
    FUNCTION = "run"
    OUTPUT_NODE = True
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": "", "forceInput": True}),
                "filename_prefix": ("STRING", {"default": "cgw/text"}),
            }
        }

    def run(self, text, filename_prefix="cgw/text"):
        prefix = _unique_prefix(filename_prefix)
        subfolder = os.path.dirname(prefix) or "cgw"
        filename, sub = _save_output_file(os.path.basename(prefix) + ".txt", subfolder)
        target = os.path.join(_output_dir(), sub, filename)
        with open(target, "w", encoding="utf-8") as f:
            f.write(str(text or ""))
        return {"ui": {"texts": [{"filename": filename, "subfolder": sub, "type": "output"}]}}


class CGWOutputAudio:
    CATEGORY = "Comfy Gateway/Output"
    FUNCTION = "run"
    OUTPUT_NODE = True
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "filename_prefix": ("STRING", {"default": "cgw/audio"}),
            }
        }

    def run(self, audio, filename_prefix="cgw/audio"):
        waveform = audio.get("waveform") if isinstance(audio, dict) else None
        sample_rate = int(audio.get("sample_rate", 44100)) if isinstance(audio, dict) else 44100
        if waveform is None:
            raise ValueError("CGWOutputAudio expected AUDIO dict with waveform")
        if hasattr(waveform, "detach"):
            array = waveform.detach().cpu().numpy()
        else:
            array = np.asarray(waveform)
        if array.ndim == 2:
            array = array[None, ...]
        prefix = _unique_prefix(filename_prefix)
        subfolder = os.path.dirname(prefix) or "cgw"
        stem = os.path.basename(prefix)
        output_root = _output_dir()
        os.makedirs(os.path.join(output_root, subfolder), exist_ok=True)
        saved = []
        for batch_idx in range(array.shape[0]):
            clip = np.clip(array[batch_idx], -1.0, 1.0)
            if clip.shape[0] == 1:
                channels = 1
                data = clip[0]
            else:
                channels = clip.shape[0]
                data = clip.T
            pcm = (data * 32767.0).astype("<i2")
            filename = f"{stem}_{batch_idx + 1:05d}.wav"
            target = os.path.join(output_root, subfolder, filename)
            idx = 0
            while os.path.exists(target):
                idx += 1
                filename = f"{stem}_{batch_idx + 1:05d}_{idx}.wav"
                target = os.path.join(output_root, subfolder, filename)
            with wave.open(target, "wb") as wav:
                wav.setnchannels(channels)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                wav.writeframes(pcm.tobytes())
            saved.append({"filename": filename, "subfolder": subfolder, "type": "output"})
        return {"ui": {"audio": saved}}


class CGWOutputVideo:
    CATEGORY = "Comfy Gateway/Output"
    FUNCTION = "run"
    OUTPUT_NODE = True
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
                "filename_prefix": ("STRING", {"default": "cgw/video"}),
            },
            "optional": {
                "audio": ("AUDIO",),
            },
        }

    def run(self, images, fps=24.0, filename_prefix="cgw/video", audio=None):
        prefix = _unique_prefix(filename_prefix)
        subfolder = os.path.dirname(prefix) or "cgw"
        stem = os.path.basename(prefix)
        output_root = _output_dir()
        os.makedirs(os.path.join(output_root, subfolder), exist_ok=True)
        filename = f"{stem}.mp4"
        target = os.path.join(output_root, subfolder, filename)
        idx = 0
        while os.path.exists(target):
            idx += 1
            filename = f"{stem}_{idx}.mp4"
            target = os.path.join(output_root, subfolder, filename)
        total = int(images.shape[0]) if hasattr(images, "shape") else len(images)
        if total <= 0:
            raise ValueError("CGWOutputVideo received empty image batch")
        width, height = _tensor_to_pil(images[0]).size
        if width % 2:
            width -= 1
        if height % 2:
            height -= 1
        ffmpeg = os.environ.get("CGW_FFMPEG", "ffmpeg")
        audio_tmp = None
        try:
            cmd = [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            ]
            if isinstance(audio, dict) and audio.get("waveform") is not None:
                waveform = audio.get("waveform")
                if hasattr(waveform, "detach"):
                    wave_arr = waveform.detach().cpu().numpy()
                else:
                    wave_arr = np.asarray(waveform)
                if wave_arr.ndim == 3:
                    wave_arr = wave_arr[0]
                rate = int(audio.get("sample_rate", 44100))
                channels = 1 if wave_arr.ndim == 1 or wave_arr.shape[0] == 1 else wave_arr.shape[0]
                data = wave_arr if wave_arr.ndim == 1 else (wave_arr[0] if wave_arr.shape[0] == 1 else wave_arr.T)
                pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2")
                handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                audio_tmp = handle.name
                handle.close()
                with wave.open(audio_tmp, "wb") as wav:
                    wav.setnchannels(channels)
                    wav.setsampwidth(2)
                    wav.setframerate(rate)
                    wav.writeframes(pcm.tobytes())
                cmd += ["-i", audio_tmp]
            cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
            if audio_tmp:
                cmd += ["-c:a", "aac", "-shortest"]
            cmd += [target]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            for index in range(total):
                pil = _tensor_to_pil(images[index]).convert("RGB")
                if pil.size != (width, height):
                    pil = pil.resize((width, height))
                proc.stdin.write(pil.tobytes())
            proc.stdin.close()
            err = proc.stderr.read().decode("utf-8", errors="replace")
            code = proc.wait()
            if code != 0:
                raise RuntimeError(f"ffmpeg failed ({code}): {err.strip()}")
        finally:
            if audio_tmp and os.path.exists(audio_tmp):
                os.unlink(audio_tmp)
        return {"ui": {"videos": [{"filename": filename, "subfolder": subfolder, "type": "output"}]}}


class CGWContractV1:
    CATEGORY = "Comfy Gateway"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("contract_version",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("STRING", {"default": CONTRACT_VERSION})}}

    def run(self, value=CONTRACT_VERSION):
        return (CONTRACT_VERSION,)


NODE_CLASS_MAPPINGS = {
    "CGWInputText": CGWInputText,
    "CGWInputInt": CGWInputInt,
    "CGWInputFloat": CGWInputFloat,
    "CGWInputBool": CGWInputBool,
    "CGWInputEnum": CGWInputEnum,
    "CGWInputImage": CGWInputImage,
    "CGWInputImages": CGWInputImages,
    "CGWInputMask": CGWInputMask,
    "CGWInputAudio": CGWInputAudio,
    "CGWInputVideo": CGWInputVideo,
    "CGWOutputImage": CGWOutputImage,
    "CGWOutputText": CGWOutputText,
    "CGWOutputAudio": CGWOutputAudio,
    "CGWOutputVideo": CGWOutputVideo,
    "CGWContractV1": CGWContractV1,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CGWInputText": "CGW Input: Text",
    "CGWInputInt": "CGW Input: Integer",
    "CGWInputFloat": "CGW Input: Float",
    "CGWInputBool": "CGW Input: Boolean",
    "CGWInputEnum": "CGW Input: Enum",
    "CGWInputImage": "CGW Input: Image",
    "CGWInputImages": "CGW Input: Images (Ordered)",
    "CGWInputMask": "CGW Input: Mask",
    "CGWInputAudio": "CGW Input: Audio",
    "CGWInputVideo": "CGW Input: Video",
    "CGWOutputImage": "CGW Output: Image",
    "CGWOutputText": "CGW Output: Text",
    "CGWOutputAudio": "CGW Output: Audio",
    "CGWOutputVideo": "CGW Output: Video",
    "CGWContractV1": "CGW Contract v1",
}
