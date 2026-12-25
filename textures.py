"""Splits a glTF material into the textures each engine expects."""
import numpy as np
from PIL import Image


def image(material, name):
    found = getattr(material, name, None)
    return found if isinstance(found, Image.Image) else None


def factor(material, name, default):
    value = getattr(material, name, None)
    return default if value is None else float(value)


def base_color(material):
    return image(material, "baseColorTexture") or image(material, "image")


def packed(material):
    """(roughness, metallic) as 8-bit images, or None when the material has no such texture."""
    source = image(material, "metallicRoughnessTexture")
    if source is None:
        return None
    pixels = np.asarray(source.convert("RGB"), np.float32)
    return [np.clip(pixels[..., channel] * factor(material, name, 1.0), 0, 255).round().astype(np.uint8)
            for channel, name in ((1, "roughnessFactor"), (2, "metallicFactor"))]


def export(material, engine: str) -> dict:
    """{suffix: image}"""
    found = {}
    color, normal, pair = base_color(material), image(material, "normalTexture"), packed(material)
    unreal = engine == "unreal"
    if color is not None:
        found["BaseColor"] = color.convert("RGB")
    if normal is not None:
        pixels = np.array(normal.convert("RGB"))
        if unreal:
            pixels[..., 1] = 255 - pixels[..., 1]  # glTF is OpenGL (green up), Unreal is DirectX (green down)
        found["Normal"] = Image.fromarray(pixels)
    if pair is not None:
        rough, metal = pair
        full = np.full_like(rough, 255)
        found["ORM" if unreal else "MetallicSmoothness"] = Image.fromarray(
            np.dstack([full, rough, metal]) if unreal else np.dstack([metal, metal, metal, 255 - rough]))
    return found
