"""GLB export: the preview shown in Modly, and the Godot file with its collision nodes."""
import io
import json
import struct
from pathlib import Path

import numpy as np

import textures


def write(path: Path, name: str, mesh: dict, shapes=()):
    blob, views, accessors, images = bytearray(), [], [], []

    def view(data: bytes, target=None) -> int:
        while len(blob) % 4:
            blob.append(0)
        entry = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        views.append({**entry, "target": target} if target else entry)
        blob.extend(data)
        return len(views) - 1

    def accessor(array, kind, component=None) -> int:
        component = component or (5125 if kind == "SCALAR" else 5126)
        array = np.ascontiguousarray(array, {5123: "<u2", 5125: "<u4", 5126: "<f4"}[component])
        target = {"SCALAR": 34963, "MAT4": None}.get(kind, 34962)
        entry = {"bufferView": view(array.tobytes(), target), "componentType": component, "count": len(array), "type": kind}
        if kind == "VEC3":
            entry |= {"min": array.min(axis=0).tolist(), "max": array.max(axis=0).tolist()}
        accessors.append(entry)
        return len(accessors) - 1

    def texture(image) -> dict:
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        images.append({"bufferView": view(buffer.getvalue()), "mimeType": "image/png"})
        return {"index": len(images) - 1}

    source = mesh["material"]
    pbr = {"metallicFactor": textures.factor(source, "metallicFactor", 0.0),
           "roughnessFactor": textures.factor(source, "roughnessFactor", 0.8)}
    color, packed = textures.base_color(source), textures.image(source, "metallicRoughnessTexture")
    normal = textures.image(source, "normalTexture")
    if color is not None:
        pbr["baseColorTexture"] = texture(color.convert("RGB"))
    if packed is not None:
        pbr["metallicRoughnessTexture"] = texture(packed.convert("RGB"))
    material = {"name": name, "pbrMetallicRoughness": pbr}
    if normal is not None:
        material["normalTexture"] = texture(normal.convert("RGB"))

    attributes = {"POSITION": accessor(mesh["points"], "VEC3"), "NORMAL": accessor(mesh["normals"], "VEC3")}
    if mesh["uv"] is not None:
        attributes["TEXCOORD_0"] = accessor(np.column_stack([mesh["uv"][:, 0], 1 - mesh["uv"][:, 1]]), "VEC2")
    meshes = [{"name": name, "primitives": [
        {"attributes": attributes, "indices": accessor(mesh["faces"].ravel(), "SCALAR"), "material": 0}]}]
    nodes = [{"name": f"{name}_Mesh", "mesh": 0}]
    for number, (points, faces) in enumerate(shapes, 1):
        label = f"{name}_{number:02d}-convcolonly"  # Godot turns this node into a collision shape
        meshes.append({"name": label, "primitives": [
            {"attributes": {"POSITION": accessor(points, "VEC3")}, "indices": accessor(faces.ravel(), "SCALAR")}]})
        nodes.append({"name": label, "mesh": number})
    roots, skins, skin = list(range(len(nodes))), {}, mesh["skin"]
    if skin:
        first, places = len(nodes), skin["positions"]
        frames = np.repeat(np.eye(4)[None], len(places), axis=0)
        frames[:, :3, 3] = places
        for joint, label in enumerate(skin["names"]):
            if label.startswith(("eye_", "eyelid_")):  # they turn around their own axes
                frames[joint, :3, :3] = skin["axes"][joint]
        attributes["JOINTS_0"] = accessor(skin["joints"], "VEC4", 5123)
        attributes["WEIGHTS_0"] = accessor(skin["weights"], "VEC4")
        for joint, (label, parent) in enumerate(zip(skin["names"], skin["parents"])):
            children = [first + child for child, other in enumerate(skin["parents"]) if other == joint]
            local = np.linalg.inv(frames[parent]) @ frames[joint] if parent >= 0 else frames[joint]
            if np.allclose(local[:3, :3], np.eye(3)):
                node = {"name": label, "translation": local[:3, 3].tolist()}
            else:
                node = {"name": label, "matrix": local.T.ravel().tolist()}
            nodes.append({**node, "children": children} if children else node)
            if parent < 0:
                roots.append(first + joint)
        bind = np.linalg.inv(frames).transpose(0, 2, 1)
        skins = {"skins": [{"joints": list(range(first, len(nodes))),
                            "inverseBindMatrices": accessor(bind.reshape(-1, 16), "MAT4")}]}
        nodes[0]["skin"] = 0
    while len(blob) % 4:
        blob.append(0)
    data = {"asset": {"version": "2.0", "generator": "modly-game-export"}, "scene": 0,
            "scenes": [{"name": name, "nodes": roots}], "nodes": nodes, "meshes": meshes,
            "materials": [material], "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}], **skins}
    if images:
        data |= {"images": images, "textures": [{"source": i, "sampler": 0} for i in range(len(images))],
                 "samplers": [{"magFilter": 9729, "minFilter": 9987}]}
    header = json.dumps(data, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<4sIIII", b"glTF", 2, 28 + len(header) + len(blob), len(header), 0x4E4F534A))
        handle.write(header)
        handle.write(struct.pack("<II", len(blob), 0x004E4942))
        handle.write(blob)
