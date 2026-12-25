"""FBX export through Blender's Python module: python fbx.py job.pickle"""
import pickle
import sys
from pathlib import Path

import numpy as np


def weld(points):
    _, first, index = np.unique(np.asarray(points, np.float32), axis=0, return_index=True, return_inverse=True)
    return first, index.ravel()


def to_blender(points):
    return np.column_stack([points[:, 0], -points[:, 2], points[:, 1]])


def add_object(bpy, name, points, faces, parent=None):
    data = bpy.data.meshes.new(name)
    data.from_pydata(to_blender(points).tolist(), [], faces.tolist())
    item = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(item)
    item.parent = parent
    return item


def add_mesh(bpy, name, mesh, material, unit, parent=None):
    first, index = weld(mesh["points"])
    item = add_object(bpy, name, mesh["points"][first] * unit, index[mesh["faces"]], parent)
    data, corners = item.data, mesh["faces"].ravel()
    if len(data.loops) != len(corners):
        raise ValueError("Blender refused some triangles of this mesh.")
    if mesh["uv"] is not None:
        data.uv_layers.new(name="UVMap").data.foreach_set("uv", mesh["uv"][corners].astype(np.float32).ravel())
    data.polygons.foreach_set("use_smooth", np.ones(len(data.polygons), bool))
    data.normals_split_custom_set(to_blender(mesh["normals"][corners]).tolist())
    data.materials.append(material)
    return item


def make_material(bpy, name, textures: dict):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    for suffix in ("BaseColor", "Normal"):
        if suffix not in textures:
            continue
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(textures[suffix]))
        if suffix == "BaseColor":
            links.new(node.outputs["Color"], shader.inputs["Base Color"])
        else:
            node.image.colorspace_settings.name = "Non-Color"
            bump = nodes.new("ShaderNodeNormalMap")
            links.new(node.outputs["Color"], bump.inputs["Color"])
            links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return material


def write(path: Path, name: str, meshes: list, shapes: list, textures: dict, engine: str):
    """meshes: the model, then its LODs. shapes: convex collision parts."""
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    unreal = engine == "unreal"
    # Unreal works in centimetres: writing them directly leaves no scale on the object.
    unit = 100.0 if unreal else 1.0
    bpy.context.scene.unit_settings.scale_length = 1 / unit
    material = make_material(bpy, ("M_" if unreal else "") + name, textures)
    if unreal:
        root = add_mesh(bpy, "SM_" + name, meshes[0], material, unit)
        for number, (points, faces) in enumerate(shapes, 1):
            add_object(bpy, f"UCX_SM_{name}_{number:02d}", points * unit, faces, root)
    else:
        root = bpy.data.objects.new(name, None)
        bpy.context.scene.collection.objects.link(root)
        for level, item in enumerate(meshes):
            add_mesh(bpy, f"{name}_LOD{level}" if len(meshes) > 1 else f"{name}_Mesh", item, material, unit, root)
        for number, (points, faces) in enumerate(shapes, 1):
            add_object(bpy, f"{name}_Collider_{number:02d}", points, faces, root)
    bpy.ops.export_scene.fbx(filepath=str(path), object_types={"MESH", "EMPTY"}, mesh_smooth_type="FACE",
                             use_mesh_modifiers=False, add_leaf_bones=False, bake_anim=False, path_mode="RELATIVE",
                             axis_forward="-Z", axis_up="Y", bake_space_transform=not unreal,
                             apply_scale_options="FBX_SCALE_NONE" if unreal else "FBX_SCALE_ALL")


if __name__ == "__main__":
    write(**pickle.loads(Path(sys.argv[1]).read_bytes()))
