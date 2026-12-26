# Game Export for Modly

A [Modly](https://github.com/lightningpixel/modly) process extension that turns a mesh into a folder ready to drop into
Unreal Engine, Unity or Godot: real size, pivot at the feet, simple collision, and textures packed the way the engine
expects. It runs on the CPU.

## Install

Modly > Models > *Install from GitHub*, with this repository's URL. The FBX files are written by Blender's Python module,
installed with the extension (about 330 MB). Blender itself is not needed.

## Use

Place it last: `... -> Texture Mesh -> Normal Bake -> Game Export -> Add to Scene`

A character rigged by [Auto Rig](https://github.com/rokals/modly-auto-rig) keeps its bones: Unreal gets `SK_<name>.fbx`, a
skeletal mesh. It has no collision then, since engines use a capsule or a physics asset for characters. The bones of
[Eye Rig](https://github.com/rokals/modly-eye-rig) keep their axes, so that eyelids close the right way.

The files go to the `Exports` folder of the Modly workspace; the node's log gives the full path.

| Setting | |
|---|---|
| Engine | Unreal Engine, Unity, Godot, or all three. |
| Name | Exporting again under the same name replaces the files. |
| Size (cm), Size Is The | Height for a character, longest side for a bed or a sword. |
| Turn | TRELLIS.2 models come out backwards, hence the half turn by default. |
| Pivot | Bottom centre, or centre. |
| Collision | Several convex parts (12 at most), one hull, a box, or none. |
| Extra LODs (Unity) | 50 %, 25 % then 10 % of the triangles, with the same textures. |

## Unreal Engine

`Exports/Unreal/<name>`: `SM_<name>.fbx` with its `UCX_` collision, and the textures.

1. Drag the folder's files into the Content Browser.
2. `T_<name>_ORM`: untick *sRGB*, then plug R, G and B into Ambient Occlusion, Roughness and Metallic. FBX does not carry
   this link. The normal map is already in DirectX format: leave *Flip Green Channel* off.
3. For LODs, choose an *LOD Group* in the Static Mesh editor, or enable Nanite.

## Unity

`Exports/Unity/Modly`: drag this folder into `Assets`. The model holds `_LOD0`, `_LOD1`... so Unity creates the LOD Group.
`Editor/ModlyImport.cs` sets up the normal map and turns the collision parts into Mesh Colliders; it only touches files
inside a folder named `Modly`. Assign `_MetallicSmoothness` in the material's Metallic slot.

## Godot 4

`Exports/Godot/<name>`: one GLB. Godot creates the materials, the collision (`-convcolonly` nodes) and the LODs by itself.

## Limits

Animations are not exported.

## Tests

`python -m pytest tests`

## License

GPL-3.0
