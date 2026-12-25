// Applies to the models and textures placed in a folder named "Modly".
using UnityEditor;
using UnityEngine;

public class ModlyImport : AssetPostprocessor
{
    bool Ours => assetPath.Contains("/Modly/");

    void OnPreprocessTexture()
    {
        if (!Ours) return;
        var importer = (TextureImporter)assetImporter;
        var file = System.IO.Path.GetFileNameWithoutExtension(assetPath);
        if (file.EndsWith("_Normal")) importer.textureType = TextureImporterType.NormalMap;
        if (file.EndsWith("_MetallicSmoothness")) importer.sRGBTexture = false;
    }

    void OnPostprocessModel(GameObject root)
    {
        if (!Ours) return;
        foreach (var filter in root.GetComponentsInChildren<MeshFilter>(true))
        {
            if (!filter.name.Contains("_Collider_")) continue;
            var part = filter.gameObject;
            var shape = part.AddComponent<MeshCollider>();
            shape.sharedMesh = filter.sharedMesh;
            shape.convex = true;
            Object.DestroyImmediate(part.GetComponent<MeshRenderer>());
            Object.DestroyImmediate(filter);
        }
    }
}
