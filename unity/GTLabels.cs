// GTLabels.cs
// Ground-truth class of whatever a ray hit, for scoring the live semantic map against Unity.
// Put it on the robot camera next to RGBDPublisher and drag it into RGBDPublisher's "Labels" field:
// RGBDPublisher then also publishes /camera/labels/image_raw (mono16, class id per pixel, same stamp as
// the depth) and /camera/labels/classes (std_msgs/String, JSON {id: name}).
//
// Where the class comes from, first match wins:
//   1. a TerrainClass component on the hit object or a parent (explicit, always wins)
//   2. the Terrain's painted layer at the hit point (terrain + terrainLayerToClass, like SceneCapture)
//   3. "nameRules" on the object's name, then its parents' names (lamp_pole_single_white -> pole)
//   4. "materialRules" on the material of the hit triangle (one big ground mesh: asphalt_* vs sideway_tile)
//   5. otherwise 0 = unlabelled (scored as void, not as an error)
// Rules are matched on lower-case names. A rule with "_" or a space matches anywhere in the name; a plain
// word matches the start of any word in the name ("tree" matches tree_1 and TREES, not street).
// The defaults cover the Versatile Studio city and the Megascans course; turn on reportUnlabelled to see,
// every 10 s, which names are hit most without a class and add rules for them.
// Step 4 needs the ray to hit a MeshCollider that uses the render mesh (CAR > Course > Add Colliders does
// that). A separate simplified collider (the city's city_part_collider) has no materials: turn it off if the
// render meshes have colliders, or the ground comes out unlabelled.
// Class ids default to the order of config/ontology.json (1..N), so names match the python side.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using UnityEngine;
using UnityEngine.Rendering;

public class GTLabels : MonoBehaviour
{
    [Serializable] public class ClassEntry { public int id; public string name; }
    [Serializable] public class Rule { public string match; public string className; }

    public List<ClassEntry> classes = Default(
        "dirt", "grass", "tree", "pole", "water", "sky", "vehicle", "asphalt", "building", "log", "person", "fence",
        "bush", "concrete", "barrier", "puddle", "mud", "rubble", "gravel", "rock", "bench", "car", "table", "sign",
        "door", "wall", "trash can");

    [Header("Terrain (optional)")]
    public Terrain terrain;
    [Tooltip("entry i = class NAME for terrain layer i (Paint Texture order)")]
    public List<string> terrainLayerToClass = new List<string>();

    [Header("Rules (lower-case match -> class name, first match wins)")]
    public List<Rule> nameRules = Rules(
        "robot", "", "a4wd", "",                                   // our own robot: never a class
        "concrete_block", "barrier", "barrier", "barrier", "barricade", "barrier",
        "lamp", "pole", "pole", "pole", "post", "pole",
        "hedge", "bush", "bush", "bush", "shrub", "bush",
        "tree", "tree", "bench", "bench", "fence", "fence", "table", "table",
        "car", "car", "vehicle", "vehicle", "truck", "vehicle", "bus", "vehicle",
        "person", "person", "human", "person", "pedestrian", "person", "character", "person",
        "sign", "sign", "trash", "trash can", "bin", "trash can", "door", "door",
        "rock", "rock", "boulder", "rock", "log", "log", "rubble", "rubble", "debris", "rubble",
        "puddle", "puddle", "water", "water", "mud", "mud", "gravel", "gravel", "dirt", "dirt", "grass", "grass",
        "house", "building", "building", "building", "office", "building", "factory", "building", "chimney", "building",
        "wall", "wall");
    public List<Rule> materialRules = Rules(
        "asphalt", "asphalt", "road", "asphalt",
        "sideway_tile", "concrete", "sidewalk", "concrete", "road_sideway", "concrete", "concrete", "concrete", "tile", "concrete",
        "highway_wall", "wall", "wall", "wall",
        "building", "building", "facade", "building", "highrise", "building", "window", "building",
        "vegetation", "bush", "grass", "grass", "dirt", "dirt", "mud", "mud", "gravel", "gravel", "puddle", "puddle",
        "water", "water", "rock", "rock", "bark", "tree", "leaf", "tree", "leaves", "tree");

    [Header("Debug")]
    public bool reportUnlabelled = true;

    Dictionary<string, int> idOf;
    Dictionary<Collider, int> byCollider = new Dictionary<Collider, int>();     // -1 = needs the material
    Dictionary<(int, int), int> byMaterial = new Dictionary<(int, int), int>(); // (renderer id, submesh)
    Dictionary<string, int> unlabelled = new Dictionary<string, int>();
    float[,,] alpha;
    float nextReport;

    static List<ClassEntry> Default(params string[] names) =>
        names.Select((n, i) => new ClassEntry { id = i + 1, name = n }).ToList();

    static List<Rule> Rules(params string[] kv)
    {
        var r = new List<Rule>();
        for (int i = 0; i + 1 < kv.Length; i += 2) r.Add(new Rule { match = kv[i], className = kv[i + 1] });
        return r;
    }

    void Init()
    {
        if (idOf != null) return;
        idOf = new Dictionary<string, int>();
        foreach (var c in classes) idOf[c.name.ToLowerInvariant()] = c.id;
        if (terrain != null)
        {
            var td = terrain.terrainData;
            alpha = td.GetAlphamaps(0, 0, td.alphamapWidth, td.alphamapHeight);
        }
    }

    int Id(string className)
    {
        if (string.IsNullOrEmpty(className)) return 0;
        return idOf.TryGetValue(className.ToLowerInvariant(), out int id) ? id : 0;
    }

    static bool Matches(string name, string rule)
    {
        if (rule.Contains("_") || rule.Contains(" ")) return name.Contains(rule);
        foreach (var w in name.Split(new[] { '_', ' ', '-', '.', '(', ')' }, StringSplitOptions.RemoveEmptyEntries))
            if (w.StartsWith(rule)) return true;
        return false;
    }

    // returns the class name the rule gives, null if no rule matched ("" = matched, deliberately no class)
    static string Apply(List<Rule> rules, string name)
    {
        name = name.ToLowerInvariant();
        foreach (var r in rules)
            if (!string.IsNullOrEmpty(r.match) && Matches(name, r.match.ToLowerInvariant())) return r.className ?? "";
        return null;
    }

    public string ClassesJson()
    {
        Init();
        var sb = new StringBuilder("{");
        for (int i = 0; i < classes.Count; i++)
            sb.Append($"\"{classes[i].id}\": \"{classes[i].name}\"").Append(i < classes.Count - 1 ? ", " : "");
        return sb.Append("}").ToString();
    }

    public int ClassAt(RaycastHit hit)
    {
        Init();
        var col = hit.collider;
        if (col == null) return 0;
        if (col is TerrainCollider && alpha != null)
        {
            var td = terrain.terrainData;
            Vector3 p = hit.point - terrain.transform.position;
            int ax = Mathf.Clamp(Mathf.RoundToInt(p.x / td.size.x * (td.alphamapWidth - 1)), 0, td.alphamapWidth - 1);
            int az = Mathf.Clamp(Mathf.RoundToInt(p.z / td.size.z * (td.alphamapHeight - 1)), 0, td.alphamapHeight - 1);
            int best = 0; float bw = -1f;
            for (int l = 0; l < alpha.GetLength(2); l++)
                if (alpha[az, ax, l] > bw) { bw = alpha[az, ax, l]; best = l; }
            return best < terrainLayerToClass.Count ? Id(terrainLayerToClass[best]) : 0;
        }
        if (!byCollider.TryGetValue(col, out int id))
        {
            id = -1;
            var tc = col.GetComponentInParent<TerrainClass>();
            if (tc != null) id = tc.classId;
            else
                for (var t = col.transform; t != null; t = t.parent)
                {
                    var c = Apply(nameRules, t.name);
                    if (c != null) { id = Id(c); break; }
                }
            byCollider[col] = id;
        }
        if (id >= 0) return id;
        return MaterialClass(hit, col);
    }

    int MaterialClass(RaycastHit hit, Collider col)
    {
        var mc = col as MeshCollider;
        var rend = col.GetComponent<Renderer>();
        var mf = col.GetComponent<MeshFilter>();
        if (rend == null)
        {
            Unlabelled(col.name + " (collider without renderer)");
            return 0;
        }
        int sub = 0;
        if (mc != null && mf != null && mc.sharedMesh == mf.sharedMesh && hit.triangleIndex >= 0)
        {
            var mesh = mc.sharedMesh;
            int idx = hit.triangleIndex * 3;
            for (int s = 0; s < mesh.subMeshCount; s++)
            {
                var d = mesh.GetSubMesh(s);
                if (d.topology == MeshTopology.Triangles && idx >= d.indexStart && idx < d.indexStart + d.indexCount) { sub = s; break; }
            }
        }
        else if (rend.sharedMaterials.Length > 1)
        {
            Unlabelled(col.name + " (collider mesh != render mesh, several materials)");
            return 0;
        }
        var key = (rend.GetInstanceID(), sub);
        if (!byMaterial.TryGetValue(key, out int id))
        {
            var mats = rend.sharedMaterials;
            var m = sub < mats.Length ? mats[sub] : null;
            var c = m != null ? Apply(materialRules, m.name) : null;
            id = c != null ? Id(c) : 0;
            byMaterial[key] = id;
        }
        if (id == 0)
        {
            var mats = rend.sharedMaterials;
            Unlabelled(col.name + " / " + (sub < mats.Length && mats[sub] != null ? mats[sub].name : "no material"));
        }
        return id;
    }

    void Unlabelled(string what)
    {
        if (!reportUnlabelled) return;
        unlabelled.TryGetValue(what, out int n);
        unlabelled[what] = n + 1;
        if (Time.realtimeSinceStartup < nextReport) return;
        nextReport = Time.realtimeSinceStartup + 10f;
        var top = unlabelled.OrderByDescending(kv => kv.Value).Take(8).Select(kv => $"{kv.Key}: {kv.Value}");
        Debug.Log("GTLabels: most-hit unlabelled (object / material: rays). Add nameRules/materialRules or a TerrainClass:\n  "
                  + string.Join("\n  ", top));
        unlabelled.Clear();
    }
}
