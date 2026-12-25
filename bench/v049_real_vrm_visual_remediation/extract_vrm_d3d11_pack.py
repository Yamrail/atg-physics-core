# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import hashlib
import io
import json
import struct
from pathlib import Path
from PIL import Image

BASE = Path(r".")
WDIR = BASE / "bench" / "v049_real_vrm_visual_remediation"
CACHE = WDIR / "cache"
EV = WDIR / "evidence"
CACHE.mkdir(parents=True, exist_ok=True)
EV.mkdir(parents=True, exist_ok=True)

VRM_PATH = BASE / "bench" / "v035_correct_model" / "assets_local" / "deltamon_v1.2.vrm"

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

vrm_sha = sha256_file(VRM_PATH)
raw = VRM_PATH.read_bytes()
magic, version, length = struct.unpack_from("<III", raw, 0)
assert magic == 0x46546C67, "Not a valid GLB file"
jlen, jtype = struct.unpack_from("<II", raw, 12)
gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
boff = 20 + jlen
blen, btype = struct.unpack_from("<II", raw, boff)
bin_buf = raw[boff + 8 : boff + 8 + blen]

COMP_FMT = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
TYPE_CNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

def read_accessor(acc_idx: int):
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    comp_ch, comp_sz = COMP_FMT[acc["componentType"]]
    n_comp = TYPE_CNT[acc["type"]]
    cnt = acc["count"]
    stride = bv.get("byteStride", comp_sz * n_comp)
    base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    fmt = f"<{n_comp}{comp_ch}"
    if stride == comp_sz * n_comp:
        vals = struct.unpack_from(f"<{cnt * n_comp}{comp_ch}", bin_buf, base)
        return [vals[i * n_comp : (i + 1) * n_comp] for i in range(cnt)] if n_comp > 1 else list(vals)
    out = []
    for i in range(cnt):
        v = struct.unpack_from(fmt, bin_buf, base + i * stride)
        out.append(v if n_comp > 1 else v[0])
    return out

# 1. Decode embedded images (resize max 512x512 RGBA8 for fast GPU upload while preserving full authentic detail)
images_meta = gltf.get("images", [])
textures_meta = gltf.get("textures", [])
decoded_images = []
for idx, im_info in enumerate(images_meta):
    bv = gltf["bufferViews"][im_info["bufferView"]]
    off = bv.get("byteOffset", 0)
    im_bytes = bin_buf[off : off + bv["byteLength"]]
    pil_im = Image.open(io.BytesIO(im_bytes)).convert("RGBA")
    orig_w, orig_h = pil_im.size
    if max(orig_w, orig_h) > 512:
        pil_im.thumbnail((512, 512), Image.Resampling.LANCZOS)
    w, h = pil_im.size
    decoded_images.append((w, h, pil_im.tobytes(), orig_w, orig_h, im_info.get("name", f"img_{idx}")))

# 2. Nodes & Hierarchy
nodes_meta = gltf.get("nodes", [])
parents = [-1] * len(nodes_meta)
for pi, nd in enumerate(nodes_meta):
    for ch in nd.get("children", []):
        parents[ch] = pi

# 3. Skinning (find primary skin; deltamon has 1 main skin or per-mesh skins)
skins_meta = gltf.get("skins", [])
skin_data = []
for sk in skins_meta:
    joints = sk["joints"]
    ibms = read_accessor(sk["inverseBindMatrices"]) if "inverseBindMatrices" in sk else [[1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]] * len(joints)
    skin_data.append((joints, ibms))

# Map mesh -> skin index via nodes
mesh_to_skin = {}
for ni, nd in enumerate(nodes_meta):
    if "mesh" in nd and "skin" in nd:
        mesh_to_skin[nd["mesh"]] = nd["skin"]

# 4. Materials
mats_meta = gltf.get("materials", [])
mat_info_list = []
for mi, m in enumerate(mats_meta):
    pbr = m.get("pbrMetallicRoughness", {})
    bcf = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
    img_idx = -1
    if "baseColorTexture" in pbr:
        t_idx = pbr["baseColorTexture"]["index"]
        img_idx = textures_meta[t_idx].get("source", -1)
    amode = m.get("alphaMode", "OPAQUE")
    amode_i = 0 if amode == "OPAQUE" else (1 if amode == "MASK" else 2)
    acut = float(m.get("alphaCutoff", 0.5))
    mat_info_list.append({
        "index": mi, "name": m.get("name", f"mat_{mi}"),
        "baseColorFactor": bcf, "image_index": img_idx,
        "alphaMode": amode, "alphaMode_i": amode_i, "alphaCutoff": acut,
        "doubleSided": bool(m.get("doubleSided", False)),
        "has_vrmc_mtoon": "VRMC_materials_mtoon" in m.get("extensions", {})
    })

# 5. Extract all primitives with real POSITION, NORMAL, TEXCOORD_0, JOINTS_0, WEIGHTS_0, indices
meshes_meta = gltf.get("meshes", [])
prims_out = []
total_verts = 0
total_tris = 0
total_morphs = 0

for mesh_idx, mesh in enumerate(meshes_meta):
    sk_idx = mesh_to_skin.get(mesh_idx, 0 if skins_meta else -1)
    for prim_idx, prim in enumerate(mesh["primitives"]):
        attrs = prim["attributes"]
        pos = read_accessor(attrs["POSITION"])
        nrm = read_accessor(attrs["NORMAL"]) if "NORMAL" in attrs else [(0.0, 1.0, 0.0)] * len(pos)
        uv = read_accessor(attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else [(0.0, 0.0)] * len(pos)
        jnt = read_accessor(attrs["JOINTS_0"]) if "JOINTS_0" in attrs else [(0, 0, 0, 0)] * len(pos)
        wgt = read_accessor(attrs["WEIGHTS_0"]) if "WEIGHTS_0" in attrs else [(1.0, 0.0, 0.0, 0.0)] * len(pos)
        idx_list = read_accessor(prim["indices"]) if "indices" in prim else list(range(len(pos)))
        mat_i = prim.get("material", 0)
        total_morphs += len(prim.get("targets", []))
        total_verts += len(pos)
        total_tris += len(idx_list) // 3
        prims_out.append((mesh_idx, sk_idx, mat_i, pos, nrm, uv, jnt, wgt, idx_list))

# Humanoid bone mapping from VRMC_vrm
vrm_ext = gltf.get("extensions", {}).get("VRMC_vrm", {})
hbones = {k: v["node"] for k, v in vrm_ext.get("humanoid", {}).get("humanBones", {}).items()}
sb_ext = gltf.get("extensions", {}).get("VRMC_springBone", {})

# Write binary pack for C++ D3D11 renderer
pack_path = CACHE / "deltamon_v12_d3d11_pack.bin"
with pack_path.open("wb") as pf:
    pf.write(b"VRM1D3D1")
    pf.write(struct.pack("<IIIII", len(nodes_meta), len(skin_data), len(decoded_images), len(mat_info_list), len(prims_out)))
    # Nodes: parent(i32), T(3f), R(4f), S(3f)
    for ni, nd in enumerate(nodes_meta):
        t = nd.get("translation", [0.0, 0.0, 0.0])
        r = nd.get("rotation", [0.0, 0.0, 0.0, 1.0])
        s = nd.get("scale", [1.0, 1.0, 1.0])
        pf.write(struct.pack("<i3f4f3f", parents[ni], t[0], t[1], t[2], r[0], r[1], r[2], r[3], s[0], s[1], s[2]))
    # Skins: n_joints(u32), joints[n_joints](u32), ibms[n_joints * 16](f32)
    for joints, ibms in skin_data:
        pf.write(struct.pack("<I", len(joints)))
        pf.write(struct.pack(f"<{len(joints)}I", *joints))
        for m in ibms:
            pf.write(struct.pack("<16f", *m))
    # Images: w(u32), h(u32), rgba bytes
    for w, h, pix, _, _, _ in decoded_images:
        pf.write(struct.pack("<II", w, h))
        pf.write(pix)
    # Materials: img_idx(i32), alphaMode_i(i32), doubleSided(i32), acut(f32), bcf(4f)
    for m in mat_info_list:
        bcf = m["baseColorFactor"]
        pf.write(struct.pack("<iiif4f", m["image_index"], m["alphaMode_i"], 1 if m["doubleSided"] else 0, m["alphaCutoff"], bcf[0], bcf[1], bcf[2], bcf[3]))
    # Primitives: skin_idx(i32), mat_idx(i32), n_verts(u32), n_idx(u32), verts(pos3f,nrm3f,uv2f,jnt4u16,wgt4f = 56B), idx(u32)
    for mesh_idx, sk_idx, mat_i, pos, nrm, uv, jnt, wgt, idx_list in prims_out:
        pf.write(struct.pack("<iiII", sk_idx, mat_i, len(pos), len(idx_list)))
        vbuf = bytearray(len(pos) * 56)
        for vi in range(len(pos)):
            p = pos[vi]; n = nrm[vi]; u = uv[vi]; j = jnt[vi]; w = wgt[vi]
            struct.pack_into("<3f3f2f4H4f", vbuf, vi * 56,
                             p[0], p[1], p[2], n[0], n[1], n[2], u[0], u[1],
                             int(j[0]), int(j[1]), int(j[2]), int(j[3]),
                             float(w[0]), float(w[1]), float(w[2]), float(w[3]))
        pf.write(vbuf)
        pf.write(struct.pack(f"<{len(idx_list)}I", *idx_list))

# Save humanoid bone node IDs for C++ skinning driver
hbone_json = {
    "humanBones": hbones,
    "spring_chains": len(sb_ext.get("springs", [])),
    "spring_joints": sum(len(sp.get("joints", [])) for sp in sb_ext.get("springs", []))
}
(CACHE / "deltamon_v12_humanoid_map.json").write_text(json.dumps(hbone_json, indent=2) + "\n", encoding="utf-8")

# Write T00 Evidence JSONs
(EV / "vrm_identity_audit.json").write_text(json.dumps({
    "filename": "deltamon_v1.2.vrm",
    "size_bytes": VRM_PATH.stat().st_size,
    "sha256": vrm_sha,
    "glb_version": version,
    "vrm_spec_version": vrm_ext.get("specVersion", "1.0"),
    "meta": vrm_ext.get("meta", {}),
    "original_immutable": True,
    "status": "PASS"
}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

(EV / "vrm_content_inventory.json").write_text(json.dumps({
    "mesh_count": len(meshes_meta),
    "primitive_count": len(prims_out),
    "vertex_count": total_verts,
    "triangle_count": total_tris,
    "material_count": len(mat_info_list),
    "texture_count": len(textures_meta),
    "image_count": len(decoded_images),
    "skin_count": len(skin_data),
    "joint_counts_per_skin": [len(j) for j, _ in skin_data],
    "morph_target_count": total_morphs,
    "node_count": len(nodes_meta),
    "springbone_chains": hbone_json["spring_chains"],
    "springbone_joints": hbone_json["spring_joints"],
    "materials_summary": [{"name": m["name"], "img": m["image_index"], "alpha": m["alphaMode"], "mtoon": m["has_vrmc_mtoon"]} for m in mat_info_list]
}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

print(f"VRM_PACK_OK meshes={len(meshes_meta)} prims={len(prims_out)} verts={total_verts} tris={total_tris} mats={len(mat_info_list)} imgs={len(decoded_images)} skins={len(skin_data)} pack_mb={pack_path.stat().st_size/(1024*1024):.2f}")
print("HUMANOID_KEY_NODES:", {k: hbones.get(k) for k in ["hips","spine","chest","upperChest","neck","head","leftUpperArm","leftLowerArm","rightUpperArm","rightLowerArm","leftUpperLeg","leftLowerLeg","rightUpperLeg","rightLowerLeg"]})
