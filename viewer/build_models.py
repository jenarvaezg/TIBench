"""Build compact WebGL2-ready binary 3D miniature pack (`viewer/models/ti4_miniatures.bin`).

Downloads Twilight Imperium 4 unit OBJ meshes from TI4-Online/TI4-TTPG at a pinned
commit (`TI4_TTPG_COMMIT`; or reads cached local `.obj` files), normalizes orientation (+Z forward, +Y up,
base resting at Y=0), preserves hard/smooth sculpted normals, bakes geometric
crevice ambient occlusion & dry-brush ridge highlights into vertex shade, and
packs all 12 miniatures into a single fast-loading binary file (~600 KB).

Usage:
    uv run python viewer/build_models.py
"""

from __future__ import annotations

import json
import math
import struct
import urllib.request
from collections import defaultdict
from pathlib import Path

# Source pinned to an exact TI4-Online/TI4-TTPG commit (was the moving `main` branch). The committed
# viewer/models/ti4_miniatures.bin was verified to be byte-identical to a rebuild from this commit (its
# assets/Models/units/base were last changed upstream in d63698d, 2023-08-24; tokens in 2022).
# Attribution / licensing: see README ("Modelos 3D"). Upstream's LICENSE (Unlicense) states it applies ONLY to
# software and tooling, NOT to art assets, so no licence is asserted here for the meshes themselves.
TI4_TTPG_REPO = "TI4-Online/TI4-TTPG"
TI4_TTPG_COMMIT = "f5750930f0ed3283e15fc891af206eded2ebe739"
BASE_URL = f"https://raw.githubusercontent.com/{TI4_TTPG_REPO}/{TI4_TTPG_COMMIT}/assets/Models"

# (output_key, remote_rel_path, rotate_x_to_z, target_max_extent)
# target_max_extent normalizes each mesh's largest horizontal/vertical dimension
# to match relative tabletop miniature proportions cleanly.
MODEL_SPECS: list[tuple[str, str, bool, float]] = [
    ("flagship", "units/base/flagship.obj", True, 1.42),
    ("dreadnought", "units/base/dreadnought.obj", True, 1.24),
    ("carrier", "units/base/carrier.obj", True, 1.12),
    ("cruiser", "units/base/cruiser.obj", True, 1.06),
    ("destroyer", "units/base/destroyer.obj", True, 0.88),
    ("fighter", "units/base/fighter.obj", True, 0.56),
    ("infantry", "units/base/infantry.obj", False, 0.54),
    ("pds", "units/base/pds.obj", True, 0.58),
    ("space_dock", "units/base/spacedock.obj", False, 0.86),
    ("warsun", "units/base/warsun.obj", False, 1.08),
    ("commandToken", "tokens/player-command.obj", False, 0.50),
    ("wormhole", "tokens/wormhole.obj", False, 0.62),
]


def _normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if l < 1e-12:
        return (0.0, 1.0, 0.0)
    return (v[0] / l, v[1] / l, v[2] / l)


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def parse_and_process_obj(
    text: str,
    rotate_x_to_z: bool,
    target_extent: float,
) -> dict:
    raw_v: list[tuple[float, float, float]] = []
    raw_vn: list[tuple[float, float, float]] = []
    faces: list[list[tuple[int, int]]] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("v "):
            parts = line.split()
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            if rotate_x_to_z:
                # Right-handed +90 deg around Y: +X nose -> +Z forward, +Y stays up
                x, y, z = -z, y, x
            raw_v.append((x, y, z))
        elif line.startswith("vn "):
            parts = line.split()
            nx, ny, nz = float(parts[1]), float(parts[2]), float(parts[3])
            if rotate_x_to_z:
                nx, ny, nz = -nz, ny, nx
            raw_vn.append(_normalize((nx, ny, nz)))
        elif line.startswith("f "):
            toks = line.split()[1:]
            poly: list[tuple[int, int]] = []
            for tok in toks:
                seg = tok.split("/")
                vi = int(seg[0])
                vi = vi - 1 if vi > 0 else len(raw_v) + vi
                vni = -1
                if len(seg) >= 3 and seg[2]:
                    vni = int(seg[2])
                    vni = vni - 1 if vni > 0 else len(raw_vn) + vni
                poly.append((vi, vni))
            if len(poly) >= 3:
                faces.append(poly)

    if not raw_v or not faces:
        raise ValueError("Empty OBJ mesh")

    # Normalize coordinates: center X & Z, put min Y at 0.0, scale max extent to target_extent
    xs = [p[0] for p in raw_v]
    ys = [p[1] for p in raw_v]
    zs = [p[2] for p in raw_v]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    cx = (min_x + max_x) * 0.5
    cz = (min_z + max_z) * 0.5
    extent = max(max_x - min_x, max_y - min_y, max_z - min_z) or 1.0
    scale = target_extent / extent

    norm_v = [((p[0] - cx) * scale, (p[1] - min_y) * scale, (p[2] - cz) * scale) for p in raw_v]
    height = max((max_y - min_y) * scale, 1e-4)

    # Build vertex adjacency & averaged smooth normals over raw positions for cavity/ridge AO baking
    adj: list[set[int]] = [set() for _ in range(len(norm_v))]
    smooth_n: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(len(norm_v))]

    tris_raw: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[float, float, float]]] = []
    for poly in faces:
        a = poly[0]
        for k in range(1, len(poly) - 1):
            b = poly[k]
            c = poly[k + 1]
            pa, pb, pc = norm_v[a[0]], norm_v[b[0]], norm_v[c[0]]
            e1 = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
            e2 = (pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])
            fn_raw = _cross(e1, e2)
            area2 = math.sqrt(fn_raw[0] ** 2 + fn_raw[1] ** 2 + fn_raw[2] ** 2)
            if area2 < 1e-12:
                continue
            fn = (fn_raw[0] / area2, fn_raw[1] / area2, fn_raw[2] / area2)
            tris_raw.append((a, b, c, fn))

            ia, ib, ic = a[0], b[0], c[0]
            adj[ia].add(ib); adj[ia].add(ic)
            adj[ib].add(ia); adj[ib].add(ic)
            adj[ic].add(ia); adj[ic].add(ib)
            for idx in (ia, ib, ic):
                smooth_n[idx][0] += fn_raw[0]
                smooth_n[idx][1] += fn_raw[1]
                smooth_n[idx][2] += fn_raw[2]

    # Bake tabletop miniature wash (crevice darkening) + dry-brush ridge highlight per raw position
    pos_shade: list[float] = [1.0] * len(norm_v)
    mean_edge = max(target_extent * 0.04, 1e-3)
    for i, p in enumerate(norm_v):
        sn = _normalize((smooth_n[i][0], smooth_n[i][1], smooth_n[i][2]))
        nbrs = adj[i]
        curv = 0.0
        if nbrs:
            ax = ay = az = 0.0
            for nb in nbrs:
                q = norm_v[nb]
                ax += q[0]; ay += q[1]; az += q[2]
            inv_n = 1.0 / len(nbrs)
            dx = p[0] - ax * inv_n
            dy = p[1] - ay * inv_n
            dz = p[2] - az * inv_n
            # Positive dot => convex ridge/corner; negative => concave panel crease/recess
            curv = (dx * sn[0] + dy * sn[1] + dz * sn[2]) / mean_edge
            curv = max(-1.0, min(1.0, curv * 1.35))

        # Height AO (higher turrets/bridges slightly brighter, underside slightly darker)
        y_norm = p[1] / height
        height_ao = 0.84 + 0.24 * math.sqrt(max(0.0, min(1.0, y_norm)))
        # Subtle upward-facing boost + downward-facing shadow
        up_bias = 0.08 * sn[1]
        # Combine into miniature wash + dry-brush shade in [0.46, 1.38]
        s = height_ao + curv * 0.24 + up_bias
        pos_shade[i] = max(0.46, min(1.38, s))

    # Deduplicate (vi, normal_key) vertices while preserving crisp split normals
    vert_map: dict[tuple[int, int, int, int], int] = {}
    out_pos: list[tuple[float, float, float]] = []
    out_norm: list[tuple[float, float, float]] = []
    out_shade: list[float] = []
    out_idx: list[int] = []

    for a, b, c, fn in tris_raw:
        for vi, vni in (a, b, c):
            n = raw_vn[vni] if 0 <= vni < len(raw_vn) else fn
            # Quantize normal key so matching normals share vertices cleanly
            nk = (vi, int(round(n[0] * 127)), int(round(n[1] * 127)), int(round(n[2] * 127)))
            idx = vert_map.get(nk)
            if idx is None:
                idx = len(out_pos)
                vert_map[nk] = idx
                out_pos.append(norm_v[vi])
                out_norm.append(n)
                # Slightly sharpen edge shade if face normal differs from smooth normal (panel seam)
                sn = _normalize((smooth_n[vi][0], smooth_n[vi][1], smooth_n[vi][2]))
                seam = n[0] * sn[0] + n[1] * sn[1] + n[2] * sn[2]
                edge_boost = 0.07 if seam < 0.72 and n[1] > 0.2 else 0.0
                out_shade.append(max(0.42, min(1.42, pos_shade[vi] + edge_boost)))
            out_idx.append(idx)

    # Bounding box of normalized output positions for Int16 quantization
    oxs = [p[0] for p in out_pos]
    oys = [p[1] for p in out_pos]
    ozs = [p[2] for p in out_pos]
    bmin = (min(oxs), min(oys), min(ozs))
    bmax = (max(oxs), max(oys), max(ozs))
    bspan = (
        max(bmax[0] - bmin[0], 1e-6),
        max(bmax[1] - bmin[1], 1e-6),
        max(bmax[2] - bmin[2], 1e-6),
    )

    pos_bytes = bytearray(len(out_pos) * 6)
    norm_bytes = bytearray(len(out_pos) * 3)
    shade_bytes = bytearray(len(out_pos))

    for i, (p, n, s) in enumerate(zip(out_pos, out_norm, out_shade)):
        qx = int(round(((p[0] - bmin[0]) / bspan[0] * 2.0 - 1.0) * 32767))
        qy = int(round(((p[1] - bmin[1]) / bspan[1] * 2.0 - 1.0) * 32767))
        qz = int(round(((p[2] - bmin[2]) / bspan[2] * 2.0 - 1.0) * 32767))
        struct.pack_into("<hhh", pos_bytes, i * 6, max(-32767, min(32767, qx)), max(-32767, min(32767, qy)), max(-32767, min(32767, qz)))

        nx = int(round(max(-1.0, min(1.0, n[0])) * 127))
        ny = int(round(max(-1.0, min(1.0, n[1])) * 127))
        nz = int(round(max(-1.0, min(1.0, n[2])) * 127))
        struct.pack_into("<bbb", norm_bytes, i * 3, nx, ny, nz)

        # Map shade [0.35, 1.45] -> [0, 255]
        qs = int(round(max(0.0, min(1.0, (s - 0.35) / 1.10)) * 255))
        shade_bytes[i] = qs

    use_u32 = len(out_pos) > 65535
    if use_u32:
        idx_bytes = struct.pack(f"<{len(out_idx)}I", *out_idx)
    else:
        idx_bytes = struct.pack(f"<{len(out_idx)}H", *out_idx)

    return {
        "vertCount": len(out_pos),
        "indexCount": len(out_idx),
        "indexType": "u32" if use_u32 else "u16",
        "min": [round(v, 5) for v in bmin],
        "max": [round(v, 5) for v in bmax],
        "pos_bytes": bytes(pos_bytes),
        "norm_bytes": bytes(norm_bytes),
        "shade_bytes": bytes(shade_bytes),
        "idx_bytes": idx_bytes,
    }


def _pad4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def main() -> None:
    viewer_dir = Path(__file__).resolve().parent
    cache_dir = viewer_dir / "models" / "_src_obj"
    out_dir = viewer_dir / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    header_meshes: dict[str, dict] = {}
    payload = bytearray()

    for key, rel, rot_x_to_z, extent in MODEL_SPECS:
        local_obj = cache_dir / f"{key}.obj"
        if not local_obj.exists():
            url = f"{BASE_URL}/{rel}"
            print(f"Downloading {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "TIBench-ModelBuilder/1.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                local_obj.write_bytes(r.read())

        mesh = parse_and_process_obj(local_obj.read_text(encoding="utf-8", errors="ignore"), rot_x_to_z, extent)

        _pad4(payload)
        pos_off = len(payload)
        payload.extend(mesh["pos_bytes"])

        _pad4(payload)
        norm_off = len(payload)
        payload.extend(mesh["norm_bytes"])

        _pad4(payload)
        shade_off = len(payload)
        payload.extend(mesh["shade_bytes"])

        _pad4(payload)
        idx_off = len(payload)
        payload.extend(mesh["idx_bytes"])

        header_meshes[key] = {
            "vertCount": mesh["vertCount"],
            "indexCount": mesh["indexCount"],
            "indexType": mesh["indexType"],
            "min": mesh["min"],
            "max": mesh["max"],
            "posOffset": pos_off,
            "normOffset": norm_off,
            "shadeOffset": shade_off,
            "idxOffset": idx_off,
        }
        print(
            f"  {key:13s}: {mesh['vertCount']:5d} verts, {mesh['indexCount']//3:5d} tris, "
            f"bounds={[round(b-a, 3) for a, b in zip(mesh['min'], mesh['max'])]}"
        )

    header_obj = {
        "version": 1,
        "source": TI4_TTPG_REPO,
        "shadeMin": 0.35,
        "shadeRange": 1.10,
        "meshes": header_meshes,
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    pad_len = (4 - (len(header_bytes) % 4)) % 4
    header_padded = header_bytes + (b" " * pad_len)

    out_path = out_dir / "ti4_miniatures.bin"
    with out_path.open("wb") as f:
        f.write(b"TIM1")
        f.write(struct.pack("<I", len(header_padded)))
        f.write(header_padded)
        f.write(payload)

    print(f"\nWrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")

    # Remove temporary downloaded raw OBJ cache to keep repository lightweight
    for p in cache_dir.glob("*.obj"):
        p.unlink()
    try:
        cache_dir.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    main()
