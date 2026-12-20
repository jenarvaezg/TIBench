// 3D Miniature Asset Loader:
// - Loads the compact built-in TI4 binary miniature pack (`./models/ti4_miniatures.bin`)
// - Parses user-supplied Binary/ASCII `.stl` and Wavefront `.obj` models (Thingiverse / Printables!)
// - Auto-normalizes scale, orientation (Z-up 3D-printing STLs -> Y-up WebGL), and bakes crevice AO shading
// - Persists custom global & per-faction STL/OBJ overrides in IndexedDB

export const UNIT_SLOTS = [
  { key: "flagship", label: "Flagship", targetExtent: 1.42, defaultScale: 0.42 },
  { key: "dreadnought", label: "Dreadnought", targetExtent: 1.24, defaultScale: 0.36 },
  { key: "carrier", label: "Carrier", targetExtent: 1.12, defaultScale: 0.34 },
  { key: "cruiser", label: "Cruiser", targetExtent: 1.06, defaultScale: 0.31 },
  { key: "destroyer", label: "Destroyer", targetExtent: 0.88, defaultScale: 0.29 },
  { key: "fighter", label: "Fighter", targetExtent: 0.56, defaultScale: 0.24 },
  { key: "infantry", label: "Infantry", targetExtent: 0.54, defaultScale: 0.46 },
  { key: "pds", label: "PDS", targetExtent: 0.58, defaultScale: 0.44 },
  { key: "space_dock", label: "Space Dock", targetExtent: 0.86, defaultScale: 0.46 },
  { key: "warsun", label: "War Sun", targetExtent: 1.08, defaultScale: 0.36 },
  { key: "commandToken", label: "Command Token", targetExtent: 0.50, defaultScale: 0.72 },
];

export const UNIT_SLOT_MAP = Object.fromEntries(UNIT_SLOTS.map(s => [s.key, s]));

// Verified Thingiverse & Printables references for custom STL/OBJ fleets
export const COMMUNITY_MODEL_REFERENCES = [
  {
    group: "Flotas Custom por Facción (Thingiverse — CC BY)",
    author: "wastewolf",
    desc: "Naves únicas diseñadas a medida para cada una de las 6 facciones de TI4-Bench (descarga el .zip en Thingiverse y arrastra cualquier .stl aquí).",
    items: [
      { faction: "sol", title: "Federation of Sol Custom Ships", url: "https://www.thingiverse.com/thing:4594248" },
      { faction: "hacan", title: "Emirates of Hacan Custom Ships", url: "https://www.thingiverse.com/thing:4638708" },
      { faction: "barony", title: "Barony of Letnev Custom Ships", url: "https://www.thingiverse.com/thing:4594260" },
      { faction: "jol_nar", title: "Universities of Jol-Nar Custom Ships", url: "https://www.thingiverse.com/thing:4638743" },
      { faction: "sardakk", title: "Sardakk N'orr Custom Ships", url: "https://www.thingiverse.com/thing:4654522" },
      { faction: "xxcha", title: "Xxcha Kingdom Custom Ships", url: "https://www.thingiverse.com/thing:4599981" },
    ],
  },
  {
    group: "Sets Completos TI4 Clásicos (Thingiverse & Printables)",
    author: "Saunick / EKWorks",
    desc: "Replicas de alta precisión CAD listas para impresión 3D y compatibles 100% con el cargador STL.",
    items: [
      { title: "Saunick — TI4 Ship Models (Thingiverse, CC BY)", url: "https://www.thingiverse.com/thing:4191414" },
      { title: "EKWorks — Flagship (Printables, Public Domain)", url: "https://www.printables.com/model/296269-twilight-imperium-flagship" },
      { title: "EKWorks — Dreadnought (Printables, Public Domain)", url: "https://www.printables.com/model/296259-twilight-imperium-dreadnaught-unit" },
      { title: "EKWorks — Carrier (Printables, Public Domain)", url: "https://www.printables.com/model/296254-twilight-imperium-carrier-unit" },
      { title: "EKWorks — Cruiser (Printables, Public Domain)", url: "https://www.printables.com/model/296257-twilight-imperium-cruiser-unit" },
      { title: "EKWorks — Destroyer (Printables, Public Domain)", url: "https://www.printables.com/model/296258-twilight-imperium-destroyer-unit" },
      { title: "EKWorks — Fighter (Printables, Public Domain)", url: "https://www.printables.com/model/296260-twilight-imperium-fighter-unit" },
      { title: "EKWorks — Ground Trooper (Printables, Public Domain)", url: "https://www.printables.com/model/296252-twilight-imperium-ground-trooper" },
      { title: "EKWorks — PDS (Printables, Public Domain)", url: "https://www.printables.com/model/296261-twilight-imperium-pds" },
      { title: "EKWorks — Space Dock (Printables, Public Domain)", url: "https://www.printables.com/model/296270-twilight-imperium-spacedock" },
      { title: "EKWorks — War Sun (Printables, Public Domain)", url: "https://www.printables.com/model/296262-twilight-imperium-warsun" },
    ],
  },
];

// ---------------------------------------------------------------------------
// 1. Built-in Compact Binary Miniature Pack Loader (`TIM1`)
// ---------------------------------------------------------------------------

export async function loadBuiltInMiniaturePack(url = "./models/ti4_miniatures.bin") {
  const resp = await fetch(url, { cache: "no-store" });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
  const buf = await resp.arrayBuffer();
  return decodeMiniaturePack(buf);
}

export function decodeMiniaturePack(arrayBuffer) {
  const dv = new DataView(arrayBuffer);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== "TIM1") throw new Error(`Invalid miniature pack magic: ${magic}`);
  const headerLen = dv.getUint32(4, true);
  const headerJson = new TextDecoder().decode(new Uint8Array(arrayBuffer, 8, headerLen));
  const header = JSON.parse(headerJson);
  const payloadBase = 8 + headerLen;
  const shadeMin = header.shadeMin ?? 0.35;
  const shadeRange = header.shadeRange ?? 1.10;

  const meshes = {};
  for (const [key, m] of Object.entries(header.meshes || {})) {
    const vCount = m.vertCount;
    const iCount = m.indexCount;
    const positions = new Float32Array(vCount * 3);
    const normals = new Float32Array(vCount * 3);
    const shades = new Float32Array(vCount);

    const qPos = new Int16Array(arrayBuffer, payloadBase + m.posOffset, vCount * 3);
    const qNorm = new Int8Array(arrayBuffer, payloadBase + m.normOffset, vCount * 3);
    const qShade = new Uint8Array(arrayBuffer, payloadBase + m.shadeOffset, vCount);

    const minX = m.min[0], minY = m.min[1], minZ = m.min[2];
    const spanX = m.max[0] - minX, spanY = m.max[1] - minY, spanZ = m.max[2] - minZ;

    for (let i = 0; i < vCount; i++) {
      const i3 = i * 3;
      positions[i3 + 0] = minX + ((qPos[i3 + 0] / 32767) * 0.5 + 0.5) * spanX;
      positions[i3 + 1] = minY + ((qPos[i3 + 1] / 32767) * 0.5 + 0.5) * spanY;
      positions[i3 + 2] = minZ + ((qPos[i3 + 2] / 32767) * 0.5 + 0.5) * spanZ;

      const nx = qNorm[i3 + 0] / 127;
      const ny = qNorm[i3 + 1] / 127;
      const nz = qNorm[i3 + 2] / 127;
      const nl = Math.hypot(nx, ny, nz) || 1;
      normals[i3 + 0] = nx / nl;
      normals[i3 + 1] = ny / nl;
      normals[i3 + 2] = nz / nl;

      shades[i] = shadeMin + (qShade[i] / 255) * shadeRange;
    }

    const indices = m.indexType === "u32"
      ? new Uint32Array(arrayBuffer.slice(payloadBase + m.idxOffset, payloadBase + m.idxOffset + iCount * 4))
      : new Uint16Array(arrayBuffer.slice(payloadBase + m.idxOffset, payloadBase + m.idxOffset + iCount * 2));

    meshes[key] = {
      positions,
      normals,
      shades,
      indices,
      meta: {
        source: header.source || "TI4-TTPG",
        verts: vCount,
        tris: Math.floor(iCount / 3),
        bounds: [spanX, spanY, spanZ],
      },
    };
  }
  return meshes;
}

// ---------------------------------------------------------------------------
// 2. Client-side STL (Binary + ASCII) and OBJ Parser + Normalizer + AO Baker
// ---------------------------------------------------------------------------

function normalizeAndShadeGeometry(rawPos, rawNorm, rawIndices, options = {}) {
  const {
    targetExtent = 1.15,
    upAxis = "z", // "z" is standard for Thingiverse/Printables 3D printing STLs; "y" for game OBJs
    yawSteps = 0, // 0, 1, 2, 3 (multiples of 90 deg around Y)
    scaleMult = 1.0,
    sourceName = "custom",
  } = options;

  const vCount = Math.floor(rawPos.length / 3);
  if (vCount === 0) throw new Error("El modelo 3D no contiene vértices.");

  const pos = new Float32Array(rawPos.length);
  const norm = new Float32Array(rawNorm.length);

  // Step 1: Axis conversion (Z-up -> Y-up via -90 deg around X: (x, y, z) -> (x, z, -y))
  // followed by yawSteps * 90 deg around Y
  const yaw = ((yawSteps % 4) + 4) % 4;
  const rotY = (x, y, z) => {
    if (yaw === 1) return [-z, y, x];
    if (yaw === 2) return [-x, y, -z];
    if (yaw === 3) return [z, y, -x];
    return [x, y, z];
  };

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let i = 0; i < vCount; i++) {
    const i3 = i * 3;
    let x = rawPos[i3 + 0], y = rawPos[i3 + 1], z = rawPos[i3 + 2];
    let nx = rawNorm[i3 + 0], ny = rawNorm[i3 + 1], nz = rawNorm[i3 + 2];

    if (upAxis === "z") {
      const ty = y; y = z; z = -ty;
      const tny = ny; ny = nz; nz = -tny;
    }
    [x, y, z] = rotY(x, y, z);
    [nx, ny, nz] = rotY(nx, ny, nz);

    pos[i3 + 0] = x; pos[i3 + 1] = y; pos[i3 + 2] = z;
    const nl = Math.hypot(nx, ny, nz) || 1;
    norm[i3 + 0] = nx / nl; norm[i3 + 1] = ny / nl; norm[i3 + 2] = nz / nl;

    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }

  // Step 2: Center XZ, rest base at Y=0, scale max extent -> targetExtent * scaleMult
  const cx = (minX + maxX) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const extent = Math.max(maxX - minX, maxY - minY, maxZ - minZ) || 1.0;
  const sc = (targetExtent * scaleMult) / extent;
  const height = Math.max((maxY - minY) * sc, 1e-4);
  const maxHorizR = Math.max(Math.hypot((maxX - minX) * 0.5, (maxZ - minZ) * 0.5) * sc, 1e-4);

  const shades = new Float32Array(vCount);
  for (let i = 0; i < vCount; i++) {
    const i3 = i * 3;
    const x = (pos[i3 + 0] - cx) * sc;
    const y = (pos[i3 + 1] - minY) * sc;
    const z = (pos[i3 + 2] - cz) * sc;
    pos[i3 + 0] = x; pos[i3 + 1] = y; pos[i3 + 2] = z;

    // Fast geometric wash + highlight shading for instant tabletop miniature readability
    const yNorm = Math.max(0, Math.min(1, y / height));
    const rNorm = Math.min(1, Math.hypot(x, z) / maxHorizR);
    const ny = norm[i3 + 1];
    // Upward & raised details catch highlights; deep recessed interior faces stay darker
    const hShade = 0.78 + 0.30 * Math.sqrt(yNorm);
    const radAo = 0.90 + 0.14 * rNorm;
    const dirBoost = ny * 0.14;
    shades[i] = Math.max(0.45, Math.min(1.38, hShade * radAo + dirBoost));
  }

  let indices = rawIndices;
  if (!indices) {
    indices = vCount > 65535 ? new Uint32Array(vCount) : new Uint16Array(vCount);
    for (let i = 0; i < vCount; i++) indices[i] = i;
  }

  return {
    positions: pos,
    normals: norm,
    shades,
    indices,
    meta: {
      source: sourceName,
      verts: vCount,
      tris: Math.floor(indices.length / 3),
      bounds: [(maxX - minX) * sc, (maxY - minY) * sc, (maxZ - minZ) * sc],
    },
  };
}

export function parseSTL(arrayBuffer, options = {}) {
  const bytes = new Uint8Array(arrayBuffer);
  const dv = new DataView(arrayBuffer);

  // Detect Binary vs ASCII STL reliably
  let isBinary = false;
  if (bytes.byteLength >= 84) {
    const triCount = dv.getUint32(80, true);
    if (84 + triCount * 50 === bytes.byteLength) {
      isBinary = true;
    }
  }

  if (isBinary) {
    const triCount = dv.getUint32(80, true);
    const vCount = triCount * 3;
    const rawPos = new Float32Array(vCount * 3);
    const rawNorm = new Float32Array(vCount * 3);
    let off = 84;
    for (let t = 0; t < triCount; t++) {
      let nx = dv.getFloat32(off, true);
      let ny = dv.getFloat32(off + 4, true);
      let nz = dv.getFloat32(off + 8, true);

      const ax = dv.getFloat32(off + 12, true), ay = dv.getFloat32(off + 16, true), az = dv.getFloat32(off + 20, true);
      const bx = dv.getFloat32(off + 24, true), by = dv.getFloat32(off + 28, true), bz = dv.getFloat32(off + 32, true);
      const cx = dv.getFloat32(off + 36, true), cy = dv.getFloat32(off + 40, true), cz = dv.getFloat32(off + 44, true);

      // Recompute face normal if missing/degenerate
      if (Math.hypot(nx, ny, nz) < 1e-5) {
        const ux = bx - ax, uy = by - ay, uz = bz - az;
        const vx = cx - ax, vy = cy - ay, vz = cz - az;
        nx = uy * vz - uz * vy;
        ny = uz * vx - ux * vz;
        nz = ux * vy - uy * vx;
      }

      const b = t * 9;
      rawPos[b + 0] = ax; rawPos[b + 1] = ay; rawPos[b + 2] = az;
      rawPos[b + 3] = bx; rawPos[b + 4] = by; rawPos[b + 5] = bz;
      rawPos[b + 6] = cx; rawPos[b + 7] = cy; rawPos[b + 8] = cz;
      for (let k = 0; k < 9; k += 3) {
        rawNorm[b + k + 0] = nx; rawNorm[b + k + 1] = ny; rawNorm[b + k + 2] = nz;
      }
      off += 50;
    }
    return normalizeAndShadeGeometry(rawPos, rawNorm, null, { upAxis: "z", ...options });
  }

  // ASCII STL fallback
  const text = new TextDecoder().decode(bytes);
  const posArr = [];
  const normArr = [];
  let curN = [0, 1, 0];
  let triVerts = [];
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line.startsWith("facet normal")) {
      const p = line.split(/\s+/);
      curN = [parseFloat(p[2]) || 0, parseFloat(p[3]) || 0, parseFloat(p[4]) || 0];
      triVerts = [];
    } else if (line.startsWith("vertex")) {
      const p = line.split(/\s+/);
      triVerts.push([parseFloat(p[1]) || 0, parseFloat(p[2]) || 0, parseFloat(p[3]) || 0]);
      if (triVerts.length === 3) {
        let [nx, ny, nz] = curN;
        if (Math.hypot(nx, ny, nz) < 1e-5) {
          const [a, b, c] = triVerts;
          const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
          const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
          nx = uy * vz - uz * vy;
          ny = uz * vx - ux * vz;
          nz = ux * vy - uy * vx;
        }
        for (const v of triVerts) {
          posArr.push(v[0], v[1], v[2]);
          normArr.push(nx, ny, nz);
        }
        triVerts = [];
      }
    }
  }
  return normalizeAndShadeGeometry(new Float32Array(posArr), new Float32Array(normArr), null, { upAxis: "z", ...options });
}

export function parseOBJ(text, options = {}) {
  const verts = [];
  const norms = [];
  const outPos = [];
  const outNorm = [];

  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line[0] === "#") continue;
    if (line.startsWith("v ")) {
      const p = line.split(/\s+/);
      verts.push([parseFloat(p[1]), parseFloat(p[2]), parseFloat(p[3])]);
    } else if (line.startsWith("vn ")) {
      const p = line.split(/\s+/);
      norms.push([parseFloat(p[1]), parseFloat(p[2]), parseFloat(p[3])]);
    } else if (line.startsWith("f ")) {
      const toks = line.split(/\s+/).slice(1);
      const poly = toks.map(tok => {
        const seg = tok.split("/");
        let vi = parseInt(seg[0], 10);
        vi = vi > 0 ? vi - 1 : verts.length + vi;
        let vni = -1;
        if (seg.length >= 3 && seg[2]) {
          vni = parseInt(seg[2], 10);
          vni = vni > 0 ? vni - 1 : norms.length + vni;
        }
        return [vi, vni];
      });
      for (let k = 1; k < poly.length - 1; k++) {
        const tri = [poly[0], poly[k], poly[k + 1]];
        const a = verts[tri[0][0]], b = verts[tri[1][0]], c = verts[tri[2][0]];
        if (!a || !b || !c) continue;
        const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
        const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
        const fnx = uy * vz - uz * vy;
        const fny = uz * vx - ux * vz;
        const fnz = ux * vy - uy * vx;
        for (const [vi, vni] of tri) {
          const p = verts[vi];
          const n = (vni >= 0 && norms[vni]) ? norms[vni] : [fnx, fny, fnz];
          outPos.push(p[0], p[1], p[2]);
          outNorm.push(n[0], n[1], n[2]);
        }
      }
    }
  }
  return normalizeAndShadeGeometry(new Float32Array(outPos), new Float32Array(outNorm), null, { upAxis: "y", ...options });
}

export function parseModelFile(filename, arrayBuffer, options = {}) {
  const lower = (filename || "").toLowerCase();
  if (lower.endsWith(".obj")) {
    const text = new TextDecoder().decode(new Uint8Array(arrayBuffer));
    return parseOBJ(text, { sourceName: filename, ...options });
  }
  return parseSTL(arrayBuffer, { sourceName: filename, ...options });
}

// ---------------------------------------------------------------------------
// 3. IndexedDB Persistence for User Custom STL/OBJ Models
// ---------------------------------------------------------------------------

const DB_NAME = "tibench_custom_models_v1";
const STORE_NAME = "models";

function openModelDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      resolve(null);
      return;
    }
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: "slotKey" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export class CustomModelStore {
  async listAll() {
    try {
      const db = await openModelDb();
      if (!db) return [];
      return await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE_NAME, "readonly");
        const req = tx.objectStore(STORE_NAME).getAll();
        req.onsuccess = () => resolve(req.result || []);
        req.onerror = () => reject(req.error);
      });
    } catch {
      return [];
    }
  }

  async save(record) {
    // record: { slotKey, filename, buffer: ArrayBuffer, upAxis, yawSteps, scaleMult, savedAt }
    const db = await openModelDb();
    if (!db) return;
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async remove(slotKey) {
    const db = await openModelDb();
    if (!db) return;
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).delete(slotKey);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async clearAll() {
    const db = await openModelDb();
    if (!db) return;
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }
}
