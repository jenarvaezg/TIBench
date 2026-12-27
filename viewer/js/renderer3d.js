// Hardware-Instanced WebGL2 + WebAssembly 3D Tabletop Renderer for TI4-Bench.
// All per-frame instance 4x4 matrices, particle physics, and ray-hex picking execute
// inside `sim_kernel.wasm` via shared linear memory (zero GC pressure).

import {
  WASM_BASE64,
  INST_IN_OFFSET,
  INST_OUT_OFFSET,
  PARTICLE_OFFSET,
  HEX_OFFSET,
} from "./wasm_inline.js";
import {
  createHexTileMesh,
  createHexBorderMesh,
  createSphereMesh,
  createRingMesh,
  createFlagshipMesh,
  createDreadnoughtMesh,
  createCarrierMesh,
  createCruiserMesh,
  createDestroyerMesh,
  createFighterMesh,
  createInfantryMesh,
  createPdsMesh,
  createSpaceDockMesh,
  createCommandTokenMesh,
  createSpeakerTokenMesh,
  createAsteroidMesh,
  createTableBaseMesh,
  createUnitCubeMesh,
} from "./meshes.js";
import { loadBuiltInMiniaturePack } from "./model_loader.js";

const SQRT3 = Math.sqrt(3);
export const HEX_WORLD_RADIUS = 1.04;
const MAX_INSTANCES = 2048;
const MAX_PARTICLES = 512;

export function axialToWorld(q, r) {
  return {
    x: HEX_WORLD_RADIUS * SQRT3 * (q + r / 2),
    z: HEX_WORLD_RADIUS * 1.5 * r,
  };
}

function hexToRgb(hex) {
  const clean = (hex || "#94a3b8").replace("#", "");
  const n = parseInt(clean.length === 3 ? clean.split("").map(c => c + c).join("") : clean, 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function mixRgb(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

// Matrix helpers (column-major Float32Array)
function mat4Perspective(out, fovy, aspect, near, far) {
  const f = 1.0 / Math.tan(fovy * 0.5);
  const nf = 1 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

function mat4LookAt(out, eye, center, up) {
  let zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function mat4Mul(out, a, b) {
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
    out[c * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function mat4Invert(out, m) {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) return null;
  det = 1.0 / det;
  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

const INSTANCED_VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in float aShade;
layout(location=3) in vec4 aMat0;
layout(location=4) in vec4 aMat1;
layout(location=5) in vec4 aMat2;
layout(location=6) in vec4 aMat3;
layout(location=7) in vec4 aColor;
layout(location=8) in float aEmissive;

uniform mat4 uViewProj;
out vec3 vWorldPos;
out vec3 vWorldNorm;
out vec4 vColor;
out float vShade;
out float vEmissive;

void main() {
  mat4 model = mat4(aMat0, aMat1, aMat2, aMat3);
  vec4 wp = model * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vWorldNorm = normalize(mat3(model) * aNorm);
  vColor = aColor;
  vShade = aShade;
  vEmissive = aEmissive;
  gl_Position = uViewProj * wp;
}
`;

const INSTANCED_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vWorldNorm;
in vec4 vColor;
in float vShade;
in float vEmissive;

uniform vec3 uCamPos;
uniform float uTime;
out vec4 fragColor;

void main() {
  vec3 N = normalize(vWorldNorm);
  vec3 V = normalize(uCamPos - vWorldPos);

  // Studio 3-point tabletop miniature lighting:
  // 1) Warm overhead tabletop key lamp
  vec3 L1 = normalize(vec3(0.42, 0.86, 0.34));
  // 2) Cool galactic cyan nebula fill light
  vec3 L2 = normalize(vec3(-0.68, 0.42, -0.58));
  // 3) Subtle warm golden back-rim light to sculpt silhouettes
  vec3 L3 = normalize(vec3(-0.20, 0.32, 0.92));

  float diff1 = max(dot(N, L1), 0.0);
  float diff2 = max(dot(N, L2), 0.0);
  float diff3 = max(dot(N, L3), 0.0);

  // Half-Lambert wrap for richer sculptural falloff on curved hulls & miniatures
  float wrap1 = max((dot(N, L1) + 0.18) / 1.18, 0.0);

  // Dual-lobe satin plastic / anodized metal specular (tight edge glint + soft hull sheen)
  vec3 H1 = normalize(L1 + V);
  vec3 H2 = normalize(L2 + V);
  float ridgeMask = smoothstep(0.52, 1.18, vShade);
  float specTight = pow(max(dot(N, H1), 0.0), 58.0) * 0.56 * ridgeMask;
  float specBroad = pow(max(dot(N, H1), 0.0), 14.0) * 0.16 * ridgeMask;
  float specCool  = pow(max(dot(N, H2), 0.0), 28.0) * 0.22 * ridgeMask;

  // Crisp Fresnel rim so detailed silhouettes always pop against dark space tiles
  float ndv = max(dot(N, V), 0.0);
  float fresnel = pow(1.0 - ndv, 3.2);

  // Hemisphere tabletop ambient (deep cosmic indigo bounce below, cool starlight above)
  vec3 hemi = mix(vec3(0.07, 0.10, 0.19), vec3(0.27, 0.34, 0.48), N.y * 0.5 + 0.5);

  // vShade encodes baked crevice wash (Nuln Oil darkening) + dry-brush ridge highlights
  float ao = clamp(vShade, 0.35, 1.45);
  vec3 base = vColor.rgb * ao;

  vec3 lit = base * (
    hemi * 0.95 +
    vec3(1.08, 1.00, 0.90) * mix(diff1, wrap1, 0.35) * 0.92 +
    vec3(0.42, 0.74, 1.00) * diff2 * 0.38 +
    vec3(0.95, 0.78, 0.55) * diff3 * 0.18
  );

  // Specular highlights slightly tinted toward miniature color (satin tabletop resin look)
  vec3 specTint = mix(vec3(0.96, 0.98, 1.0), vColor.rgb + vec3(0.25), 0.22);
  lit += specTint * (specTight + specBroad);
  lit += vec3(0.48, 0.80, 1.0) * specCool;
  lit += mix(vColor.rgb, vec3(0.68, 0.90, 1.0), 0.38) * fresnel * (0.28 + 0.14 * ridgeMask);

  // Emissive boost (gentle pulse on high-emissive energy rings & active markers)
  float pulse = vEmissive > 0.45 ? (0.92 + 0.08 * sin(uTime * 3.2 + vWorldPos.x * 1.3 + vWorldPos.z)) : 1.0;
  lit += vColor.rgb * vEmissive * pulse;

  // Gentle tabletop distance atmospheric depth
  float dist = length(uCamPos - vWorldPos);
  float fog = clamp((dist - 20.0) / 38.0, 0.0, 0.50);
  lit = mix(lit, vec3(0.025, 0.042, 0.088), fog);

  fragColor = vec4(lit, vColor.a);
}
`;

const LINE_VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec4 aColor;
uniform mat4 uViewProj;
uniform float uPointSize;
out vec4 vColor;
void main() {
  vColor = aColor;
  gl_Position = uViewProj * vec4(aPos, 1.0);
  gl_PointSize = uPointSize;
}
`;

const LINE_FS = `#version 300 es
precision highp float;
in vec4 vColor;
out vec4 fragColor;
void main() {
  fragColor = vColor;
}
`;

const POINT_FS = `#version 300 es
precision highp float;
in vec4 vColor;
out vec4 fragColor;
void main() {
  vec2 d = gl_PointCoord - vec2(0.5);
  float r = length(d);
  if (r > 0.5) discard;
  float glow = smoothstep(0.5, 0.05, r);
  fragColor = vec4(vColor.rgb, vColor.a * glow);
}
`;

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error("Shader compile error: " + gl.getShaderInfoLog(sh));
  }
  return sh;
}

function linkProgram(gl, vsSrc, fsSrc) {
  const prog = gl.createProgram();
  gl.attachShader(prog, compileShader(gl, gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compileShader(gl, gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error("Program link error: " + gl.getProgramInfoLog(prog));
  }
  return prog;
}

async function loadWasmKernel() {
  let bytes = null;
  try {
    const resp = await fetch("./wasm/sim_kernel.wasm?v=2", { cache: "no-store" });
    if (resp.ok) bytes = await resp.arrayBuffer();
  } catch {
    // Fallback to embedded base64 bytes (works on file:// too!)
  }
  if (!bytes) {
    const bin = atob(WASM_BASE64);
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    bytes = arr.buffer;
  }
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const mem = instance.exports.memory.buffer;
  return {
    exports: instance.exports,
    instIn: new Float32Array(mem, INST_IN_OFFSET, MAX_INSTANCES * 12),
    instOut: new Float32Array(mem, INST_OUT_OFFSET, MAX_INSTANCES * 16),
    particles: new Float32Array(mem, PARTICLE_OFFSET, MAX_PARTICLES * 8),
    hexCenters: new Float32Array(mem, HEX_OFFSET, 64 * 2),
  };
}

export class GalaxyRenderer3D {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.onSelectSystem = callbacks.onSelectSystem || (() => {});
    this.onHoverSystem = callbacks.onHoverSystem || (() => {});
    this.onFrameHud = callbacks.onFrameHud || (() => {});
    this.onModelsReady = callbacks.onModelsReady || null;

    this.gl = canvas.getContext("webgl2", { antialias: true, alpha: false, powerPreference: "high-performance" });
    if (!this.gl) throw new Error("WebGL2 no está disponible en este navegador.");

    this.wasm = null;
    this.wasmReady = false;

    // Camera (smooth damped spherical orbit)
    this.cam = {
      yaw: 0.0,
      pitch: 0.88,      // ~50 deg tabletop angle
      dist: 13.8,
      targetX: 0,
      targetZ: 0.2,
    };
    this.camTarget = { ...this.cam };
    this.viewMat = new Float32Array(16);
    this.projMat = new Float32Array(16);
    this.vpMat = new Float32Array(16);
    this.invVpMat = new Float32Array(16);
    this.camPos = [0, 10, 10];

    // Visual state
    this.state = null;
    this.factionColors = {};
    this.selectedSystemId = null;
    this.hoveredSystemId = null;
    this.spotlightFaction = null;
    this.focusSystems = [];
    this.currentEvent = null;
    this.layers = {
      borders: true,
      arcs: true,
      pdsRange: false,
      seats: true,
      vfx: true,
    };

    // Instanced batches per mesh key
    this.meshes = {};
    this.proceduralMeshData = {};
    this.realMeshData = {};
    this.customMeshData = {};
    this.modelStyle = "ti4_real"; // "ti4_real" | "procedural"
    this.miniScaleMult = 1.15;
    this.realPackLoaded = false;
    this.batches = [];       // [{ meshKey, startIdx, count }]
    this.totalInstances = 0;
    this.instColors = new Float32Array(MAX_INSTANCES * 4);
    this.instEmissive = new Float32Array(MAX_INSTANCES);
    this.particleColors = new Float32Array(MAX_PARTICLES * 4);
    this.particleCount = 0;

    // Indexed hex list for WASM ray-hex picking
    this.hexIds = [];
    this.seatPositions = []; // [{ faction, wx, wy, wz }]

    // Dynamic 3D line buffers (wormholes, flight arcs, combat lasers, PDS rings)
    this.lineVerts = new Float32Array(8000 * 3);
    this.lineCols = new Float32Array(8000 * 4);
    this.lineVertCount = 0;
    this.starVerts = null;
    this.starCols = null;
    this.starCount = 0;

    // Perf telemetry
    this.perf = { fps: 60, drawCalls: 0, instances: 0, wasmMs: 0, wasmActive: false };
    this._frameCount = 0;
    this._fpsAccum = 0;
    this._lastTime = performance.now();
    this._running = false;
    this._animStart = 0;

    this._contextLost = false;
    this._initGL();
    this._initStars();
    this._bindControls();
    this._bindContextLoss();
  }

  // WebGL context loss (GPU reset, driver update, too many contexts, tab backgrounded on mobile...):
  // every GL object dies. preventDefault() lets the browser restore the context; on restore all programs,
  // buffers and meshes are rebuilt from the CPU-side mesh data and the current scene is re-instanced.
  _bindContextLoss() {
    this.canvas.addEventListener("webglcontextlost", e => {
      e.preventDefault();
      this._contextLost = true;
      console.warn("WebGL context lost; waiting for the browser to restore it.");
    }, false);
    this.canvas.addEventListener("webglcontextrestored", () => {
      try {
        this._contextLost = false;
        this.meshes = {};
        this._initGL();
        this._initStars();
        this.applyActiveMeshSet();
        console.info("WebGL context restored.");
      } catch (err) {
        console.error("Could not rebuild the 3D scene after WebGL context restore:", err);
      }
    }, false);
  }

  async init() {
    this.wasm = await loadWasmKernel();
    this.wasmReady = true;
    this.perf.wasmActive = true;
    this._running = true;
    this._lastTime = performance.now();
    requestAnimationFrame(this._loop.bind(this));

    // Load real sculpted TI4 3D miniatures pack asynchronously (non-blocking, instant fallback to procedural)
    try {
      const pack = await loadBuiltInMiniaturePack("./models/ti4_miniatures.bin?v=1");
      this.realMeshData = pack;
      this.realPackLoaded = true;
      this.applyActiveMeshSet();
      if (this.onModelsReady) this.onModelsReady(pack);
    } catch (err) {
      console.warn("Built-in TI4 miniature pack unavailable (using procedural fallback):", err);
    }
  }

  _uploadMesh(key, data) {
    const gl = this.gl;
    if (this._contextLost || gl.isContextLost()) return;
    const prev = this.meshes[key];
    if (prev) {
      gl.deleteVertexArray(prev.vao);
      for (const b of prev.bufs || []) gl.deleteBuffer(b);
    }

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, data.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const normBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
    gl.bufferData(gl.ARRAY_BUFFER, data.normals, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    const shadeBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, shadeBuf);
    gl.bufferData(gl.ARRAY_BUFFER, data.shades, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 0, 0);

    const idxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data.indices, gl.STATIC_DRAW);

    gl.bindVertexArray(null);

    const isU32 = data.indices instanceof Uint32Array;
    this.meshes[key] = {
      vao,
      indexCount: data.indices.length,
      indexType: isU32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT,
      bufs: [posBuf, normBuf, shadeBuf, idxBuf],
      meta: data.meta || { source: "procedural", verts: data.positions.length / 3, tris: data.indices.length / 3 },
    };
  }

  setModelStyle(style) {
    this.modelStyle = style === "procedural" ? "procedural" : "ti4_real";
    this.applyActiveMeshSet();
  }

  setMiniScale(mult) {
    this.miniScaleMult = Math.max(0.75, Math.min(1.65, Number(mult) || 1.15));
    this.rebuildScene();
  }

  setCustomMesh(slotKey, meshData) {
    if (!meshData) {
      delete this.customMeshData[slotKey];
      // If faction-scoped slot, delete its GPU mesh entry so it falls back to base unit key
      if (slotKey.includes(":") && this.meshes[slotKey]) {
        const prev = this.meshes[slotKey];
        this.gl.deleteVertexArray(prev.vao);
        for (const b of prev.bufs || []) this.gl.deleteBuffer(b);
        delete this.meshes[slotKey];
      }
    } else {
      this.customMeshData[slotKey] = meshData;
    }
    this.applyActiveMeshSet();
  }

  getActiveMeshData(slotKey) {
    if (this.customMeshData[slotKey]) return this.customMeshData[slotKey];
    const baseKey = slotKey.includes(":") ? slotKey.split(":")[1] : slotKey;
    if (this.customMeshData[baseKey]) return this.customMeshData[baseKey];
    if (this.modelStyle === "ti4_real" && this.realMeshData[baseKey]) {
      return this.realMeshData[baseKey];
    }
    return this.proceduralMeshData[baseKey] || null;
  }

  applyActiveMeshSet() {
    const unitKeys = [
      "flagship", "dreadnought", "carrier", "cruiser", "destroyer",
      "fighter", "infantry", "pds", "space_dock", "warsun", "commandToken", "wormhole",
    ];
    for (const k of unitKeys) {
      const data = this.customMeshData[k]
        || (this.modelStyle === "ti4_real" ? this.realMeshData[k] : null)
        || this.proceduralMeshData[k];
      if (data) this._uploadMesh(k, data);
    }
    // Upload any faction-specific custom STL/OBJ overrides (e.g., "sol:flagship", "barony:dreadnought")
    for (const [slotKey, data] of Object.entries(this.customMeshData)) {
      if (slotKey.includes(":")) {
        this._uploadMesh(slotKey, data);
      }
    }
    this.rebuildScene();
  }

  _resolveUnitMeshKey(factionId, unitType) {
    const meshKey = unitType === "war_sun" ? "warsun" : unitType;
    if (factionId) {
      const fk = `${factionId}:${meshKey}`;
      if (this.meshes[fk]) return fk;
    }
    return meshKey;
  }

  _initGL() {
    const gl = this.gl;
    this.progInst = linkProgram(gl, INSTANCED_VS, INSTANCED_FS);
    this.progLine = linkProgram(gl, LINE_VS, LINE_FS);
    this.progPoint = linkProgram(gl, LINE_VS, POINT_FS);

    // Dynamic instanced buffers
    this.matBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.matBuf);
    gl.bufferData(gl.ARRAY_BUFFER, MAX_INSTANCES * 16 * 4, gl.DYNAMIC_DRAW);

    this.colBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
    gl.bufferData(gl.ARRAY_BUFFER, MAX_INSTANCES * 4 * 4, gl.DYNAMIC_DRAW);

    this.emBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.emBuf);
    gl.bufferData(gl.ARRAY_BUFFER, MAX_INSTANCES * 4, gl.DYNAMIC_DRAW);

    const meshDefs = {
      tableBase: createTableBaseMesh(8.8),
      hexTile: createHexTileMesh(HEX_WORLD_RADIUS * 0.96, 0.14),
      hexBorder: createHexBorderMesh(HEX_WORLD_RADIUS * 0.975, HEX_WORLD_RADIUS * 0.895, 0.055),
      planet: createSphereMesh(18, 28),
      ring: createRingMesh(1.0, 0.065, 32, 10),
      flagship: createFlagshipMesh(),
      dreadnought: createDreadnoughtMesh(),
      carrier: createCarrierMesh(),
      cruiser: createCruiserMesh(),
      destroyer: createDestroyerMesh(),
      fighter: createFighterMesh(),
      infantry: createInfantryMesh(),
      pds: createPdsMesh(),
      space_dock: createSpaceDockMesh(),
      warsun: createSphereMesh(16, 24),
      commandToken: createCommandTokenMesh(),
      speakerToken: createSpeakerTokenMesh(),
      asteroid: createAsteroidMesh(),
      cube: createUnitCubeMesh(),
    };

    for (const [key, data] of Object.entries(meshDefs)) {
      this.proceduralMeshData[key] = data;
      this._uploadMesh(key, data);
    }

    // Line VAO
    this.lineVao = gl.createVertexArray();
    gl.bindVertexArray(this.lineVao);
    this.linePosBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.linePosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.lineVerts.byteLength, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    this.lineColBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.lineCols.byteLength, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    // Particle VAO
    this.partVao = gl.createVertexArray();
    gl.bindVertexArray(this.partVao);
    this.partPosBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.partPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, MAX_PARTICLES * 3 * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    this.partColBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.partColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, MAX_PARTICLES * 4 * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    this._partPosScratch = new Float32Array(MAX_PARTICLES * 3);
    this._partColScratch = new Float32Array(MAX_PARTICLES * 4);
  }

  _initStars() {
    const gl = this.gl;
    const count = 650;
    this.starCount = count;
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 4);
    let s = 1337;
    const rand = () => { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; };
    for (let i = 0; i < count; i++) {
      const theta = rand() * Math.PI * 2;
      const r = 13 + rand() * 24;
      const y = -6.5 + rand() * 16;
      pos[i * 3 + 0] = Math.cos(theta) * r;
      pos[i * 3 + 1] = y;
      pos[i * 3 + 2] = Math.sin(theta) * r;
      const tint = rand();
      col[i * 4 + 0] = tint < 0.3 ? 0.65 : (tint > 0.75 ? 1.0 : 0.85);
      col[i * 4 + 1] = tint < 0.3 ? 0.82 : (tint > 0.75 ? 0.88 : 0.90);
      col[i * 4 + 2] = tint > 0.75 ? 0.65 : 1.0;
      col[i * 4 + 3] = 0.25 + rand() * 0.55;
    }
    this.starVao = gl.createVertexArray();
    gl.bindVertexArray(this.starVao);
    const pb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pb);
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const cb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, cb);
    gl.bufferData(gl.ARRAY_BUFFER, col, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
  }

  _bindControls() {
    let mode = null; // "orbit" | "pan"
    let lastX = 0, lastY = 0, downX = 0, downY = 0;

    this.canvas.addEventListener("contextmenu", e => e.preventDefault());

    this.canvas.addEventListener("mousedown", e => {
      downX = lastX = e.clientX;
      downY = lastY = e.clientY;
      mode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
    });

    window.addEventListener("mouseup", e => {
      if (mode && Math.hypot(e.clientX - downX, e.clientY - downY) < 5 && e.button === 0) {
        const hit = this._pickHexAt(e.clientX, e.clientY);
        if (hit) {
          this.selectedSystemId = hit;
          this.onSelectSystem(hit);
          this.rebuildScene();
        }
      }
      mode = null;
    });

    this.canvas.addEventListener("dblclick", e => {
      const hit = this._pickHexAt(e.clientX, e.clientY);
      if (hit) this.focusSystem(hit);
    });

    window.addEventListener("mousemove", e => {
      if (mode === "orbit") {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX; lastY = e.clientY;
        this.camTarget.yaw -= dx * 0.0065;
        this.camTarget.pitch = Math.max(0.16, Math.min(1.52, this.camTarget.pitch + dy * 0.006));
      } else if (mode === "pan") {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX; lastY = e.clientY;
        const scale = this.cam.dist * 0.0014;
        const cy = Math.cos(this.cam.yaw), sy = Math.sin(this.cam.yaw);
        this.camTarget.targetX -= (dx * cy + dy * sy) * scale;
        this.camTarget.targetZ -= (-dx * sy + dy * cy) * scale;
      } else if (e.target === this.canvas) {
        const hit = this._pickHexAt(e.clientX, e.clientY);
        if (hit !== this.hoveredSystemId) {
          this.hoveredSystemId = hit;
          this.canvas.style.cursor = hit ? "pointer" : "grab";
          this.onHoverSystem(hit, e.clientX, e.clientY);
          this.rebuildScene();
        } else if (hit) {
          this.onHoverSystem(hit, e.clientX, e.clientY);
        }
      }
    });

    this.canvas.addEventListener("wheel", e => {
      e.preventDefault();
      const f = e.deltaY > 0 ? 1.11 : 0.90;
      this.camTarget.dist = Math.max(1.85, Math.min(26.0, this.camTarget.dist * f));
    }, { passive: false });
  }

  setCameraPreset(preset) {
    if (preset === "table") {
      this.camTarget = { yaw: 0.0, pitch: 0.88, dist: 13.8, targetX: 0, targetZ: 0.2 };
    } else if (preset === "top") {
      this.camTarget = { yaw: 0.0, pitch: 1.50, dist: 14.5, targetX: 0, targetZ: 0 };
    } else if (preset === "cinematic") {
      this.camTarget = { yaw: 0.58, pitch: 0.44, dist: 11.4, targetX: 0, targetZ: 0 };
    } else if (preset === "mecatol") {
      this.camTarget = { yaw: 0.25, pitch: 0.72, dist: 5.8, targetX: 0, targetZ: 0 };
    }
  }

  focusSystem(systemId) {
    const sys = this.state?.systems?.[systemId];
    if (!sys) return;
    const { x, z } = axialToWorld(sys.coords[0], sys.coords[1]);
    this.camTarget.targetX = x;
    this.camTarget.targetZ = z;
    this.camTarget.dist = Math.min(this.camTarget.dist, 6.8);
  }

  _pickHexAt(clientX, clientY) {
    if (!this.wasmReady || this.hexIds.length === 0) return null;
    const rect = this.canvas.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
    if (!mat4Invert(this.invVpMat, this.vpMat)) return null;

    const unproj = (nx, ny, nz) => {
      const m = this.invVpMat;
      const x = m[0] * nx + m[4] * ny + m[8] * nz + m[12];
      const y = m[1] * nx + m[5] * ny + m[9] * nz + m[13];
      const z = m[2] * nx + m[6] * ny + m[10] * nz + m[14];
      const w = m[3] * nx + m[7] * ny + m[11] * nz + m[15] || 1;
      return [x / w, y / w, z / w];
    };

    const nearP = unproj(ndcX, ndcY, -1);
    const farP = unproj(ndcX, ndcY, 1);
    const dx = farP[0] - nearP[0], dy = farP[1] - nearP[1], dz = farP[2] - nearP[2];
    const len = Math.hypot(dx, dy, dz) || 1;

    const idx = this.wasm.exports.pick_hex(
      nearP[0], nearP[1], nearP[2],
      dx / len, dy / len, dz / len,
      0.07,
      HEX_WORLD_RADIUS,
      this.hexIds.length
    );
    return idx >= 0 ? this.hexIds[idx] : null;
  }

  projectToScreen(wx, wy, wz) {
    const m = this.vpMat;
    const x = m[0] * wx + m[4] * wy + m[8] * wz + m[12];
    const y = m[1] * wx + m[5] * wy + m[9] * wz + m[13];
    const z = m[2] * wx + m[6] * wy + m[10] * wz + m[14];
    const w = m[3] * wx + m[7] * wy + m[11] * wz + m[15];
    if (w <= 0.05) return null;
    const nx = x / w, ny = y / w, nz = z / w;
    if (nz < -1 || nz > 1) return null;
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: (nx * 0.5 + 0.5) * rect.width,
      y: (1 - (ny * 0.5 + 0.5)) * rect.height,
      depth: w,
    };
  }

  setSceneData({ state, factionColors, selectedSystemId, spotlightFaction, focusSystems, event, triggerVfx = false }) {
    this.state = state;
    this.factionColors = factionColors || {};
    if (selectedSystemId !== undefined) this.selectedSystemId = selectedSystemId;
    if (spotlightFaction !== undefined) this.spotlightFaction = spotlightFaction;
    this.focusSystems = focusSystems || [];
    this.currentEvent = event || null;
    this.rebuildScene();
    if (triggerVfx && this.layers.vfx && event) {
      this._spawnEventParticles(event);
    }
  }

  _spawnBurst(wx, wy, wz, rgb, count = 24, speed = 2.4, life = 0.9) {
    if (!this.wasmReady) return;
    const pArr = this.wasm.particles;
    for (let k = 0; k < count; k++) {
      // Find a free slot
      let slot = -1;
      for (let i = 0; i < MAX_PARTICLES; i++) {
        if (pArr[i * 8 + 6] <= 0) { slot = i; break; }
      }
      if (slot < 0) slot = Math.floor(Math.random() * MAX_PARTICLES);
      const a = Math.random() * Math.PI * 2;
      const elev = (Math.random() - 0.15) * 1.4;
      const spd = speed * (0.45 + Math.random() * 0.8);
      pArr[slot * 8 + 0] = wx + (Math.random() - 0.5) * 0.18;
      pArr[slot * 8 + 1] = wy + 0.22;
      pArr[slot * 8 + 2] = wz + (Math.random() - 0.5) * 0.18;
      pArr[slot * 8 + 3] = Math.cos(a) * spd;
      pArr[slot * 8 + 4] = Math.abs(elev) * spd * 0.65 + 0.35;
      pArr[slot * 8 + 5] = Math.sin(a) * spd;
      pArr[slot * 8 + 6] = life * (0.65 + Math.random() * 0.65);
      pArr[slot * 8 + 7] = 2.3;
      this.particleColors[slot * 4 + 0] = rgb[0];
      this.particleColors[slot * 4 + 1] = rgb[1];
      this.particleColors[slot * 4 + 2] = rgb[2];
      this.particleColors[slot * 4 + 3] = 1.0;
    }
  }

  _spawnEventParticles(ev) {
    if (!this.state) return;
    const p = ev.payload || {};
    const sid = p.system_id || p.to_system;
    const sys = sid ? this.state.systems[sid] : null;
    if (!sys) return;
    const { x, z } = axialToWorld(sys.coords[0], sys.coords[1]);
    const t = ev.event_type;
    if (["COMBAT_ROUND_RESOLVED", "SPACE_CANNON_FIRED", "BOMBARDMENT_RESOLVED", "AFB_RESOLVED", "UNITS_DESTROYED"].includes(t)) {
      this._spawnBurst(x, 0.3, z, [1.0, 0.42, 0.18], 34, 2.7, 1.05);
      this._spawnBurst(x, 0.3, z, [1.0, 0.88, 0.45], 16, 1.8, 0.7);
    } else if (t === "CUSTODIANS_CLAIMED" || t === "OBJECTIVE_SCORED") {
      this._spawnBurst(x, 0.4, z, [0.98, 0.82, 0.25], 38, 2.2, 1.25);
    } else if (t === "SYSTEM_ACTIVATED" || t === "PLANET_CLAIMED") {
      const col = hexToRgb(this.factionColors[p.faction || ev.actor] || "#38bdf8");
      this._spawnBurst(x, 0.2, z, col, 18, 1.6, 0.8);
    }
  }

  rebuildScene() {
    if (!this.wasmReady || !this.state) return;

    const buckets = {};
    const pushInst = (meshKey, bx, by, bz, rx, ry, rz, sx, sy, sz, amp, spin, phase, rgb, alpha = 1.0, emissive = 0.0) => {
      if (!buckets[meshKey]) buckets[meshKey] = [];
      buckets[meshKey].push([bx, by, bz, rx, ry, rz, sx, sy, sz, amp, spin, phase, rgb[0], rgb[1], rgb[2], alpha, emissive]);
    };

    const state = this.state;
    const focusSet = new Set(this.focusSystems || []);
    const systems = Object.values(state.systems);

    // 0. Gaming tabletop pedestal
    pushInst("tableBase", 0, -0.02, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, [0.06, 0.09, 0.16], 1.0, 0.0);
    // Decorative outer golden table ring
    pushInst("ring", 0, -0.10, 0, 0, 0, 0, 8.65, 0.45, 8.65, 0, 0, 0, [0.22, 0.35, 0.56], 0.9, 0.18);

    // Register hex centers in WASM memory for instant ray picking
    this.hexIds = [];
    const hc = this.wasm.hexCenters;
    systems.forEach((sys, i) => {
      const { x, z } = axialToWorld(sys.coords[0], sys.coords[1]);
      this.hexIds.push(sys.system_id);
      if (i < 64) {
        hc[i * 2 + 0] = x;
        hc[i * 2 + 1] = z;
      }
    });

    // 1. Build 3D Player Seat Consoles around outer rim of table
    this.seatPositions = [];
    const activeFaction = state.phase === "action" && state.turn_order?.length
      ? state.turn_order[state.active_player_idx]
      : null;

    if (this.layers.seats) {
      for (const sys of systems) {
        if (sys.kind !== "home" || !sys.home_faction) continue;
        const fid = sys.home_faction;
        const { x, z } = axialToWorld(sys.coords[0], sys.coords[1]);
        const len = Math.hypot(x, z) || 1;
        const sx = (x / len) * (len + 2.15);
        const sz = (z / len) * (len + 2.15);
        const angle = Math.atan2(x, z);
        const col = hexToRgb(this.factionColors[fid]);
        const isActive = fid === activeFaction;

        this.seatPositions.push({ faction: fid, wx: sx, wy: 0.45, wz: sz });

        // Sculpted player mat plinth on the table edge
        pushInst("cube", sx, -0.04, sz, 0, angle, 0, 2.15, 0.14, 0.95, 0, 0, 0, mixRgb([0.08, 0.11, 0.18], col, 0.22), 1.0, isActive ? 0.25 : 0.04);
        // Glowing trim strip along player mat front edge
        const nx = sx - (x / len) * 0.46;
        const nz = sz - (z / len) * 0.46;
        pushInst("cube", nx, 0.04, nz, 0, angle, 0, 2.0, 0.04, 0.07, 0, 0, 0, col, 1.0, isActive ? 0.95 : 0.35);

        // 3D Golden Speaker Token sitting on the Speaker's mat!
        if (state.speaker === fid) {
          pushInst("speakerToken", sx + (z / len) * 0.72, 0.08, sz - (x / len) * 0.72, 0, 0, 0, 0.95, 0.95, 0.95, 0.03, 0.6, 0, [0.98, 0.80, 0.22], 1.0, 0.45);
        }
      }
    }

    // 2. Build Hexes, Planets, Structures, Fleets, Anomalies, Wormholes, Command Tokens
    const alphaPts = [];
    const betaPts = [];
    let seedIdx = 0;

    for (const sys of systems) {
      seedIdx++;
      const { x, z } = axialToWorld(sys.coords[0], sys.coords[1]);
      if (sys.wormhole === "alpha") alphaPts.push([x, z]);
      if (sys.wormhole === "beta") betaPts.push([x, z]);

      const hasSpot = this.spotlightFaction && (sys.command_tokens || []).includes(this.spotlightFaction);
      const dimmed = Boolean(this.spotlightFaction && !hasSpot);
      const isSelected = this.selectedSystemId === sys.system_id;
      const isHovered = this.hoveredSystemId === sys.system_id;
      const isFocused = focusSet.has(sys.system_id);

      // Base tile color
      let tileCol = [0.09, 0.14, 0.25];
      let tileEm = 0.02;
      if (sys.kind === "mecatol") { tileCol = [0.24, 0.19, 0.08]; tileEm = 0.12; }
      else if (sys.kind === "home" && sys.home_faction) {
        tileCol = mixRgb([0.09, 0.14, 0.24], hexToRgb(this.factionColors[sys.home_faction]), 0.24);
        tileEm = 0.06;
      } else if (sys.anomaly === "supernova") { tileCol = [0.30, 0.08, 0.05]; tileEm = 0.22; }
      else if (sys.anomaly === "nebula") { tileCol = [0.20, 0.09, 0.34]; tileEm = 0.15; }
      else if (sys.anomaly === "gravity_rift") { tileCol = [0.05, 0.18, 0.24]; tileEm = 0.16; }
      else if (sys.anomaly === "asteroid_field") { tileCol = [0.13, 0.15, 0.20]; }
      else if (sys.kind === "red") { tileCol = [0.07, 0.10, 0.17]; }

      if (dimmed) tileCol = mixRgb(tileCol, [0.04, 0.05, 0.08], 0.65);

      pushInst("hexTile", x, 0, z, 0, 0, 0, 1, 1, 1, 0, 0, 0, tileCol, 1.0, tileEm);

      // Territory / Selection / Event / Hover Border Ring
      let borderCol = null;
      let borderEm = 0.2;
      let borderY = 0.065;

      // Determine sector controller (for territory borders)
      const owners = new Set((sys.planets || []).map(p => p.owner).filter(Boolean));
      const fleetOwners = Object.keys(sys.space_units || {}).filter(f => Object.keys(sys.space_units[f].units || {}).length > 0);
      let controller = null;
      if (owners.size === 1) controller = [...owners][0];
      else if (owners.size === 0 && fleetOwners.length === 1) controller = fleetOwners[0];

      if (isSelected) { borderCol = [0.98, 0.80, 0.24]; borderEm = 0.95; borderY = 0.085; }
      else if (isFocused) { borderCol = [1.0, 0.52, 0.18]; borderEm = 0.88; borderY = 0.08; }
      else if (hasSpot) { borderCol = hexToRgb(this.factionColors[this.spotlightFaction]); borderEm = 0.85; borderY = 0.08; }
      else if (isHovered) { borderCol = [0.25, 0.78, 1.0]; borderEm = 0.65; borderY = 0.075; }
      else if (sys.kind === "mecatol") { borderCol = [0.88, 0.66, 0.18]; borderEm = 0.35; }
      else if (sys.kind === "home" && sys.home_faction) { borderCol = hexToRgb(this.factionColors[sys.home_faction]); borderEm = 0.35; }
      else if (this.layers.borders && controller && !dimmed) {
        borderCol = hexToRgb(this.factionColors[controller]);
        borderEm = 0.24;
      }

      if (borderCol) {
        pushInst("hexBorder", x, borderY, z, 0, 0, 0, 1, 1, 1, 0, 0, 0, borderCol, 1.0, borderEm);
      }

      // Anomalies 3D sculptural effects!
      if (sys.anomaly === "supernova") {
        pushInst("planet", x, 0.34, z, 0, 0, 0, 0.34, 0.34, 0.34, 0.03, 0.45, seedIdx, [1.0, 0.42, 0.10], 1.0, 0.85);
        pushInst("ring", x, 0.34, z, 0.45, 0, 0.2, 0.52, 0.52, 0.52, 0.02, 0.9, seedIdx, [1.0, 0.75, 0.22], 0.85, 0.7);
        pushInst("ring", x, 0.34, z, -0.5, 0.8, 0.3, 0.64, 0.64, 0.64, 0.02, -0.65, seedIdx + 1, [0.95, 0.25, 0.15], 0.7, 0.55);
      } else if (sys.anomaly === "gravity_rift") {
        pushInst("planet", x, 0.28, z, 0, 0, 0, 0.22, 0.22, 0.22, 0.02, 0.3, seedIdx, [0.03, 0.06, 0.10], 1.0, 0.0);
        pushInst("ring", x, 0.28, z, 0.25, 0, 0.12, 0.48, 0.48, 0.48, 0.015, 1.8, seedIdx, [0.10, 0.86, 0.96], 0.9, 0.85);
        pushInst("ring", x, 0.28, z, -0.22, 1.2, -0.1, 0.34, 0.34, 0.34, 0.015, -2.2, seedIdx, [0.45, 0.35, 1.0], 0.85, 0.65);
      } else if (sys.anomaly === "nebula") {
        pushInst("ring", x, 0.22, z, 0.18, 0, 0.1, 0.56, 1.4, 0.56, 0.04, 0.28, seedIdx, [0.68, 0.28, 0.95], 0.55, 0.42);
        pushInst("ring", x, 0.36, z, -0.2, 1.0, -0.15, 0.40, 1.6, 0.40, 0.05, -0.35, seedIdx + 2, [0.92, 0.35, 0.75], 0.50, 0.38);
      } else if (sys.anomaly === "asteroid_field") {
        for (let a = 0; a < 7; a++) {
          const ang = (a / 7) * Math.PI * 2 + seedIdx;
          const rad = 0.22 + (a % 3) * 0.16;
          const ax = x + Math.cos(ang) * rad;
          const az = z + Math.sin(ang) * rad;
          const sc = 0.26 + (a % 3) * 0.10;
          pushInst("asteroid", ax, 0.22 + (a % 2) * 0.12, az, a * 0.7, ang, a * 0.5, sc, sc, sc, 0.03, 0.55 + (a % 3) * 0.2, a, [0.48, 0.52, 0.58], 1.0, 0.03);
        }
      }

      // Wormhole Portal Disk + Energy Ring inside hex
      if (sys.wormhole) {
        const wCol = sys.wormhole === "alpha" ? [1.0, 0.55, 0.15] : [0.15, 0.86, 0.98];
        const wx = x - 0.52, wz = z - 0.30;
        if (this.meshes.wormhole) {
          pushInst("wormhole", wx, 0.085, wz, 0, 0, 0, 0.68, 0.85, 0.68, 0.006, 0.55, seedIdx, mixRgb(wCol, [0.12, 0.16, 0.25], 0.35), 1.0, 0.35);
        }
        pushInst("ring", wx, 0.14, wz, 0, 0, 0, 0.22, 0.75, 0.22, 0.02, 1.4, seedIdx, wCol, 0.95, 0.85);
      }

      // Command / Tactic Tokens (authentic sculpted TI4 curved triangle chits along top-right rim)
      const tokens = sys.command_tokens || [];
      tokens.forEach((fid, idx) => {
        const col = hexToRgb(this.factionColors[fid]);
        const tx = x + 0.52 - idx * 0.28;
        const tz = z - 0.48;
        const spotBoost = this.spotlightFaction === fid ? 0.55 : 0.18;
        const tokKey = this._resolveUnitMeshKey(fid, "commandToken");
        pushInst(tokKey, tx, 0.08, tz, 0, 0, 0, 0.76, 1.15, 0.76, this.spotlightFaction === fid ? 0.05 : 0.0, 0, idx, col, 1.0, spotBoost);
      });

      // Planets (3D textured-shaded spheres + ownership rings + ground forces + structures)
      const nPl = sys.planets.length;
      sys.planets.forEach((pl, idx) => {
        let px = x, pz = z - 0.06;
        if (nPl === 2) { px = x + (idx === 0 ? -0.34 : 0.34); pz = z - 0.08; }
        else if (nPl === 3) {
          const offs = [[-0.36, -0.22], [0.36, -0.22], [0, 0.22]];
          px = x + offs[idx][0]; pz = z + offs[idx][1];
        }

        const pr = nPl === 1 ? (sys.kind === "mecatol" ? 0.34 : 0.27) : (nPl === 2 ? 0.21 : 0.175);
        // Planet base color by trait / Mecatol / Home
        let pCol = [0.32, 0.55, 0.78];
        if (sys.kind === "mecatol") pCol = [0.85, 0.68, 0.26];
        else if (pl.trait === "cultural") pCol = [0.22, 0.62, 0.92];
        else if (pl.trait === "industrial") pCol = [0.32, 0.76, 0.45];
        else if (pl.trait === "hazardous") pCol = [0.86, 0.32, 0.24];
        else if (sys.kind === "home" && sys.home_faction) {
          pCol = mixRgb([0.45, 0.55, 0.65], hexToRgb(this.factionColors[sys.home_faction]), 0.45);
        }

        // Exhausted planets visually dim & lower slightly (like flipping a planet card face-down!)
        const pY = pl.exhausted ? 0.17 : 0.27;
        if (pl.exhausted) pCol = mixRgb(pCol, [0.12, 0.15, 0.20], 0.62);
        if (dimmed) pCol = mixRgb(pCol, [0.06, 0.08, 0.12], 0.55);

        pushInst("planet", px, pY, pz, 0.15, idx * 1.4, 0, pr, pr, pr, 0.012, 0.18, seedIdx + idx, pCol, 1.0, sys.kind === "mecatol" ? 0.25 : (pl.exhausted ? 0.0 : 0.08));

        // Faction control ring around planet base
        if (pl.owner) {
          const oCol = hexToRgb(this.factionColors[pl.owner]);
          const ringCol = pl.exhausted ? mixRgb(oCol, [0.2, 0.2, 0.25], 0.55) : oCol;
          pushInst("ring", px, 0.10, pz, 0, 0, 0, pr * 1.24, 0.55, pr * 1.24, 0, 0, 0, ringCol, 1.0, pl.exhausted ? 0.08 : 0.50);
        }

        // Custodians golden halo on Mecatol Rex!
        if (sys.kind === "mecatol" && !state.custodians_claimed) {
          pushInst("ring", px, 0.46, pz, 0.28, 0, 0.15, 0.48, 0.65, 0.48, 0.035, 0.85, 0, [1.0, 0.82, 0.22], 0.95, 0.85);
        }

        // Tech specialty glowing crystal orb
        if (pl.tech_specialty) {
          const tc = {
            blue: [0.22, 0.74, 0.98],
            red: [0.98, 0.36, 0.36],
            yellow: [0.98, 0.82, 0.18],
            green: [0.28, 0.88, 0.48],
          }[pl.tech_specialty] || [1, 1, 1];
          pushInst("planet", px + pr * 0.95, pY + 0.12, pz - pr * 0.72, 0, 0, 0, 0.065, 0.065, 0.065, 0.03, 0.8, seedIdx, tc, 1.0, 0.85);
        }

        // Ground Units on Planet (Infantry, PDS, Space Dock)
        const gOwnerCol = hexToRgb(this.factionColors[pl.owner] || "#e2e8f0");
        const inf = pl.units?.infantry || 0;
        const pds = pl.units?.pds || 0;
        const sd = pl.units?.space_dock || 0;
        const gm = this.miniScaleMult;

        // Space Dock orbits prominently above the planet with subtle orbital glow ring!
        if (sd > 0) {
          const sdKey = this._resolveUnitMeshKey(pl.owner, "space_dock");
          const sdSc = 0.44 * gm;
          pushInst(sdKey, px, pY + pr + 0.08, pz, 0.12, 0, 0, sdSc, sdSc, sdSc, 0.014, 0.38, idx, gOwnerCol, 1.0, 0.20);
          pushInst("ring", px, pY + pr + 0.06, pz, 0.12, 0, 0, pr * 0.82, 0.35, pr * 0.82, 0.014, -0.5, idx, gOwnerCol, 0.55, 0.55);
        }
        // PDS cannon turret(s) flanking the planet
        const pdsKey = this._resolveUnitMeshKey(pl.owner, "pds");
        for (let k = 0; k < Math.min(pds, 2); k++) {
          const ang = -0.75 + k * 1.5;
          const pdsSc = 0.42 * gm;
          pushInst(pdsKey, px + Math.cos(ang) * (pr + 0.12), 0.08, pz + Math.sin(ang) * (pr + 0.12), 0, -ang + Math.PI * 0.5, 0, pdsSc, pdsSc, pdsSc, 0, 0, 0, gOwnerCol, 1.0, 0.16);
        }
        // Infantry troopers standing around planet front edge (show up to 4 minis representing force)
        const infKey = this._resolveUnitMeshKey(pl.owner, "infantry");
        const infVis = Math.min(inf, 4);
        for (let k = 0; k < infVis; k++) {
          const ang = 0.72 + (k - (infVis - 1) * 0.5) * 0.52;
          const infSc = 0.44 * gm;
          pushInst(infKey, px + Math.cos(ang) * (pr + 0.11), 0.08, pz + Math.sin(ang) * (pr + 0.11), 0, Math.atan2(Math.cos(ang), Math.sin(ang)), 0, infSc, infSc, infSc, 0, 0, 0, gOwnerCol, 1.0, 0.12);
        }
      });

      // Space Fleets (Sculpted 3D TI4 Plastic Miniatures orbiting in 2-tier armada formation!)
      const fleets = Object.entries(sys.space_units || {}).filter(([, fl]) => Object.keys(fl.units || {}).length > 0);
      const isBattle = fleets.length >= 2;
      const sm = this.miniScaleMult;

      fleets.forEach(([fid, fl], fIdx) => {
        const fCol = hexToRgb(this.factionColors[fid] || "#e2e8f0");
        const capitalList = [];
        const fighterList = [];
        // Priority order: Flagship, War Sun, Dreadnought, Carrier, Cruiser, Destroyer, Fighter
        const order = ["flagship", "war_sun", "warsun", "dreadnought", "carrier", "cruiser", "destroyer", "fighter"];
        for (const u of order) {
          const cnt = fl.units[u] || 0;
          const dmg = fl.damaged?.[u] || 0;
          const vis = u === "fighter" ? Math.min(cnt, 4) : Math.min(cnt, 3);
          for (let k = 0; k < vis; k++) {
            const entry = { type: u, damaged: k < dmg };
            if (u === "fighter") fighterList.push(entry);
            else capitalList.push(entry);
          }
        }

        const placeTier = (list, ringR, baseY, arcBase, maxSpan, perShipSpan) => {
          const n = list.length;
          if (n === 0) return;
          const span = isBattle ? maxSpan : Math.min(maxSpan, perShipSpan * Math.max(1, n - 1));
          const scaleMap = {
            flagship: 0.36,
            war_sun: 0.33,
            warsun: 0.33,
            dreadnought: 0.32,
            carrier: 0.31,
            cruiser: 0.29,
            destroyer: 0.28,
            fighter: 0.29,
          };

          list.forEach((sh, sIdx) => {
            const frac = n === 1 ? 0 : (sIdx / (n - 1)) - 0.5;
            const ang = arcBase + frac * span;
            const sx = x + Math.cos(ang) * ringR;
            const sz = z + Math.sin(ang) * ringR;
            const sy = baseY + (sh.type === "flagship" ? 0.04 : 0.0);

            // Ships face toward battle center or smoothly along orbital flight path
            const yaw = isBattle ? Math.atan2(x - sx, z - sz) : (ang + Math.PI * 0.5);
            // Damaged units roll 42 degrees sideways (authentic TI4 sustain damage tabletop convention!)
            const roll = sh.damaged ? 0.74 : (sh.type === "fighter" ? 0.14 : 0.0);
            const pitch = sh.type === "fighter" ? -0.08 : 0.0;

            const sc = (scaleMap[sh.type] || 0.28) * sm;
            const col = sh.damaged ? mixRgb(fCol, [1.0, 0.42, 0.10], 0.36) : fCol;
            const em = sh.damaged ? 0.42 : (sh.type === "flagship" ? 0.22 : 0.10);
            const mKey = this._resolveUnitMeshKey(fid, sh.type);
            pushInst(mKey, sx, sy, sz, pitch, yaw, roll, sc, sc, sc, 0.018, 0, seedIdx + sIdx * 0.85, col, 1.0, em);
          });
        };

        const arcBase = isBattle ? (fIdx === 0 ? Math.PI * 0.86 : -Math.PI * 0.14) : Math.PI * 0.54;
        placeTier(capitalList, 0.58, 0.25, arcBase, isBattle ? 1.50 : 2.35, 0.56);
        placeTier(fighterList, 0.77, 0.40, arcBase + 0.12, isBattle ? 1.35 : 1.90, 0.44);
      });
    }

    // Pack all buckets into WASM shared memory (`instIn`) & local color/emissive arrays
    this.batches = [];
    let cursor = 0;
    const inBuf = this.wasm.instIn;

    for (const [meshKey, items] of Object.entries(buckets)) {
      if (items.length === 0) continue;
      const start = cursor;
      for (let i = 0; i < items.length && cursor < MAX_INSTANCES; i++, cursor++) {
        const it = items[i];
        const o12 = cursor * 12;
        for (let k = 0; k < 12; k++) inBuf[o12 + k] = it[k];
        const o4 = cursor * 4;
        this.instColors[o4 + 0] = it[12];
        this.instColors[o4 + 1] = it[13];
        this.instColors[o4 + 2] = it[14];
        this.instColors[o4 + 3] = it[15];
        this.instEmissive[cursor] = it[16];
      }
      this.batches.push({ meshKey, start, count: cursor - start });
    }
    this.totalInstances = cursor;

    // Upload static per-frame color & emissive buffers once per scene rebuild
    const gl = this.gl;
    if (cursor > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.instColors.subarray(0, cursor * 4));
      gl.bindBuffer(gl.ARRAY_BUFFER, this.emBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.instEmissive.subarray(0, cursor));
    }

    // Rebuild 3D Lines/Arcs (Wormhole bridges, Ship movement trails, Combat lasers, PDS II range)
    this._rebuildLines(alphaPts, betaPts);
  }

  _pushLine(x0, y0, z0, x1, y1, z1, rgba) {
    if (this.lineVertCount + 2 >= 8000) return;
    const vi = this.lineVertCount * 3;
    const ci = this.lineVertCount * 4;
    this.lineVerts[vi + 0] = x0; this.lineVerts[vi + 1] = y0; this.lineVerts[vi + 2] = z0;
    this.lineVerts[vi + 3] = x1; this.lineVerts[vi + 4] = y1; this.lineVerts[vi + 5] = z1;
    for (let k = 0; k < 4; k++) {
      this.lineCols[ci + k] = rgba[k];
      this.lineCols[ci + 4 + k] = rgba[k];
    }
    this.lineVertCount += 2;
  }

  _pushArc(x0, z0, x1, z1, height, rgba, segs = 22) {
    let px = x0, py = 0.25, pz = z0;
    for (let i = 1; i <= segs; i++) {
      const t = i / segs;
      const nx = x0 + (x1 - x0) * t;
      const nz = z0 + (z1 - z0) * t;
      const ny = 0.25 + Math.sin(t * Math.PI) * height;
      this._pushLine(px, py, pz, nx, ny, nz, rgba);
      px = nx; py = ny; pz = nz;
    }
  }

  _rebuildLines(alphaPts, betaPts) {
    this.lineVertCount = 0;
    const state = this.state;
    if (!state) return;

    const travelBan = (state.active_laws || []).some(l => l.agenda_id === "enforced_travel_ban");

    // 1. Wormhole 3D parabolic bridges
    if (this.layers.arcs) {
      const addBridges = (pts, rgb) => {
        const col = travelBan ? [0.95, 0.22, 0.22, 0.25] : [...rgb, 0.55];
        for (let i = 0; i < pts.length; i++) {
          for (let j = i + 1; j < pts.length; j++) {
            this._pushArc(pts[i][0] - 0.52, pts[i][1] - 0.30, pts[j][0] - 0.52, pts[j][1] - 0.30, 1.55, col, 26);
          }
        }
      };
      addBridges(alphaPts, [1.0, 0.55, 0.15]);
      addBridges(betaPts, [0.15, 0.86, 0.98]);
    }

    // 2. Active Event Flight Vector Arcs (SHIPS_MOVED / SHIPS_RETREATED)
    const ev = this.currentEvent;
    if (ev && this.layers.arcs) {
      const p = ev.payload || {};
      if (ev.event_type === "SHIPS_MOVED" && p.to_system) {
        const dst = state.systems[p.to_system];
        const col = [...hexToRgb(this.factionColors[p.faction || ev.actor] || "#38bdf8"), 0.95];
        if (dst) {
          const dPt = axialToWorld(dst.coords[0], dst.coords[1]);
          for (const mv of p.moves || []) {
            const src = state.systems[mv.from_system];
            if (!src) continue;
            const sPt = axialToWorld(src.coords[0], src.coords[1]);
            this._pushArc(sPt.x, sPt.z, dPt.x, dPt.z, 1.15, col, 24);
            this._pushArc(sPt.x, sPt.z, dPt.x, dPt.z, 1.24, [1, 1, 1, 0.55], 24);
          }
        }
      } else if (ev.event_type === "SHIPS_RETREATED" && p.from_system && p.to_system) {
        const src = state.systems[p.from_system], dst = state.systems[p.to_system];
        if (src && dst) {
          const sPt = axialToWorld(src.coords[0], src.coords[1]);
          const dPt = axialToWorld(dst.coords[0], dst.coords[1]);
          this._pushArc(sPt.x, sPt.z, dPt.x, dPt.z, 0.95, [0.98, 0.78, 0.22, 0.92], 20);
        }
      } else if (["COMBAT_ROUND_RESOLVED", "COMBAT_STARTED", "SPACE_CANNON_FIRED", "BOMBARDMENT_RESOLVED", "AFB_RESOLVED"].includes(ev.event_type) && p.system_id) {
        // Combat crossfire laser beams!
        const sys = state.systems[p.system_id];
        if (sys) {
          const pt = axialToWorld(sys.coords[0], sys.coords[1]);
          for (let b = 0; b < 10; b++) {
            const a1 = b * 0.62, a2 = a1 + Math.PI + (b % 3 - 1) * 0.3;
            const c = b % 2 === 0 ? [1.0, 0.32, 0.22, 0.95] : [0.25, 0.92, 1.0, 0.95];
            this._pushLine(
              pt.x + Math.cos(a1) * 0.62, 0.36 + (b % 3) * 0.08, pt.z + Math.sin(a1) * 0.62,
              pt.x + Math.cos(a2) * 0.55, 0.32 + ((b + 1) % 3) * 0.08, pt.z + Math.sin(a2) * 0.55,
              c
            );
          }
        }
      }
    }

    // 3. PDS II / Adjacency Threat Overlay when toggled
    if (this.layers.pdsRange) {
      for (const sys of Object.values(state.systems)) {
        for (const pl of sys.planets || []) {
          if ((pl.units?.pds || 0) > 0 && pl.owner) {
            const ownerState = state.players[pl.owner];
            const hasPds2 = (ownerState?.technologies || []).includes("pds_ii");
            const { x, z } = axialToWorld(sys.coords[0], sys.coords[1]);
            const rad = hasPds2 ? HEX_WORLD_RADIUS * 2.55 : HEX_WORLD_RADIUS * 0.98;
            const rgb = hexToRgb(this.factionColors[pl.owner]);
            const col = [...rgb, hasPds2 ? 0.55 : 0.38];
            const segs = 36;
            for (let i = 0; i < segs; i++) {
              const a0 = (i / segs) * Math.PI * 2;
              const a1 = ((i + 1) / segs) * Math.PI * 2;
              this._pushLine(x + Math.cos(a0) * rad, 0.18, z + Math.sin(a0) * rad, x + Math.cos(a1) * rad, 0.18, z + Math.sin(a1) * rad, col);
            }
          }
        }
      }
    }

    const gl = this.gl;
    if (this.lineVertCount > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.linePosBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.lineVerts.subarray(0, this.lineVertCount * 3));
      gl.bindBuffer(gl.ARRAY_BUFFER, this.lineColBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.lineCols.subarray(0, this.lineVertCount * 4));
    }
  }

  _resizeIfNeeded() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(this.canvas.clientWidth * dpr);
    const h = Math.floor(this.canvas.clientHeight * dpr);
    if (w > 0 && h > 0 && (this.canvas.width !== w || this.canvas.height !== h)) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  _loop(now) {
    if (!this._running) return;
    requestAnimationFrame(this._loop.bind(this));
    if (this._contextLost || this.gl.isContextLost()) {
      this._lastTime = now;
      return;
    }

    const dt = Math.min(0.05, (now - this._lastTime) / 1000);
    this._lastTime = now;
    const tSec = now * 0.001;

    this._frameCount++;
    this._fpsAccum += dt;
    if (this._fpsAccum >= 0.4) {
      this.perf.fps = Math.round(this._frameCount / this._fpsAccum);
      this._frameCount = 0;
      this._fpsAccum = 0;
    }

    // Smooth camera damping
    const damp = 1 - Math.exp(-10 * dt);
    this.cam.yaw += (this.camTarget.yaw - this.cam.yaw) * damp;
    this.cam.pitch += (this.camTarget.pitch - this.cam.pitch) * damp;
    this.cam.dist += (this.camTarget.dist - this.cam.dist) * damp;
    this.cam.targetX += (this.camTarget.targetX - this.cam.targetX) * damp;
    this.cam.targetZ += (this.camTarget.targetZ - this.cam.targetZ) * damp;

    this._resizeIfNeeded();
    const gl = this.gl;
    const w = this.canvas.width, h = this.canvas.height;
    if (w === 0 || h === 0) return;

    // Compute camera matrices
    const cp = Math.cos(this.cam.pitch), sp = Math.sin(this.cam.pitch);
    const cy = Math.cos(this.cam.yaw), sy = Math.sin(this.cam.yaw);
    this.camPos[0] = this.cam.targetX + this.cam.dist * cp * sy;
    this.camPos[1] = this.cam.dist * sp;
    this.camPos[2] = this.cam.targetZ + this.cam.dist * cp * cy;

    mat4Perspective(this.projMat, (42 * Math.PI) / 180, w / h, 0.2, 120.0);
    mat4LookAt(this.viewMat, this.camPos, [this.cam.targetX, 0.0, this.cam.targetZ], [0, 1, 0]);
    mat4Mul(this.vpMat, this.projMat, this.viewMat);

    // Run WASM kernel (builds all 4x4 instance matrices + steps 3D particles in linear memory!)
    const tWasm0 = performance.now();
    let aliveParticles = 0;
    if (this.wasmReady) {
      if (this.totalInstances > 0) {
        this.wasm.exports.build_instance_matrices(this.totalInstances, tSec);
      }
      aliveParticles = this.wasm.exports.step_particles(MAX_PARTICLES, dt);
    }
    this.perf.wasmMs = performance.now() - tWasm0;

    // Upload freshly computed WASM mat4 array directly into WebGL2 GPU buffer!
    if (this.totalInstances > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.matBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.wasm.instOut.subarray(0, this.totalInstances * 16));
    }

    // Begin frame
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.025, 0.042, 0.085, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    let drawCalls = 0;

    // 1. Draw Starfield backdrop
    gl.useProgram(this.progPoint);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.progPoint, "uViewProj"), false, this.vpMat);
    gl.uniform1f(gl.getUniformLocation(this.progPoint, "uPointSize"), 2.4);
    gl.bindVertexArray(this.starVao);
    gl.drawArrays(gl.POINTS, 0, this.starCount);
    drawCalls++;

    // 2. Draw all Instanced 3D Meshes (typically ~14 draw calls for 500+ 3D objects!)
    gl.useProgram(this.progInst);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.progInst, "uViewProj"), false, this.vpMat);
    gl.uniform3fv(gl.getUniformLocation(this.progInst, "uCamPos"), this.camPos);
    gl.uniform1f(gl.getUniformLocation(this.progInst, "uTime"), tSec);

    for (const batch of this.batches) {
      const m = this.meshes[batch.meshKey];
      if (!m || batch.count <= 0) continue;
      gl.bindVertexArray(m.vao);

      // Bind instanced mat4 columns at batch byte offset
      gl.bindBuffer(gl.ARRAY_BUFFER, this.matBuf);
      const matBase = batch.start * 64;
      for (let col = 0; col < 4; col++) {
        const loc = 3 + col;
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, 64, matBase + col * 16);
        gl.vertexAttribDivisor(loc, 1);
      }

      gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
      gl.enableVertexAttribArray(7);
      gl.vertexAttribPointer(7, 4, gl.FLOAT, false, 16, batch.start * 16);
      gl.vertexAttribDivisor(7, 1);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.emBuf);
      gl.enableVertexAttribArray(8);
      gl.vertexAttribPointer(8, 1, gl.FLOAT, false, 4, batch.start * 4);
      gl.vertexAttribDivisor(8, 1);

      gl.drawElementsInstanced(gl.TRIANGLES, m.indexCount, m.indexType || gl.UNSIGNED_SHORT, 0, batch.count);
      drawCalls++;
    }

    // 3. Draw 3D Lines / Wormhole Arcs / Flight Trails / Lasers / PDS Rings
    if (this.lineVertCount > 0) {
      gl.useProgram(this.progLine);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.progLine, "uViewProj"), false, this.vpMat);
      gl.uniform1f(gl.getUniformLocation(this.progLine, "uPointSize"), 1.0);
      gl.bindVertexArray(this.lineVao);
      gl.drawArrays(gl.LINES, 0, this.lineVertCount);
      drawCalls++;
    }

    // 4. Draw WASM-simulated VFX Particles
    if (aliveParticles > 0 && this.wasmReady) {
      const pArr = this.wasm.particles;
      let pOut = 0;
      for (let i = 0; i < MAX_PARTICLES; i++) {
        const life = pArr[i * 8 + 6];
        if (life > 0) {
          this._partPosScratch[pOut * 3 + 0] = pArr[i * 8 + 0];
          this._partPosScratch[pOut * 3 + 1] = pArr[i * 8 + 1];
          this._partPosScratch[pOut * 3 + 2] = pArr[i * 8 + 2];
          this._partColScratch[pOut * 4 + 0] = this.particleColors[i * 4 + 0];
          this._partColScratch[pOut * 4 + 1] = this.particleColors[i * 4 + 1];
          this._partColScratch[pOut * 4 + 2] = this.particleColors[i * 4 + 2];
          this._partColScratch[pOut * 4 + 3] = Math.min(1, life * 1.4);
          pOut++;
        }
      }
      if (pOut > 0) {
        gl.depthMask(false);
        gl.useProgram(this.progPoint);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.progPoint, "uViewProj"), false, this.vpMat);
        gl.uniform1f(gl.getUniformLocation(this.progPoint, "uPointSize"), 9.5);
        gl.bindVertexArray(this.partVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.partPosBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this._partPosScratch.subarray(0, pOut * 3));
        gl.bindBuffer(gl.ARRAY_BUFFER, this.partColBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this._partColScratch.subarray(0, pOut * 4));
        gl.drawArrays(gl.POINTS, 0, pOut);
        gl.depthMask(true);
        drawCalls++;
      }
    }

    gl.bindVertexArray(null);
    this.perf.drawCalls = drawCalls;
    this.perf.instances = this.totalInstances;

    // Notify HUD overlay layer so 2D labels & seat badges track the 3D camera smoothly!
    this.onFrameHud(this.perf);
  }
}

// ---------------------------------------------------------------------------
// Lightweight Interactive 3D Turntable Renderer for the Hangar / STL Studio
// ---------------------------------------------------------------------------

const PREVIEW_VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in float aShade;
uniform mat4 uModel;
uniform mat4 uViewProj;
out vec3 vWorldPos;
out vec3 vWorldNorm;
out vec4 vColor;
out float vShade;
out float vEmissive;
uniform vec4 uColor;
uniform float uEmissive;
void main() {
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vWorldNorm = normalize(mat3(uModel) * aNorm);
  vColor = uColor;
  vShade = aShade;
  vEmissive = uEmissive;
  gl_Position = uViewProj * wp;
}
`;

export class MiniPreviewRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl2", { antialias: true, alpha: true });
    if (!this.gl) return;
    this._contextLost = false;
    this._meshData = null;
    this._initGLObjects();
    canvas.addEventListener("webglcontextlost", e => {
      e.preventDefault();
      this._contextLost = true;
    }, false);
    canvas.addEventListener("webglcontextrestored", () => {
      try {
        this._contextLost = false;
        this.mesh = null;
        this._initGLObjects();
        if (this._meshData) this.mesh = this._upload(this._meshData);
      } catch (err) {
        console.error("Hangar preview: could not rebuild after WebGL context restore:", err);
      }
    }, false);
    this.yaw = 0.65;
    this.pitch = 0.38;
    this.dist = 2.55;
    this.autoSpin = true;
    this.color = [0.23, 0.51, 0.96, 1.0];
    this.mesh = null;
    this.projMat = new Float32Array(16);
    this.viewMat = new Float32Array(16);
    this.vpMat = new Float32Array(16);
    this.modelMat = new Float32Array(16);
    this._running = false;
    this._lastT = performance.now();
    this._bindDrag();
  }

  _initGLObjects() {
    const gl = this.gl;
    this.prog = linkProgram(gl, PREVIEW_VS, INSTANCED_FS);
    this.pedestal = this._upload(createRingMesh(0.74, 0.028, 36, 10));
    this.pedestalDisk = this._upload(createHexTileMesh(0.72, 0.05));
  }

  _upload(data) {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const bufs = [];
    const bindBuf = (loc, arr, size) => {
      const b = gl.createBuffer();
      bufs.push(b);
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
    };
    bindBuf(0, data.positions, 3);
    bindBuf(1, data.normals, 3);
    bindBuf(2, data.shades, 1);
    const ib = gl.createBuffer();
    bufs.push(ib);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, data.indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return {
      vao,
      bufs,
      indexCount: data.indices.length,
      indexType: data.indices instanceof Uint32Array ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT,
      bounds: data.meta?.bounds || [1, 0.5, 1],
    };
  }

  setMesh(data, hexColor = "#3b82f6") {
    if (!this.gl || !data) return;
    this._meshData = data;
    if (this._contextLost || this.gl.isContextLost()) { this.setColor(hexColor); return; }
    if (this.mesh) {
      this.gl.deleteVertexArray(this.mesh.vao);
      for (const b of this.mesh.bufs) this.gl.deleteBuffer(b);
    }
    this.mesh = this._upload(data);
    this.setColor(hexColor);
  }

  setColor(hexColor) {
    const rgb = hexToRgb(hexColor || "#3b82f6");
    this.color = [rgb[0], rgb[1], rgb[2], 1.0];
  }

  _bindDrag() {
    let dragging = false, lx = 0, ly = 0;
    this.canvas.addEventListener("mousedown", e => {
      dragging = true; lx = e.clientX; ly = e.clientY; this.autoSpin = false;
    });
    window.addEventListener("mouseup", () => { dragging = false; });
    window.addEventListener("mousemove", e => {
      if (!dragging) return;
      this.yaw -= (e.clientX - lx) * 0.012;
      this.pitch = Math.max(-0.2, Math.min(1.35, this.pitch + (e.clientY - ly) * 0.01));
      lx = e.clientX; ly = e.clientY;
    });
    this.canvas.addEventListener("wheel", e => {
      e.preventDefault();
      this.dist = Math.max(1.2, Math.min(4.8, this.dist * (e.deltaY > 0 ? 1.08 : 0.92)));
    }, { passive: false });
  }

  start() {
    if (!this.gl || this._running) return;
    this._running = true;
    this._lastT = performance.now();
    const tick = (now) => {
      if (!this._running) return;
      requestAnimationFrame(tick);
      const dt = Math.min(0.05, (now - this._lastT) / 1000);
      this._lastT = now;
      if (this.autoSpin) this.yaw += dt * 0.62;
      this._draw(now * 0.001);
    };
    requestAnimationFrame(tick);
  }

  stop() {
    this._running = false;
  }

  _draw(tSec) {
    const gl = this.gl;
    if (this._contextLost || gl.isContextLost()) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(this.canvas.clientWidth * dpr);
    const h = Math.floor(this.canvas.clientHeight * dpr);
    if (w <= 0 || h <= 0) return;
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w; this.canvas.height = h;
    }

    gl.viewport(0, 0, w, h);
    gl.clearColor(0.03, 0.055, 0.11, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    let fitScale = 1.0;
    let targetY = 0.28;
    if (this.mesh) {
      const b = this.mesh.bounds;
      const horiz = Math.max(b[0] || 0.001, b[2] || 0.001);
      const vert = Math.max(b[1] || 0.001, 0.001);
      fitScale = Math.min(1.20 / horiz, 0.90 / vert);
      targetY = Math.max(0.22, Math.min(0.46, vert * fitScale * 0.46 + 0.05));
    }

    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const camPos = [this.dist * cp * Math.sin(this.yaw), this.dist * sp + targetY, this.dist * cp * Math.cos(this.yaw)];
    mat4Perspective(this.projMat, (36 * Math.PI) / 180, w / h, 0.1, 30.0);
    mat4LookAt(this.viewMat, camPos, [0, targetY, 0], [0, 1, 0]);
    mat4Mul(this.vpMat, this.projMat, this.viewMat);

    gl.useProgram(this.prog);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.prog, "uViewProj"), false, this.vpMat);
    gl.uniform3fv(gl.getUniformLocation(this.prog, "uCamPos"), camPos);
    gl.uniform1f(gl.getUniformLocation(this.prog, "uTime"), tSec);

    const drawObj = (obj, ty, sc, col, em) => {
      this.modelMat.fill(0);
      this.modelMat[0] = sc; this.modelMat[5] = sc; this.modelMat[10] = sc; this.modelMat[15] = 1;
      this.modelMat[13] = ty;
      gl.uniformMatrix4fv(gl.getUniformLocation(this.prog, "uModel"), false, this.modelMat);
      gl.uniform4fv(gl.getUniformLocation(this.prog, "uColor"), col);
      gl.uniform1f(gl.getUniformLocation(this.prog, "uEmissive"), em);
      gl.bindVertexArray(obj.vao);
      gl.drawElements(gl.TRIANGLES, obj.indexCount, obj.indexType, 0);
    };

    // Illuminated tabletop pedestal base
    drawObj(this.pedestalDisk, -0.025, 1.0, [0.09, 0.14, 0.25, 1.0], 0.05);
    drawObj(this.pedestal, 0.015, 1.0, [this.color[0], this.color[1], this.color[2], 0.9], 0.65);

    if (this.mesh) {
      const hoverY = 0.05 + Math.sin(tSec * 2.1) * 0.022;
      drawObj(this.mesh, hoverY, fitScale, this.color, 0.08);
    }
    gl.bindVertexArray(null);
  }
}
