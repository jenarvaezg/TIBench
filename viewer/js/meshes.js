// Procedural 3D miniature geometry builders for WebGL2 GPU instancing.
// Every mesh returns { positions: Float32Array, normals: Float32Array, shades: Float32Array, indices: Uint16Array }.
// `shades` (0..1 per vertex) lets parts of a ship have metallic highlights, dark vents, or bright bridges!

class MeshBuilder {
  constructor() {
    this.pos = [];
    this.norm = [];
    this.shade = [];
    this.idx = [];
  }

  _pushTri(a, b, c, shade = 1.0) {
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len; ny /= len; nz /= len;

    const base = this.pos.length / 3;
    for (const p of [a, b, c]) {
      this.pos.push(p[0], p[1], p[2]);
      this.norm.push(nx, ny, nz);
      this.shade.push(shade);
    }
    this.idx.push(base, base + 1, base + 2);
  }

  quad(a, b, c, d, shade = 1.0) {
    this._pushTri(a, b, c, shade);
    this._pushTri(a, c, d, shade);
  }

  box(cx, cy, cz, sx, sy, sz, shade = 1.0) {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const x0 = cx - hx, x1 = cx + hx;
    const y0 = cy - hy, y1 = cy + hy;
    const z0 = cz - hz, z1 = cz + hz;
    // Top (+Y)
    this.quad([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], shade * 1.08);
    // Bottom (-Y)
    this.quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], shade * 0.65);
    // Front (+Z)
    this.quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], shade * 0.95);
    // Back (-Z)
    this.quad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], shade * 0.85);
    // Right (+X)
    this.quad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], shade * 0.9);
    // Left (-X)
    this.quad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], shade * 0.9);
  }

  // Tapered prism / wedge along Z (great for ship hulls!)
  taperBox(cx, cy, cz, wBack, wFront, hBack, hFront, len, shade = 1.0) {
    const z0 = cz - len * 0.5; // back
    const z1 = cz + len * 0.5; // front (+Z nose)
    const xb = wBack * 0.5, xf = wFront * 0.5;
    const yb0 = cy - hBack * 0.5, yb1 = cy + hBack * 0.5;
    const yf0 = cy - hFront * 0.5, yf1 = cy + hFront * 0.5;

    const b00 = [cx - xb, yb0, z0], b10 = [cx + xb, yb0, z0];
    const b11 = [cx + xb, yb1, z0], b01 = [cx - xb, yb1, z0];
    const f00 = [cx - xf, yf0, z1], f10 = [cx + xf, yf0, z1];
    const f11 = [cx + xf, yf1, z1], f01 = [cx - xf, yf1, z1];

    this.quad(f01, f11, b11, b01, shade * 1.08); // top
    this.quad(b00, b10, f10, f00, shade * 0.65); // bottom
    this.quad(f00, f10, f11, f01, shade * 1.02); // front
    this.quad(b10, b00, b01, b11, shade * 0.78); // back
    this.quad(f10, b10, b11, f11, shade * 0.92); // right
    this.quad(b00, f00, f01, b01, shade * 0.92); // left
  }

  cylinder(cx, cy, cz, rBottom, rTop, height, segs = 12, shade = 1.0, rotOffset = 0) {
    const y0 = cy - height * 0.5;
    const y1 = cy + height * 0.5;
    const bot = [], top = [];
    for (let i = 0; i < segs; i++) {
      const a = rotOffset + (i / segs) * Math.PI * 2;
      const ca = Math.cos(a), sa = Math.sin(a);
      bot.push([cx + ca * rBottom, y0, cz + sa * rBottom]);
      top.push([cx + ca * rTop, y1, cz + sa * rTop]);
    }
    for (let i = 0; i < segs; i++) {
      const n = (i + 1) % segs;
      this.quad(bot[n], bot[i], top[i], top[n], shade * 0.9);
      if (rTop > 1e-4) this._pushTri([cx, y1, cz], top[n], top[i], shade * 1.1);
      if (rBottom > 1e-4) this._pushTri([cx, y0, cz], bot[i], bot[n], shade * 0.65);
    }
  }

  build() {
    return {
      positions: new Float32Array(this.pos),
      normals: new Float32Array(this.norm),
      shades: new Float32Array(this.shade),
      indices: new Uint16Array(this.idx),
    };
  }
}

export function createHexTileMesh(radius = 0.965, height = 0.14) {
  const mb = new MeshBuilder();
  const rInner = radius * 0.94;
  const topY = height * 0.5;
  const bevelY = height * 0.34;
  const botY = -height * 0.5;
  const topInner = [], topOuter = [], botOuter = [];

  for (let i = 0; i < 6; i++) {
    // Pointy-top hex angles matching axialToPixel (60*i - 30 deg)
    const a = ((60 * i - 30) * Math.PI) / 180;
    const ca = Math.cos(a), sa = Math.sin(a);
    topInner.push([ca * rInner, topY, sa * rInner]);
    topOuter.push([ca * radius, bevelY, sa * radius]);
    botOuter.push([ca * radius, botY, sa * radius]);
  }
  const centerTop = [0, topY, 0];
  for (let i = 0; i < 6; i++) {
    const n = (i + 1) % 6;
    mb._pushTri(centerTop, topInner[n], topInner[i], 1.0);
    mb.quad(topOuter[n], topOuter[i], topInner[i], topInner[n], 1.25);
    mb.quad(botOuter[n], botOuter[i], topOuter[i], topOuter[n], 0.55);
  }
  return mb.build();
}

export function createHexBorderMesh(rOut = 0.985, rIn = 0.905, height = 0.04) {
  const mb = new MeshBuilder();
  const y0 = 0, y1 = height;
  const out0 = [], out1 = [], in0 = [], in1 = [];
  for (let i = 0; i < 6; i++) {
    const a = ((60 * i - 30) * Math.PI) / 180;
    const ca = Math.cos(a), sa = Math.sin(a);
    out0.push([ca * rOut, y0, sa * rOut]);
    out1.push([ca * rOut, y1, sa * rOut]);
    in0.push([ca * rIn, y0, sa * rIn]);
    in1.push([ca * rIn, y1, sa * rIn]);
  }
  for (let i = 0; i < 6; i++) {
    const n = (i + 1) % 6;
    mb.quad(out1[n], out1[i], in1[i], in1[n], 1.2);
    mb.quad(out0[n], out0[i], out1[i], out1[n], 0.85);
    mb.quad(in1[n], in1[i], in0[i], in0[n], 0.85);
  }
  return mb.build();
}

export function createSphereMesh(latSegs = 14, lonSegs = 20) {
  const pos = [], norm = [], shade = [], idx = [];
  for (let y = 0; y <= latSegs; y++) {
    const v = y / latSegs;
    const phi = v * Math.PI;
    for (let x = 0; x <= lonSegs; x++) {
      const u = x / lonSegs;
      const theta = u * Math.PI * 2;
      const nx = Math.sin(phi) * Math.cos(theta);
      const ny = Math.cos(phi);
      const nz = Math.sin(phi) * Math.sin(theta);
      // Subtle organic continental surface shading baked into vertex shade
      const n1 = Math.sin(nx * 5.2 + nz * 3.7) * Math.cos(ny * 4.8 - nx * 2.1);
      const n2 = Math.sin(ny * 9.0 + nz * 6.5) * 0.5;
      const band = Math.abs(ny) > 0.82 ? 0.15 : 0; // subtle polar cap highlight
      const s = Math.max(0.62, Math.min(1.25, 0.96 + (n1 + n2) * 0.16 + band));
      pos.push(nx, ny, nz);
      norm.push(nx, ny, nz);
      shade.push(s);
    }
  }
  const stride = lonSegs + 1;
  for (let y = 0; y < latSegs; y++) {
    for (let x = 0; x < lonSegs; x++) {
      const a = y * stride + x;
      const b = a + stride;
      idx.push(a, a + 1, b);
      idx.push(b, a + 1, b + 1);
    }
  }
  return {
    positions: new Float32Array(pos),
    normals: new Float32Array(norm),
    shades: new Float32Array(shade),
    indices: new Uint16Array(idx),
  };
}

export function createRingMesh(majorR = 1.0, tubeR = 0.08, segs = 28, tubeSegs = 8) {
  const pos = [], norm = [], shade = [], idx = [];
  for (let i = 0; i <= segs; i++) {
    const u = (i / segs) * Math.PI * 2;
    const cu = Math.cos(u), su = Math.sin(u);
    for (let j = 0; j <= tubeSegs; j++) {
      const v = (j / tubeSegs) * Math.PI * 2;
      const cv = Math.cos(v), sv = Math.sin(v);
      const r = majorR + tubeR * cv;
      pos.push(r * cu, tubeR * sv, r * su);
      norm.push(cv * cu, sv, cv * su);
      shade.push(0.95 + 0.2 * sv);
    }
  }
  const stride = tubeSegs + 1;
  for (let i = 0; i < segs; i++) {
    for (let j = 0; j < tubeSegs; j++) {
      const a = i * stride + j;
      const b = a + stride;
      idx.push(a, b, a + 1);
      idx.push(b, b + 1, a + 1);
    }
  }
  return {
    positions: new Float32Array(pos),
    normals: new Float32Array(norm),
    shades: new Float32Array(shade),
    indices: new Uint16Array(idx),
  };
}

export function createFlagshipMesh() {
  const mb = new MeshBuilder();
  // Massive central command hull
  mb.taperBox(0, 0.08, 0.0, 0.44, 0.24, 0.14, 0.10, 1.05, 1.0);
  // Twin forward armored prongs
  mb.taperBox(-0.22, 0.07, 0.36, 0.14, 0.05, 0.10, 0.06, 0.56, 1.08);
  mb.taperBox(0.22, 0.07, 0.36, 0.14, 0.05, 0.10, 0.06, 0.56, 1.08);
  // Swept mid-hull armor wings
  mb.taperBox(-0.34, 0.06, -0.10, 0.22, 0.10, 0.08, 0.05, 0.52, 0.92);
  mb.taperBox(0.34, 0.06, -0.10, 0.22, 0.10, 0.08, 0.05, 0.52, 0.92);
  // Tiered command citadel & bridge tower
  mb.box(0, 0.18, -0.12, 0.24, 0.11, 0.34, 1.18);
  mb.box(0, 0.27, -0.18, 0.14, 0.09, 0.18, 1.32);
  // Twin rear engine nacelles
  mb.box(-0.18, 0.07, -0.52, 0.12, 0.10, 0.16, 0.78);
  mb.box(0.18, 0.07, -0.52, 0.12, 0.10, 0.16, 0.78);
  return mb.build();
}

export function createDreadnoughtMesh() {
  const mb = new MeshBuilder();
  // Heavy angular spine
  mb.taperBox(0, 0.07, -0.04, 0.36, 0.22, 0.12, 0.09, 0.86, 1.0);
  // Iconic TI4 twin forward pincers
  mb.taperBox(-0.14, 0.06, 0.34, 0.11, 0.04, 0.09, 0.05, 0.44, 1.1);
  mb.taperBox(0.14, 0.06, 0.34, 0.11, 0.04, 0.09, 0.05, 0.44, 1.1);
  // Dorsal armored bridge block
  mb.box(0, 0.16, -0.16, 0.20, 0.10, 0.26, 1.2);
  // Side thruster fins
  mb.box(-0.24, 0.06, -0.24, 0.12, 0.08, 0.28, 0.85);
  mb.box(0.24, 0.06, -0.24, 0.12, 0.08, 0.28, 0.85);
  return mb.build();
}

export function createCarrierMesh() {
  const mb = new MeshBuilder();
  // Broad flat hangar deck
  mb.box(0, 0.06, 0.0, 0.46, 0.08, 0.78, 1.0);
  // Twin side cargo/fighter bays
  mb.taperBox(-0.26, 0.06, 0.04, 0.12, 0.10, 0.11, 0.09, 0.68, 0.9);
  mb.taperBox(0.26, 0.06, 0.04, 0.12, 0.10, 0.11, 0.09, 0.68, 0.9);
  // Offset island control tower (classic aircraft/space carrier silhouette)
  mb.box(0.14, 0.15, -0.16, 0.10, 0.12, 0.22, 1.25);
  return mb.build();
}

export function createCruiserMesh() {
  const mb = new MeshBuilder();
  // Sleek long spearhead hull
  mb.taperBox(0, 0.06, 0.04, 0.22, 0.04, 0.09, 0.04, 0.86, 1.05);
  // Swept mid wings
  mb.taperBox(0, 0.05, -0.14, 0.44, 0.18, 0.05, 0.04, 0.34, 0.92);
  // Dorsal fin
  mb.taperBox(0, 0.12, -0.18, 0.06, 0.02, 0.10, 0.04, 0.32, 1.22);
  return mb.build();
}

export function createDestroyerMesh() {
  const mb = new MeshBuilder();
  // Agile forked hull
  mb.taperBox(0, 0.05, -0.05, 0.16, 0.06, 0.07, 0.05, 0.56, 1.0);
  mb.taperBox(-0.11, 0.05, 0.20, 0.06, 0.02, 0.05, 0.03, 0.34, 1.12);
  mb.taperBox(0.11, 0.05, 0.20, 0.06, 0.02, 0.05, 0.03, 0.34, 1.12);
  // Swept interceptor wings
  mb.taperBox(0, 0.05, -0.14, 0.40, 0.12, 0.04, 0.03, 0.22, 0.9);
  return mb.build();
}

export function createFighterMesh() {
  const mb = new MeshBuilder();
  // Crisp delta wing starfighter
  mb.taperBox(0, 0.04, 0.0, 0.36, 0.03, 0.05, 0.03, 0.42, 1.05);
  mb.box(0, 0.07, -0.04, 0.08, 0.05, 0.16, 1.25);
  return mb.build();
}

export function createInfantryMesh() {
  const mb = new MeshBuilder();
  // Tabletop miniature base
  mb.cylinder(0, 0.02, 0, 0.20, 0.18, 0.04, 8, 0.8);
  // Armored torso + pauldrons
  mb.taperBox(0, 0.15, 0, 0.16, 0.20, 0.20, 0.20, 0.12, 1.05);
  // Helmet head
  mb.cylinder(0, 0.30, 0, 0.085, 0.07, 0.10, 8, 1.25);
  return mb.build();
}

export function createPdsMesh() {
  const mb = new MeshBuilder();
  // Fortified octagonal bunker base
  mb.cylinder(0, 0.06, 0, 0.28, 0.22, 0.12, 6, 0.95);
  // Turret dome
  mb.cylinder(0, 0.16, 0, 0.16, 0.10, 0.10, 8, 1.15);
  // Cannon barrel extending upward/forward
  mb.taperBox(0, 0.24, 0.16, 0.06, 0.04, 0.06, 0.04, 0.32, 1.3);
  return mb.build();
}

export function createSpaceDockMesh() {
  const mb = new MeshBuilder();
  // Outer octagonal drydock ring built from 8 segments
  const segs = 8, r = 0.34;
  for (let i = 0; i < segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    const x = Math.cos(a) * r, z = Math.sin(a) * r;
    mb.box(x, 0.06, z, 0.15, 0.07, 0.15, 1.05);
  }
  // 4 radial gantry arms
  mb.box(0, 0.06, 0, 0.66, 0.05, 0.08, 0.9);
  mb.box(0, 0.06, 0, 0.08, 0.05, 0.66, 0.9);
  // Central reactor core
  mb.cylinder(0, 0.09, 0, 0.13, 0.11, 0.14, 8, 1.3);
  return mb.build();
}

export function createCommandTokenMesh() {
  const mb = new MeshBuilder();
  // Authentic TI4 chunky triangle command chit
  mb.cylinder(0, 0.045, 0, 0.24, 0.21, 0.09, 3, 1.15, -Math.PI / 2);
  mb.cylinder(0, 0.10, 0, 0.11, 0.09, 0.03, 3, 1.35, -Math.PI / 2);
  return mb.build();
}

export function createSpeakerTokenMesh() {
  const mb = new MeshBuilder();
  mb.cylinder(0, 0.05, 0, 0.34, 0.28, 0.10, 6, 1.0);
  mb.cylinder(0, 0.22, 0, 0.22, 0.02, 0.26, 6, 1.35);
  return mb.build();
}

export function createAsteroidMesh() {
  const mb = new MeshBuilder();
  mb.cylinder(0, 0, 0, 0.22, 0.15, 0.24, 5, 0.9);
  mb.box(0.08, 0.06, -0.05, 0.20, 0.16, 0.18, 0.8);
  mb.box(-0.07, -0.04, 0.07, 0.17, 0.15, 0.19, 1.05);
  return mb.build();
}

export function createTableBaseMesh(radius = 8.4) {
  const mb = new MeshBuilder();
  mb.cylinder(0, -0.26, 0, radius, radius * 0.985, 0.28, 36, 0.95);
  mb.cylinder(0, -0.48, 0, radius * 0.92, radius * 0.96, 0.22, 36, 0.65);
  return mb.build();
}

export function createUnitCubeMesh() {
  const mb = new MeshBuilder();
  mb.box(0, 0, 0, 1, 1, 1, 1.0);
  return mb.build();
}
