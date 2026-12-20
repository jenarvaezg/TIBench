"""Deterministic zero-dependency WebAssembly binary builder for TI4-Bench 3D viewer.

Generates `viewer/wasm/sim_kernel.wasm` and `viewer/js/wasm_inline.js` (base64 fallback
so WebAssembly executes natively even when opening `viewer/index.html` over `file://`).

Exported WASM functions:
  - memory: 4 pages (256 KiB) shared linear memory
  - build_instance_matrices(count: i32, time: f32) -> void
      Reads `count` instance specs (12 f32 each at offset 0) and writes `count`
      column-major 4x4 WebGL2 matrices (16 f32 each at offset 98304).
  - step_particles(count: i32, dt: f32) -> i32
      Advances `count` 3D particles (8 f32 each at offset 229376) in place and
      returns the number of active particles remaining.
  - pick_hex(roX, roY, roZ, rdX, rdY, rdZ, planeY, hexRadius, hexCount) -> i32
      Ray-plane intersection + nearest-hex lookup over `hexCount` centers (2 f32
      each at offset 245760). Returns winning index or -1.
"""

from __future__ import annotations

import base64
import math
import struct
from pathlib import Path

# WASM type encodings
I32 = 0x7F
F32 = 0x7D

# WASM opcodes
OP_UNREACHABLE = 0x00
OP_BLOCK = 0x02
OP_LOOP = 0x03
OP_IF = 0x04
OP_ELSE = 0x05
OP_END = 0x0B
OP_BR = 0x0C
OP_BR_IF = 0x0D
OP_RETURN = 0x0F
OP_CALL = 0x10

OP_LOCAL_GET = 0x20
OP_LOCAL_SET = 0x21
OP_LOCAL_TEE = 0x22

OP_F32_LOAD = 0x2A
OP_F32_STORE = 0x38

OP_I32_CONST = 0x41
OP_F32_CONST = 0x43

OP_I32_LT_S = 0x48
OP_I32_GE_S = 0x4E
OP_F32_LT = 0x5D
OP_F32_GT = 0x5E
OP_F32_LE = 0x5F
OP_F32_GE = 0x60

OP_I32_ADD = 0x6A
OP_I32_MUL = 0x6C

OP_F32_ABS = 0x8B
OP_F32_NEG = 0x8C
OP_F32_FLOOR = 0x8E
OP_F32_ADD = 0x92
OP_F32_SUB = 0x93
OP_F32_MUL = 0x94
OP_F32_DIV = 0x95

VOID_BLOCK = 0x40

# Shared memory byte offsets (4 pages = 262,144 bytes)
INST_IN_OFFSET = 0          # 2048 * 12 * 4 = 98,304 bytes
INST_OUT_OFFSET = 98304     # 2048 * 16 * 4 = 131,072 bytes
PARTICLE_OFFSET = 229376    # 512 * 8 * 4 = 16,384 bytes
HEX_OFFSET = 245760         # 64 * 2 * 4 = 512 bytes


def uleb128(n: int) -> bytes:
    assert n >= 0
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n != 0:
            byte |= 0x80
        out.append(byte)
        if n == 0:
            break
    return bytes(out)


def sleb128(n: int) -> bytes:
    out = bytearray()
    more = True
    while more:
        byte = n & 0x7F
        n >>= 7
        if (n == 0 and (byte & 0x40) == 0) or (n == -1 and (byte & 0x40) != 0):
            more = False
        else:
            byte |= 0x80
        out.append(byte)
    return bytes(out)


def f32_bytes(val: float) -> bytes:
    return struct.pack("<f", float(val))


def section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + uleb128(len(payload)) + payload


def vec(items: list[bytes]) -> bytes:
    return uleb128(len(items)) + b"".join(items)


class CodeBuilder:
    def __init__(self) -> None:
        self.buf = bytearray()

    def op(self, opcode: int) -> "CodeBuilder":
        self.buf.append(opcode)
        return self

    def i32(self, v: int) -> "CodeBuilder":
        self.buf.append(OP_I32_CONST)
        self.buf.extend(sleb128(v))
        return self

    def f32(self, v: float) -> "CodeBuilder":
        self.buf.append(OP_F32_CONST)
        self.buf.extend(f32_bytes(v))
        return self

    def get(self, idx: int) -> "CodeBuilder":
        self.buf.append(OP_LOCAL_GET)
        self.buf.extend(uleb128(idx))
        return self

    def set(self, idx: int) -> "CodeBuilder":
        self.buf.append(OP_LOCAL_SET)
        self.buf.extend(uleb128(idx))
        return self

    def tee(self, idx: int) -> "CodeBuilder":
        self.buf.append(OP_LOCAL_TEE)
        self.buf.extend(uleb128(idx))
        return self

    def call(self, fn_idx: int) -> "CodeBuilder":
        self.buf.append(OP_CALL)
        self.buf.extend(uleb128(fn_idx))
        return self

    def f32_load(self, offset: int = 0) -> "CodeBuilder":
        self.buf.append(OP_F32_LOAD)
        self.buf.extend(uleb128(2))  # align=4 (2^2)
        self.buf.extend(uleb128(offset))
        return self

    def f32_store(self, offset: int = 0) -> "CodeBuilder":
        self.buf.append(OP_F32_STORE)
        self.buf.extend(uleb128(2))  # align=4 (2^2)
        self.buf.extend(uleb128(offset))
        return self

    def block(self) -> "CodeBuilder":
        self.buf.append(OP_BLOCK)
        self.buf.append(VOID_BLOCK)
        return self

    def loop(self) -> "CodeBuilder":
        self.buf.append(OP_LOOP)
        self.buf.append(VOID_BLOCK)
        return self

    def if_(self) -> "CodeBuilder":
        self.buf.append(OP_IF)
        self.buf.append(VOID_BLOCK)
        return self

    def else_(self) -> "CodeBuilder":
        self.buf.append(OP_ELSE)
        return self

    def end(self) -> "CodeBuilder":
        self.buf.append(OP_END)
        return self

    def br(self, depth: int) -> "CodeBuilder":
        self.buf.append(OP_BR)
        self.buf.extend(uleb128(depth))
        return self

    def br_if(self, depth: int) -> "CodeBuilder":
        self.buf.append(OP_BR_IF)
        self.buf.extend(uleb128(depth))
        return self


def encode_func_body(locals_decl: list[tuple[int, int]], code: CodeBuilder) -> bytes:
    loc_bytes = vec([uleb128(cnt) + bytes([vtype]) for cnt, vtype in locals_decl])
    body = loc_bytes + bytes(code.buf) + bytes([OP_END])
    return uleb128(len(body)) + body


def build_fast_sin_body() -> bytes:
    """Function 0: fast_sin(x: f32) -> f32.

    Reduces x to [-pi, pi], then evaluates accurate minimax approximation:
      y = (4/pi)*x - (4/pi^2)*x*|x|
      sin(x) ~= 0.225*(y*|y| - y) + y
    Max error < 0.0011 across all real numbers, branchless & ultra-fast.
    """
    # params: 0=x (f32)
    # locals: 1=xr (f32), 2=y (f32)
    c = CodeBuilder()
    two_pi = 2.0 * math.pi
    inv_two_pi = 1.0 / two_pi
    four_over_pi = 4.0 / math.pi
    four_over_pi2 = 4.0 / (math.pi * math.pi)

    # xr = x - two_pi * floor((x + pi) * inv_two_pi)
    c.get(0)
    c.f32(two_pi)
    c.get(0).f32(math.pi).op(OP_F32_ADD).f32(inv_two_pi).op(OP_F32_MUL).op(OP_F32_FLOOR)
    c.op(OP_F32_MUL).op(OP_F32_SUB).set(1)

    # y = four_over_pi * xr - four_over_pi2 * xr * abs(xr)
    c.f32(four_over_pi).get(1).op(OP_F32_MUL)
    c.f32(four_over_pi2).get(1).op(OP_F32_MUL).get(1).op(OP_F32_ABS).op(OP_F32_MUL)
    c.op(OP_F32_SUB).set(2)

    # return 0.225 * (y * abs(y) - y) + y
    c.f32(0.225).get(2).get(2).op(OP_F32_ABS).op(OP_F32_MUL).get(2).op(OP_F32_SUB).op(OP_F32_MUL)
    c.get(2).op(OP_F32_ADD)
    return encode_func_body([(2, F32)], c)


def build_instance_matrices_body() -> bytes:
    """Function 1: build_instance_matrices(count: i32, time: f32) -> void."""
    # params: 0=count (i32), 1=time (f32)
    # locals:
    #   i32: 2=i, 3=in_ptr, 4=out_ptr
    #   f32: 5=bx, 6=by, 7=bz, 8=rx, 9=ry, 10=rz, 11=sx, 12=sy, 13=sz,
    #        14=amp, 15=spin, 16=phase,
    #        17=cx, 18=sx_, 19=cy, 20=sy_, 21=cz, 22=sz_, 23=y_final
    c = CodeBuilder()
    half_pi = math.pi * 0.5

    c.i32(0).set(2)
    c.block().loop()
    # if i >= count: break out of block
    c.get(2).get(0).op(OP_I32_GE_S).br_if(1)

    # in_ptr = INST_IN_OFFSET + i * 48
    c.i32(INST_IN_OFFSET).get(2).i32(48).op(OP_I32_MUL).op(OP_I32_ADD).set(3)
    # out_ptr = INST_OUT_OFFSET + i * 64
    c.i32(INST_OUT_OFFSET).get(2).i32(64).op(OP_I32_MUL).op(OP_I32_ADD).set(4)

    # Load 12 floats from in_ptr
    for k, loc in enumerate(range(5, 17)):
        c.get(3).f32_load(k * 4).set(loc)

    # y_final = by + fast_sin(time * 2.2 + phase) * amp
    c.get(6)
    c.get(1).f32(2.2).op(OP_F32_MUL).get(16).op(OP_F32_ADD).call(0)
    c.get(14).op(OP_F32_MUL).op(OP_F32_ADD).set(23)

    # ry = ry + time * spin
    c.get(9).get(1).get(15).op(OP_F32_MUL).op(OP_F32_ADD).set(9)

    # sx_ = sin(rx), cx = sin(rx + pi/2)
    c.get(8).call(0).set(18)
    c.get(8).f32(half_pi).op(OP_F32_ADD).call(0).set(17)
    # sy_ = sin(ry), cy = sin(ry + pi/2)
    c.get(9).call(0).set(20)
    c.get(9).f32(half_pi).op(OP_F32_ADD).call(0).set(19)
    # sz_ = sin(rz), cz = sin(rz + pi/2)
    c.get(10).call(0).set(22)
    c.get(10).f32(half_pi).op(OP_F32_ADD).call(0).set(21)

    # Col 0 (scaled by sx=11)
    # m00 = (cy*cz + sy_*sx_*sz_) * sx
    c.get(4)
    c.get(19).get(21).op(OP_F32_MUL)
    c.get(20).get(18).op(OP_F32_MUL).get(22).op(OP_F32_MUL)
    c.op(OP_F32_ADD).get(11).op(OP_F32_MUL).f32_store(0)

    # m01 = (cx*sz_) * sx
    c.get(4)
    c.get(17).get(22).op(OP_F32_MUL).get(11).op(OP_F32_MUL).f32_store(4)

    # m02 = (-sy_*cz + cy*sx_*sz_) * sx
    c.get(4)
    c.get(20).op(OP_F32_NEG).get(21).op(OP_F32_MUL)
    c.get(19).get(18).op(OP_F32_MUL).get(22).op(OP_F32_MUL)
    c.op(OP_F32_ADD).get(11).op(OP_F32_MUL).f32_store(8)

    # m03 = 0
    c.get(4).f32(0.0).f32_store(12)

    # Col 1 (scaled by sy=12)
    # m10 = (-cy*sz_ + sy_*sx_*cz) * sy
    c.get(4)
    c.get(19).op(OP_F32_NEG).get(22).op(OP_F32_MUL)
    c.get(20).get(18).op(OP_F32_MUL).get(21).op(OP_F32_MUL)
    c.op(OP_F32_ADD).get(12).op(OP_F32_MUL).f32_store(16)

    # m11 = (cx*cz) * sy
    c.get(4)
    c.get(17).get(21).op(OP_F32_MUL).get(12).op(OP_F32_MUL).f32_store(20)

    # m12 = (sy_*sz_ + cy*sx_*cz) * sy
    c.get(4)
    c.get(20).get(22).op(OP_F32_MUL)
    c.get(19).get(18).op(OP_F32_MUL).get(21).op(OP_F32_MUL)
    c.op(OP_F32_ADD).get(12).op(OP_F32_MUL).f32_store(24)

    # m13 = 0
    c.get(4).f32(0.0).f32_store(28)

    # Col 2 (scaled by sz=13)
    # m20 = (sy_*cx) * sz
    c.get(4)
    c.get(20).get(17).op(OP_F32_MUL).get(13).op(OP_F32_MUL).f32_store(32)

    # m21 = (-sx_) * sz
    c.get(4)
    c.get(18).op(OP_F32_NEG).get(13).op(OP_F32_MUL).f32_store(36)

    # m22 = (cy*cx) * sz
    c.get(4)
    c.get(19).get(17).op(OP_F32_MUL).get(13).op(OP_F32_MUL).f32_store(40)

    # m23 = 0
    c.get(4).f32(0.0).f32_store(44)

    # Col 3 (translation)
    c.get(4).get(5).f32_store(48)
    c.get(4).get(23).f32_store(52)
    c.get(4).get(7).f32_store(56)
    c.get(4).f32(1.0).f32_store(60)

    # i += 1; continue loop
    c.get(2).i32(1).op(OP_I32_ADD).set(2)
    c.br(0)
    c.end().end()

    return encode_func_body([(3, I32), (19, F32)], c)


def build_step_particles_body() -> bytes:
    """Function 2: step_particles(count: i32, dt: f32) -> i32."""
    # params: 0=count (i32), 1=dt (f32)
    # locals:
    #   i32: 2=i, 3=ptr, 4=alive
    #   f32: 5=life, 6=damp, 7=vx, 8=vy, 9=vz
    c = CodeBuilder()
    c.i32(0).set(2)
    c.i32(0).set(4)
    c.block().loop()
    c.get(2).get(0).op(OP_I32_GE_S).br_if(1)

    # ptr = PARTICLE_OFFSET + i * 32
    c.i32(PARTICLE_OFFSET).get(2).i32(32).op(OP_I32_MUL).op(OP_I32_ADD).set(3)

    # life = mem[ptr+24]
    c.get(3).f32_load(24).set(5)
    c.get(5).f32(0.0).op(OP_F32_GT).if_()
    # life -= dt
    c.get(5).get(1).op(OP_F32_SUB).set(5)
    c.get(3).get(5).f32_store(24)
    c.get(5).f32(0.0).op(OP_F32_GT).if_()
    # alive += 1
    c.get(4).i32(1).op(OP_I32_ADD).set(4)
    # damp = 1.0 - drag * dt; if damp < 0: damp = 0
    c.f32(1.0).get(3).f32_load(28).get(1).op(OP_F32_MUL).op(OP_F32_SUB).set(6)
    c.get(6).f32(0.0).op(OP_F32_LT).if_().f32(0.0).set(6).end()

    # Load vx, vy, vz
    c.get(3).f32_load(12).set(7)
    c.get(3).f32_load(16).set(8)
    c.get(3).f32_load(20).set(9)

    # pos += vel * dt
    c.get(3).get(3).f32_load(0).get(7).get(1).op(OP_F32_MUL).op(OP_F32_ADD).f32_store(0)
    c.get(3).get(3).f32_load(4).get(8).get(1).op(OP_F32_MUL).op(OP_F32_ADD).f32_store(4)
    c.get(3).get(3).f32_load(8).get(9).get(1).op(OP_F32_MUL).op(OP_F32_ADD).f32_store(8)

    # vel *= damp
    c.get(3).get(7).get(6).op(OP_F32_MUL).f32_store(12)
    c.get(3).get(8).get(6).op(OP_F32_MUL).f32_store(16)
    c.get(3).get(9).get(6).op(OP_F32_MUL).f32_store(20)
    c.end()
    c.end()

    c.get(2).i32(1).op(OP_I32_ADD).set(2)
    c.br(0)
    c.end().end()
    c.get(4)
    return encode_func_body([(3, I32), (5, F32)], c)


def build_pick_hex_body() -> bytes:
    """Function 3: pick_hex(roX, roY, roZ, rdX, rdY, rdZ, planeY, hexRadius, hexCount) -> i32."""
    # params: 0..7=f32 (roX, roY, roZ, rdX, rdY, rdZ, planeY, hexRadius), 8=hexCount (i32)
    # locals:
    #   i32: 9=i, 10=bestIdx, 11=ptr
    #   f32: 12=t, 13=hx, 14=hz, 15=bestDist2, 16=dx, 17=dz, 18=d2
    c = CodeBuilder()

    # If abs(rdY) < 1e-5 -> return -1
    c.get(4).op(OP_F32_ABS).f32(1e-5).op(OP_F32_LT).if_()
    c.i32(-1).op(OP_RETURN)
    c.end()

    # t = (planeY - roY) / rdY
    c.get(6).get(1).op(OP_F32_SUB).get(4).op(OP_F32_DIV).set(12)
    # If t <= 0 -> return -1
    c.get(12).f32(0.0).op(OP_F32_LE).if_()
    c.i32(-1).op(OP_RETURN)
    c.end()

    # hx = roX + rdX * t; hz = roZ + rdZ * t
    c.get(0).get(3).get(12).op(OP_F32_MUL).op(OP_F32_ADD).set(13)
    c.get(2).get(5).get(12).op(OP_F32_MUL).op(OP_F32_ADD).set(14)

    # bestDist2 = (hexRadius * 0.96)^2
    c.get(7).f32(0.96).op(OP_F32_MUL).tee(15)
    c.get(15).op(OP_F32_MUL).set(15)
    c.i32(-1).set(10)
    c.i32(0).set(9)

    c.block().loop()
    c.get(9).get(8).op(OP_I32_GE_S).br_if(1)

    c.i32(HEX_OFFSET).get(9).i32(8).op(OP_I32_MUL).op(OP_I32_ADD).set(11)
    c.get(13).get(11).f32_load(0).op(OP_F32_SUB).set(16)
    c.get(14).get(11).f32_load(4).op(OP_F32_SUB).set(17)
    c.get(16).get(16).op(OP_F32_MUL).get(17).get(17).op(OP_F32_MUL).op(OP_F32_ADD).set(18)

    c.get(18).get(15).op(OP_F32_LT).if_()
    c.get(18).set(15)
    c.get(9).set(10)
    c.end()

    c.get(9).i32(1).op(OP_I32_ADD).set(9)
    c.br(0)
    c.end().end()

    c.get(10)
    return encode_func_body([(3, I32), (7, F32)], c)


def build_wasm_module() -> bytes:
    # Section 1: Types
    def fn_type(params: list[int], results: list[int]) -> bytes:
        return bytes([0x60]) + uleb128(len(params)) + bytes(params) + uleb128(len(results)) + bytes(results)

    types = [
        fn_type([F32], [F32]),                                               # 0: fast_sin
        fn_type([I32, F32], []),                                             # 1: build_instance_matrices
        fn_type([I32, F32], [I32]),                                          # 2: step_particles
        fn_type([F32, F32, F32, F32, F32, F32, F32, F32, I32], [I32]),       # 3: pick_hex
    ]
    sec_type = section(1, vec(types))

    # Section 3: Functions (type index for each function)
    sec_func = section(3, vec([uleb128(0), uleb128(1), uleb128(2), uleb128(3)]))

    # Section 5: Memory (min=4 pages = 256 KiB, max=8 pages)
    sec_mem = section(5, vec([bytes([0x01]) + uleb128(4) + uleb128(8)]))

    # Section 7: Exports
    def export_item(name: str, kind: int, idx: int) -> bytes:
        raw = name.encode("utf-8")
        return uleb128(len(raw)) + raw + bytes([kind]) + uleb128(idx)

    exports = [
        export_item("memory", 0x02, 0),
        export_item("build_instance_matrices", 0x00, 1),
        export_item("step_particles", 0x00, 2),
        export_item("pick_hex", 0x00, 3),
    ]
    sec_export = section(7, vec(exports))

    # Section 10: Code
    bodies = [
        build_fast_sin_body(),
        build_instance_matrices_body(),
        build_step_particles_body(),
        build_pick_hex_body(),
    ]
    sec_code = section(10, vec(bodies))

    return b"\x00asm\x01\x00\x00\x00" + sec_type + sec_func + sec_mem + sec_export + sec_code


def main() -> None:
    root = Path(__file__).resolve().parent
    wasm_dir = root / "wasm"
    js_dir = root / "js"
    wasm_dir.mkdir(parents=True, exist_ok=True)
    js_dir.mkdir(parents=True, exist_ok=True)

    wasm_bytes = build_wasm_module()
    wasm_path = wasm_dir / "sim_kernel.wasm"
    wasm_path.write_bytes(wasm_bytes)

    b64 = base64.b64encode(wasm_bytes).decode("ascii")
    inline_js = (
        "// Auto-generated by viewer/build_wasm.py — do not edit manually.\n"
        f"export const WASM_BASE64 = \"{b64}\";\n"
        f"export const INST_IN_OFFSET = {INST_IN_OFFSET};\n"
        f"export const INST_OUT_OFFSET = {INST_OUT_OFFSET};\n"
        f"export const PARTICLE_OFFSET = {PARTICLE_OFFSET};\n"
        f"export const HEX_OFFSET = {HEX_OFFSET};\n"
    )
    (js_dir / "wasm_inline.js").write_text(inline_js, encoding="utf-8")
    print(f"Built {wasm_path} ({len(wasm_bytes)} bytes) + {js_dir / 'wasm_inline.js'}")


if __name__ == "__main__":
    main()
