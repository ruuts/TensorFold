//! Muse Glimmer 1.5's ModelOpt NVFP4 text checkpoint on one HIP device: projections as WMMA records, f32 norms.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const c = @import("muse_glimmer_config");
const ops = @import("ops.zig");

const Proj = ops.Proj;
const wmma = hip.nvfp4_wmma;
const bfr = core.bf16_round;
const stage_bytes: usize = 64 << 20;

pub const Layer = struct {
    sliding: bool,
    input_norm: u64, // f32 [hidden] = 1 + w
    post_attn_norm: u64,
    pre_ffn_norm: u64,
    post_ffn_norm: u64,
    q: Proj,
    k: Proj,
    v: Proj,
    gate: Proj,
    o: Proj,
    mlp_gate: Proj,
    mlp_up: Proj,
    mlp_down: Proj,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: c.Config,
    buffers: std.ArrayList(hip.DeviceBuffer) = .empty,
    bytes: usize = 0,
    /// The embedding stays as stored: the gather reads one row's codes and scales.
    embed: ops.Table = undefined,
    head: Proj = undefined,
    /// f32 [hidden] = norm.weight * output_multiplier: the final RMSNorm with the head's multiplier folded in.
    final_norm: u64 = 0,
    /// f32 [64]: RoPE inverse frequencies of the sliding layers, as transformers computes them.
    inv: u64 = 0,
    layers: []Layer = &.{},

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        if (w.layers.len > 0) w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn keep(w: *Weights, b: hip.DeviceBuffer) !u64 {
        try w.buffers.append(w.gpa, b);
        w.bytes += b.len;
        return b.base();
    }
};

fn scalar(ck: *core.checkpoint.Checkpoint, name: []const u8) !f32 {
    const t = try ck.get(name);
    if (t.dtype != .f32 or t.bytes.len != 4) return error.UnexpectedMuseGlimmerTensor;
    return @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
}

/// RoPE inverse frequencies 1 / theta^(2i / 128) in f32, as transformers' default rope computes them.
pub fn inverseFrequencies(theta: f64) [ops.head_dim / 2]f32 {
    var out: [ops.head_dim / 2]f32 = undefined;
    const base: f32 = @floatCast(theta);
    for (&out, 0..) |*v, i| {
        const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(ops.head_dim));
        v.* = 1.0 / std.math.pow(f32, base, e);
    }
    return out;
}

const Loader = struct {
    w: *Weights,
    r: *const hip.Runtime,
    ck: *core.checkpoint.Checkpoint,
    kernels: *const wmma.Kernels,
    fp8: *const hip.nvfp4_fp8.Kernels,
    stream: hip.Stream,
    slab: hip.DeviceBuffer,
    cursor: *usize,
    tmp_codes: hip.DeviceBuffer,
    tmp_scales: hip.DeviceBuffer,
    stage: ?hip.HostBuffer,

    const Stored = struct { codes: []const u8, scales: []const u8, global: f32 };
    const ScaleKind = enum { none, col, g128, fp8_col };

    fn mlpGateUpScale(i: usize) ScaleKind {
        return if (i >= 4 and i + 1 < c.layers) .fp8_col else .col;
    }

    fn mlpDownScale(i: usize) ScaleKind {
        if (i >= 4 and i + 1 < c.layers) return .col;
        if (i >= 2 and i < 4) return .g128;
        return .none;
    }

    fn scaleBytes(kind: ScaleKind, n: usize, k: usize) usize {
        return switch (kind) {
            .none => 0,
            .col, .fp8_col => n * @sizeOf(f32),
            .g128 => (k / 128) * n * @sizeOf(f32),
        };
    }

    fn alignUp(n: usize) usize {
        return std.mem.alignForward(usize, n, 256);
    }

    fn take(x: Loader, len: usize) !usize {
        const off = alignUp(x.cursor.*);
        if (off > x.slab.len or len > x.slab.len - off) return error.OutOfDeviceMemory;
        x.cursor.* = off + len;
        return off;
    }

    fn uploadStaged(x: Loader, dst: hip.DeviceBuffer, offset: usize, bytes: []const u8) !void {
        const stage = x.stage orelse return dst.upload(offset, bytes);
        if (offset > dst.len or bytes.len > dst.len - offset) return error.Invalid;
        var at: usize = 0;
        while (at < bytes.len) {
            const n = @min(stage.bytes.len, bytes.len - at);
            @memcpy(stage.bytes[0..n], bytes[at..][0..n]);
            try hip.runtime.check(x.r.api.hipMemcpyHtoD(@ptrFromInt(dst.base() + offset + at), stage.bytes.ptr, n));
            at += n;
        }
    }

    fn uploadSlab(x: Loader, bytes: []const u8) !u64 {
        const off = try x.take(bytes.len);
        try x.uploadStaged(x.slab, off, bytes);
        return x.slab.base() + off;
    }

    /// Places packing scratch in the reusable layer buffers, or in the unused slab tail for oversized lm_head.
    fn scratchOffsets(slab_len: usize, cursor: usize, codes_len: usize, scales_len: usize) !struct { codes: usize, scales: usize } {
        if (scales_len > slab_len) return error.OutOfDeviceMemory;
        const scales_off = std.mem.alignBackward(usize, slab_len - scales_len, 256);
        if (codes_len > scales_off) return error.OutOfDeviceMemory;
        const codes_off = std.mem.alignBackward(usize, scales_off - codes_len, 256);
        if (codes_off < cursor) return error.OutOfDeviceMemory;
        return .{ .codes = codes_off, .scales = scales_off };
    }

    fn stageScratch(x: Loader, codes: []const u8, scales: []const u8) !struct { codes: u64, scales: u64 } {
        if (codes.len <= x.tmp_codes.len and scales.len <= x.tmp_scales.len) {
            try x.uploadStaged(x.tmp_codes, 0, codes);
            try x.uploadStaged(x.tmp_scales, 0, scales);
            return .{ .codes = x.tmp_codes.base(), .scales = x.tmp_scales.base() };
        }
        const off = try scratchOffsets(x.slab.len, x.cursor.*, codes.len, scales.len);
        try x.uploadStaged(x.slab, off.codes, codes);
        try x.uploadStaged(x.slab, off.scales, scales);
        return .{ .codes = x.slab.base() + off.codes, .scales = x.slab.base() + off.scales };
    }

    fn stored(x: Loader, name: []const u8, n: usize, k: usize) !Stored {
        var buf: [192]u8 = undefined;
        const codes = try x.ck.expect(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}), .u8, &.{ n, k / 2 });
        const scales = try x.ck.expect(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{name}), .f8_e4m3, &.{ n, k / 16 });
        const global = try scalar(x.ck, try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{name}));
        if (!std.math.isFinite(global) or global <= 0) return error.UnexpectedMuseGlimmerTensor;
        return .{ .codes = codes.bytes, .scales = scales.bytes, .global = global };
    }

    /// Repacks one projection into the shared weight slab using reusable scratch and pinned staging buffers.
    fn proj(x: Loader, name: []const u8, n: usize, k: usize, scale_kind: ScaleKind) !Proj {
        if (!wmma.fits(n, k)) return error.UnexpectedMuseGlimmerShape;
        const t = try x.stored(name, n, k);
        const col_scale: u64 = switch (scale_kind) {
            .none => 0,
            .col, .fp8_col => blk: {
                var e4_lut: [256]f32 = undefined;
                for (&e4_lut, 0..) |*v, b| v.* = @abs(@as(f32, @floatCast(core.quant.fp8.e4m3(@intCast(b)))));
                var e2_lut: [8]f32 = undefined;
                for (&e2_lut, 0..) |*v, m| v.* = @floatCast(core.quant.nvfp4.e2m1(@intCast(m)));
                const cs = try x.w.gpa.alloc(f32, n);
                defer x.w.gpa.free(cs);
                const k_half = k / 2;
                const k_g = k / 16;
                for (0..n) |col| {
                    const cw = t.codes[col * k_half ..][0..k_half];
                    const sw = t.scales[col * k_g ..][0..k_g];
                    var amax: f32 = 0;
                    for (0..k_g) |g| {
                        const s = e4_lut[sw[g]];
                        if (s * 6.0 <= amax) continue;
                        var m4: u8 = 0;
                        for (cw[g * 8 ..][0..8]) |b| m4 = @max(m4, @max(b & 7, (b >> 4) & 7));
                        if (m4 != 0) amax = @max(amax, e2_lut[m4] * s);
                    }
                    cs[col] = if (amax > 0)
                        (if (scale_kind == .fp8_col)
                            @as(f32, @floatCast(std.math.pow(f64, 2.0, @ceil(std.math.log2(@as(f64, amax) / 448.0)))))
                        else
                            amax / 127.0)
                    else
                        1.0;
                }
                break :blk try x.uploadSlab(std.mem.sliceAsBytes(cs));
            },
            .g128 => blk: {
                var e4_lut: [256]f32 = undefined;
                for (&e4_lut, 0..) |*v, b| v.* = @abs(@as(f32, @floatCast(core.quant.fp8.e4m3(@intCast(b)))));
                var e2_lut: [8]f32 = undefined;
                for (&e2_lut, 0..) |*v, m| v.* = @floatCast(core.quant.nvfp4.e2m1(@intCast(m)));
                const ng = k / 128;
                const cs = try x.w.gpa.alloc(f32, ng * n);
                defer x.w.gpa.free(cs);
                const k_half = k / 2;
                const k_g = k / 16;
                for (0..n) |col| {
                    const cw = t.codes[col * k_half ..][0..k_half];
                    const sw = t.scales[col * k_g ..][0..k_g];
                    for (0..ng) |gi| {
                        var amax: f32 = 0;
                        for (0..8) |gg| {
                            const g = gi * 8 + gg;
                            const s = e4_lut[sw[g]];
                            if (s * 6.0 <= amax) continue;
                            var m4: u8 = 0;
                            for (cw[g * 8 ..][0..8]) |b| m4 = @max(m4, @max(b & 7, (b >> 4) & 7));
                            if (m4 != 0) amax = @max(amax, e2_lut[m4] * s);
                        }
                        cs[gi * n + col] = if (amax > 0) amax / 127.0 else 1.0;
                    }
                }
                break :blk try x.uploadSlab(std.mem.sliceAsBytes(cs));
            },
        };
        const pack_off = try x.take(wmma.packBytes(n, k));
        const cf_off = try x.take(n * @sizeOf(f32));
        const pack_ptr = x.slab.base() + pack_off;
        const cf_ptr = x.slab.base() + cf_off;
        const scratch = try x.stageScratch(t.codes, t.scales);
        try x.kernels.pack(x.r, scratch.codes, scratch.scales, pack_ptr, n, k, x.stream.handle);
        try x.fp8.colFold(x.r, pack_ptr, n, k, cf_ptr, x.stream.handle);
        try x.stream.synchronize();
        return .{ .pack = pack_ptr, .cfold = cf_ptr, .col_scale = col_scale, .global = t.global, .n = n, .k = k };
    }

    fn table(x: Loader, name: []const u8, n: usize, k: usize) !ops.Table {
        const t = try x.stored(name, n, k);
        return .{
            .codes = try x.uploadSlab(t.codes),
            .scales = try x.uploadSlab(t.scales),
            .global = t.global,
            .k = k,
        };
    }

    fn norm(x: Loader, name: []const u8, add_one: bool, mult: f32) !u64 {
        const t = try x.ck.expect(name, .bf16, &.{c.hidden});
        var out: [c.hidden]f32 = undefined;
        for (&out, 0..) |*o, i| {
            const v = bfr.value(std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little));
            o.* = (if (add_one) 1.0 + v else v) * mult;
        }
        return x.uploadSlab(std.mem.sliceAsBytes(&out));
    }

    fn addProjBytes(cur: *usize, n: usize, k: usize, kind: ScaleKind) void {
        const sc = scaleBytes(kind, n, k);
        if (sc != 0) cur.* = alignUp(cur.*) + sc;
        cur.* = alignUp(cur.*) + wmma.packBytes(n, k);
        cur.* = alignUp(cur.*) + n * @sizeOf(f32);
    }

    fn totalSlabBytes() usize {
        var at: usize = 0;
        at = alignUp(at) + c.vocab * (c.hidden / 2);
        at = alignUp(at) + c.vocab * (c.hidden / 16);
        addProjBytes(&at, c.vocab, c.hidden, .none);
        at = alignUp(at) + c.hidden * @sizeOf(f32);
        at = alignUp(at) + (ops.head_dim / 2) * @sizeOf(f32);
        for (0..c.layers) |i| {
            for (0..4) |_| at = alignUp(at) + c.hidden * @sizeOf(f32);
            addProjBytes(&at, c.q_width, c.hidden, .none);
            addProjBytes(&at, c.kv_width, c.hidden, .none);
            addProjBytes(&at, c.kv_width, c.hidden, .none);
            addProjBytes(&at, c.q_width, c.hidden, .col);
            addProjBytes(&at, c.hidden, c.q_width, .none);
            addProjBytes(&at, c.intermediate, c.hidden, mlpGateUpScale(i));
            addProjBytes(&at, c.intermediate, c.hidden, mlpGateUpScale(i));
            addProjBytes(&at, c.hidden, c.intermediate, mlpDownScale(i));
        }
        return alignUp(at);
    }
};

/// The NVFP4 text decoder and head; a BF16 checkpoint is refused (this family serves the ModelOpt one on HIP).
pub fn load(gpa: std.mem.Allocator, io: std.Io, r: *const hip.Runtime, dir: []const u8, kernels: *const wmma.Kernels, fp8: *const hip.nvfp4_fp8.Kernels, stream: hip.Stream) !Weights {
    const cfg = try c.Config.read(gpa, io, dir);
    if (cfg.scheme != .nvfp4) return error.MuseGlimmerHipNeedsNvfp4;
    var w: Weights = .{ .gpa = gpa, .config = cfg };
    errdefer w.deinit();
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    var slab = try hip.DeviceBuffer.alloc(r, Loader.totalSlabBytes());
    errdefer slab.free();
    const max_codes = c.intermediate * (c.hidden / 2);
    const max_scales = c.intermediate * (c.hidden / 16);
    var tmp_codes = try hip.DeviceBuffer.alloc(r, max_codes);
    defer tmp_codes.free();
    var tmp_scales = try hip.DeviceBuffer.alloc(r, max_scales);
    defer tmp_scales.free();
    var stage = hip.HostBuffer.alloc(r, stage_bytes) catch null;
    defer if (stage) |*s| s.free();
    var cursor: usize = 0;
    const x: Loader = .{ .w = &w, .r = r, .ck = &ck, .kernels = kernels, .fp8 = fp8, .stream = stream, .slab = slab, .cursor = &cursor, .tmp_codes = tmp_codes, .tmp_scales = tmp_scales, .stage = stage };
    const pre = if (cfg.text_prefix) "model.language_model." else "model.";
    var b1: [192]u8 = undefined;
    var b2: [192]u8 = undefined;
    w.embed = try x.table(try std.fmt.bufPrint(&b1, "{s}embed_tokens", .{pre}), c.vocab, c.hidden);
    w.head = try x.proj("lm_head", c.vocab, c.hidden, .none);
    w.final_norm = try x.norm(try std.fmt.bufPrint(&b1, "{s}norm.weight", .{pre}), false, cfg.output_multiplier);
    const inv = inverseFrequencies(cfg.rope_theta);
    w.inv = try x.uploadSlab(std.mem.sliceAsBytes(&inv));
    w.layers = try gpa.alloc(Layer, c.layers);
    for (w.layers, 0..) |*l, i| {
        const lp = try std.fmt.bufPrint(&b1, "{s}layers.{d}.", .{ pre, i });
        const n = struct {
            fn at(buf: []u8, p: []const u8, s: []const u8) ![]const u8 {
                return std.fmt.bufPrint(buf, "{s}{s}", .{ p, s });
            }
        }.at;
        l.* = .{
            .sliding = !c.isFull(i),
            .input_norm = try x.norm(try n(&b2, lp, "input_layernorm.weight"), true, 1),
            .post_attn_norm = try x.norm(try n(&b2, lp, "post_attention_layernorm.weight"), true, 1),
            .pre_ffn_norm = try x.norm(try n(&b2, lp, "pre_feedforward_layernorm.weight"), true, 1),
            .post_ffn_norm = try x.norm(try n(&b2, lp, "post_feedforward_layernorm.weight"), true, 1),
            .q = try x.proj(try n(&b2, lp, "self_attn.q_proj"), c.q_width, c.hidden, .none),
            .k = try x.proj(try n(&b2, lp, "self_attn.k_proj"), c.kv_width, c.hidden, .none),
            .v = try x.proj(try n(&b2, lp, "self_attn.v_proj"), c.kv_width, c.hidden, .none),
            .gate = try x.proj(try n(&b2, lp, "self_attn.gate_proj"), c.q_width, c.hidden, .col),
            .o = try x.proj(try n(&b2, lp, "self_attn.o_proj"), c.hidden, c.q_width, .none),
            .mlp_gate = try x.proj(try n(&b2, lp, "mlp.gate_proj"), c.intermediate, c.hidden, Loader.mlpGateUpScale(i)),
            .mlp_up = try x.proj(try n(&b2, lp, "mlp.up_proj"), c.intermediate, c.hidden, Loader.mlpGateUpScale(i)),
            .mlp_down = try x.proj(try n(&b2, lp, "mlp.down_proj"), c.hidden, c.intermediate, Loader.mlpDownScale(i)),
        };
        if ((i + 1) % 10 == 0) ck.release();
    }
    ck.release();
    _ = try w.keep(slab);
    return w;
}

test "muse_glimmer hip: rope inverse frequencies start at one and fall to theta^(-126/128)" {
    const inv = inverseFrequencies(500000.0);
    try std.testing.expectEqual(@as(f32, 1), inv[0]);
    try std.testing.expectApproxEqRel(@as(f32, @floatCast(std.math.pow(f64, 500000.0, -126.0 / 128.0))), inv[63], 1e-5);
}

test "muse_glimmer hip: totalSlabBytes fits every weight, fold, and col_scale with 256-byte alignment" {
    const total = Loader.totalSlabBytes();
    try std.testing.expectEqual(@as(usize, 0), total % 256);
    // Re-check every allocation in load() order against the computed slab bound.
    var cursor: usize = 0;
    const fake_slab: hip.DeviceBuffer = .{ .r = undefined, .ptr = @ptrFromInt(4096), .len = total };
    const x: Loader = .{ .w = undefined, .r = undefined, .ck = undefined, .kernels = undefined, .fp8 = undefined, .stream = undefined, .slab = fake_slab, .cursor = &cursor, .tmp_codes = undefined, .tmp_scales = undefined, .stage = null };
    _ = try x.take(c.vocab * (c.hidden / 2));
    _ = try x.take(c.vocab * (c.hidden / 16));
    _ = try x.take(wmma.packBytes(c.vocab, c.hidden));
    _ = try x.take(c.vocab * @sizeOf(f32));
    _ = try x.take(c.hidden * @sizeOf(f32));
    _ = try x.take((ops.head_dim / 2) * @sizeOf(f32));
    for (0..c.layers) |i| {
        for (0..4) |_| _ = try x.take(c.hidden * @sizeOf(f32));
        inline for (.{
            .{ c.q_width, c.hidden, Loader.ScaleKind.none },
            .{ c.kv_width, c.hidden, Loader.ScaleKind.none },
            .{ c.kv_width, c.hidden, Loader.ScaleKind.none },
            .{ c.q_width, c.hidden, Loader.ScaleKind.col },
            .{ c.hidden, c.q_width, Loader.ScaleKind.none },
        }) |p| {
            const sc = Loader.scaleBytes(p[2], p[0], p[1]);
            if (sc != 0) _ = try x.take(sc);
            _ = try x.take(wmma.packBytes(p[0], p[1]));
            _ = try x.take(p[0] * @sizeOf(f32));
        }
        for ([_]struct { usize, usize, Loader.ScaleKind }{
            .{ c.intermediate, c.hidden, Loader.mlpGateUpScale(i) },
            .{ c.intermediate, c.hidden, Loader.mlpGateUpScale(i) },
            .{ c.hidden, c.intermediate, Loader.mlpDownScale(i) },
        }) |p| {
            const sc = Loader.scaleBytes(p[2], p[0], p[1]);
            if (sc != 0) _ = try x.take(sc);
            _ = try x.take(wmma.packBytes(p[0], p[1]));
            _ = try x.take(p[0] * @sizeOf(f32));
        }
    }
    try std.testing.expectEqual(total, Loader.alignUp(cursor));
    try std.testing.expectError(error.OutOfDeviceMemory, x.take(1));
}

test "muse_glimmer hip: uploadStaged copies through the pinned stage in chunks and falls back when unallocated" {
    const Mock = struct {
        var calls: usize = 0;
        var last_dst: usize = 0;
        var last_src: usize = 0;
        var copied: [16]u8 = @splat(0);
        var copied_len: usize = 0;
        fn htod(dst: hip.abi.DevicePtr, src: [*]const u8, n: usize) callconv(.c) hip.abi.Result {
            calls += 1;
            last_dst = @intFromPtr(dst);
            last_src = @intFromPtr(src);
            @memcpy(copied[copied_len..][0..n], src[0..n]);
            copied_len += n;
            return 0;
        }
    };
    var r: hip.Runtime = undefined;
    r.api.hipMemcpyHtoD = Mock.htod;
    var stage_mem: [4]u8 = @splat(0);
    const dst: hip.DeviceBuffer = .{ .r = &r, .ptr = @ptrFromInt(4096), .len = 16 };
    const payload = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    var cursor: usize = 0;
    const staged: Loader = .{ .w = undefined, .r = &r, .ck = undefined, .kernels = undefined, .fp8 = undefined, .stream = undefined, .slab = dst, .cursor = &cursor, .tmp_codes = undefined, .tmp_scales = undefined, .stage = .{ .r = &r, .bytes = &stage_mem } };
    Mock.calls = 0;
    Mock.copied_len = 0;
    try staged.uploadStaged(dst, 2, &payload);
    try std.testing.expectEqual(@as(usize, 3), Mock.calls);
    try std.testing.expectEqual(@intFromPtr(stage_mem[0..].ptr), Mock.last_src);
    try std.testing.expectEqual(@as(usize, 4096 + 2 + 8), Mock.last_dst);
    try std.testing.expectEqualSlices(u8, &payload, Mock.copied[0..payload.len]);
    try std.testing.expectError(error.Invalid, staged.uploadStaged(dst, 8, &payload));
    const direct: Loader = .{ .w = undefined, .r = &r, .ck = undefined, .kernels = undefined, .fp8 = undefined, .stream = undefined, .slab = dst, .cursor = &cursor, .tmp_codes = undefined, .tmp_scales = undefined, .stage = null };
    Mock.calls = 0;
    Mock.copied_len = 0;
    try direct.uploadStaged(dst, 0, &payload);
    try std.testing.expectEqual(@as(usize, 1), Mock.calls);
    try std.testing.expectEqual(@intFromPtr(payload[0..].ptr), Mock.last_src);
    try std.testing.expectEqualSlices(u8, &payload, Mock.copied[0..payload.len]);
}

test "muse_glimmer hip: lm_head tail scratch stays aligned and disjoint from embed and packed head" {
    const total = Loader.totalSlabBytes();
    var after_head: usize = 0;
    after_head = Loader.alignUp(after_head) + c.vocab * (c.hidden / 2);
    after_head = Loader.alignUp(after_head) + c.vocab * (c.hidden / 16);
    Loader.addProjBytes(&after_head, c.vocab, c.hidden, .none);
    const lm_codes = c.vocab * (c.hidden / 2);
    const lm_scales = c.vocab * (c.hidden / 16);
    const off = try Loader.scratchOffsets(total, after_head, lm_codes, lm_scales);
    try std.testing.expectEqual(@as(usize, 0), off.codes % 256);
    try std.testing.expectEqual(@as(usize, 0), off.scales % 256);
    try std.testing.expect(off.codes >= after_head);
    try std.testing.expect(off.codes + lm_codes <= off.scales);
    try std.testing.expect(off.scales + lm_scales <= total);
    try std.testing.expectError(error.OutOfDeviceMemory, Loader.scratchOffsets(total, off.codes + 1, lm_codes, lm_scales));
}
