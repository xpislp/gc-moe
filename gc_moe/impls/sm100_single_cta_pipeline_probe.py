"""Isolated CG1 pipeline and W1 epilogue validation, not a MoE API.

Warp 0 fills a bounded TMA ring; warp 1 issues MMA and releases consumed
stages. All four warps join for output. No cluster-wide synchronization.
"""
import cutlass
from cuda.bindings import driver as cuda
import cutlass.cute as cute
from cutlass import Uint8, Uint32, Uint64, Float32
from ..ptx.tcgen05_cg1 import (mma_mxf8f6f4_k128_1cta, utccp_sf_4x32_1cta,
                              commit_1cta, load_column_1cta, load_eight_columns_1cta, free_1cta)
from ..ptx.tcgen05 import tcgen05_after_thread_sync, tcgen05_before_thread_sync
from ..ptx.tma import tile_g2s_2d, tile_g2s_4d
from ..ptx.ld_st import EVICT_NORMAL
from ..mma.sm100 import kmajor_smem_desc
from ..common.math import (abs_f32, fmax_f32, ue8m0_fp8_scale_exp,
                           ue8m0_fp8_inv, f32x2_to_e4m3x2_bits)
from .sm100_fp8_fp4_gc_moe import _swiglu_pair
from ..common.ll_trace import globaltimer


@cute.jit
def _probe_stamp(trace, job, event: cutlass.Constexpr):
    ptr = cute.recast_ptr(trace.iterator, dtype=Uint64)
    ptr[job * 8 + event] = globaltimer()


class SingleCtaPipelineProbe:
    def __init__(self, tokens, k, fp4, stages=4, swiglu=False, experts=1, rows=256, debug_output=True, vector_epilogue=False, tracing=False, fast_math=True, relinquish=True, halves=2):
        if tokens not in (8, 16, 32) or k % 128 or stages not in (1, 2, 3, 4, 5, 6):
            raise ValueError('invalid probe geometry')
        if halves not in (1,2) or (swiglu and halves != 2):
            raise ValueError('this probe currently implements W1 with two output halves')
        self.halves, self.tile_rows = halves, halves * 128
        self.n, self.k, self.fp4 = tokens, k, fp4
        self.stages, self.swiglu = stages, swiglu
        if experts < 1 or rows % 256 or (not fp4 and experts != 1):
            raise ValueError('invalid grouped geometry')
        self.experts, self.rows = experts, rows
        self.tiles = rows // self.tile_rows
        self.debug_output = debug_output
        self.vector_epilogue = vector_epilogue
        self.tracing = tracing
        self.fast_math = fast_math
        self.relinquish = relinquish
        self.b = tokens * 128
        self.sfa = self.b + halves * 16384
        self.sfb = self.sfa + 512
        self.stride = (self.sfb + halves * 512 + 1023) // 1024 * 1024
        self.full = stages * self.stride
        self.empty = self.full + stages * 8
        self.tptr = self.empty + stages * 8
        self.amax = self.tptr + 4
        self.smem = self.amax + tokens * 32
        if self.smem > 232448:
            raise ValueError('probe exceeds SM100 per-block shared memory')
        self.cols = max(32, 1 << (halves * tokens + 8 - 1).bit_length())

    @cute.jit
    def load(self, maps, slab, full, kb, stage):
        base = slab + stage * self.stride
        job = cute.arch.block_idx()[0]
        expert, tile = job // self.tiles, job % self.tiles
        map_base = maps.iterator + expert * 512
        weight_bytes = self.halves * (8192 if self.fp4 else 16384)
        cute.arch.mbarrier_arrive_and_expect_tx(full, self.n * 128 + weight_bytes + (self.halves + 1) * 512)
        tile_g2s_2d(base, map_base, full, Uint32(kb * 128), Uint32(0), Uint64(EVICT_NORMAL))
        tile_g2s_2d(base + self.sfa, map_base + 256, full, Uint32(0), Uint32(kb), Uint64(EVICT_NORMAL))
        for half in cutlass.range_constexpr(self.halves):
            tile_g2s_4d(base + self.b + half * 16384, map_base + 128,
                        full, Uint32(0), Uint32(tile * self.tile_rows + half * 128), Uint32(kb), Uint32(expert), Uint64(EVICT_NORMAL))
            tile_g2s_2d(base + self.sfb + half * 512, map_base + 384,
                        full, Uint32(tile * self.tile_rows + half * 128), Uint32(kb), Uint64(EVICT_NORMAL))

    @cute.jit
    def issue(self, slab, tbase, kb, stage):
        base = slab + stage * self.stride
        utccp_sf_4x32_1cta(kmajor_smem_desc(base + self.sfa, Uint32(128), False, Uint32(0)),
                          tbase + Uint32(self.halves * self.n + 4))
        for half in cutlass.range_constexpr(self.halves):
            utccp_sf_4x32_1cta(kmajor_smem_desc(base + self.sfb + half * 512,
                              Uint32(128), False, Uint32(0)), tbase + Uint32(self.halves * self.n))
            desc = (Uint32(8) << 24) | (Uint32(1) << 23) | (Uint32(self.n // 8) << 17) | Uint32(5 << 7 if self.fp4 else 0)
            mma_mxf8f6f4_k128_1cta(
                kmajor_smem_desc(base + self.b + half * 16384, Uint32(1024), True, Uint32(0)),
                kmajor_smem_desc(base, Uint32(1024), True, Uint32(0)),
                tbase + Uint32(half * self.n), Uint32(kb > 0), desc,
                desc | Uint32(1 << 29) | Uint32(16),
                desc | Uint32(2 << 29) | Uint32(32),
                desc | Uint32(3 << 29) | Uint32(48),
                tbase + Uint32(self.halves * self.n), tbase + Uint32(self.halves * self.n + 4))

    @cute.kernel
    def kernel(self, maps: cute.Tensor, output: cute.Tensor, weights: cute.Tensor,
               activation: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor, trace: cute.Tensor):
        tid = cute.arch.thread_idx()[0]
        warp, lane = tid // 32, tid % 32
        job = cute.arch.block_idx()[0]
        expert, tile = job // self.tiles, job % self.tiles
        if cutlass.const_expr(self.tracing):
            if tid == 0:
                _probe_stamp(trace, job, 0)
        allocator = cutlass.utils.SmemAllocator()
        slab = cute.recast_ptr(allocator.allocate(self.smem, 1024), dtype=Uint8)
        full = cute.recast_ptr(slab + self.full, dtype=Uint64)
        empty = cute.recast_ptr(slab + self.empty, dtype=Uint64)
        tptr = cute.recast_ptr(slab + self.tptr, dtype=Uint32)
        amax = cute.recast_ptr(slab + self.amax, dtype=Float32)
        if tid == 0:
            for stage in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(full + stage, 1)
                cute.arch.mbarrier_init(empty + stage, 1)
            cute.arch.mbarrier_init_fence()
        if warp == 0:
            cute.arch.alloc_tmem(self.cols, tptr, is_two_cta=False)
            if cutlass.const_expr(self.relinquish):
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        cute.arch.barrier()
        tbase = tptr[0]
        if warp == 0:
            with cute.arch.elect_one():
                for kb in cutlass.range(self.k // 128):
                    stage = kb % self.stages
                    cute.arch.mbarrier_wait(empty + stage, Uint32((kb // self.stages + 1) % 2))
                    if cutlass.const_expr(self.tracing):
                        if kb == 0:
                            _probe_stamp(trace, job, 1)
                    self.load(maps, slab, full + stage, kb, stage)
        if warp == 1:
            with cute.arch.elect_one():
                for kb in cutlass.range(self.k // 128):
                    stage = kb % self.stages
                    cute.arch.mbarrier_wait(full + stage, Uint32((kb // self.stages) % 2))
                    if cutlass.const_expr(self.tracing):
                        if kb == 0:
                            _probe_stamp(trace, job, 2)
                    tcgen05_after_thread_sync()
                    self.issue(slab, tbase, kb, stage)
                    if cutlass.const_expr(self.tracing):
                        if kb == self.k // 128 - 1:
                            _probe_stamp(trace, job, 3)
                    commit_1cta(empty + stage)
                last = self.k // 128 - 1
                cute.arch.mbarrier_wait(empty + last % self.stages, Uint32((last // self.stages) % 2))
                if cutlass.const_expr(self.tracing):
                    _probe_stamp(trace, job, 4)
        cute.arch.barrier()
        tcgen05_after_thread_sync()
        if cutlass.const_expr(self.tracing):
            if tid == 0:
                _probe_stamp(trace, job, 5)
        if cutlass.const_expr(self.vector_epilogue):
            values = cute.make_rmem_tensor((self.n, 2), Float32)
            for chunk in cutlass.range_constexpr(self.n // 8):
                first = load_eight_columns_1cta(tbase + Uint32(chunk * 8) + Uint32(warp * 32 << 16))
                second = first
                if cutlass.const_expr(self.halves == 2):
                    second = load_eight_columns_1cta(tbase + Uint32(self.n + chunk * 8) + Uint32(warp * 32 << 16))
                for element in cutlass.range_constexpr(8):
                    values[chunk * 8 + element, 0] = first[element]
                    values[chunk * 8 + element, 1] = second[element]
            for col in cutlass.range_constexpr(self.n):
                raw0, raw1 = values[col, 0], values[col, 1]
                if cutlass.const_expr(self.debug_output or not self.swiglu):
                    output[(expert * self.n + col) * self.rows + tile * self.tile_rows + tid] = output.element_type(raw0)
                    if cutlass.const_expr(self.halves == 2):
                        output[(expert * self.n + col) * self.rows + tile * self.tile_rows + 128 + tid] = output.element_type(raw1)
                if cutlass.const_expr(self.swiglu):
                    gate0 = cute.arch.shuffle_sync(raw0, Uint32(lane & ~8))
                    up0 = cute.arch.shuffle_sync(raw0, Uint32(lane | 8))
                    gate1 = cute.arch.shuffle_sync(raw1, Uint32(lane & ~8))
                    up1 = cute.arch.shuffle_sync(raw1, Uint32(lane | 8))
                    route_weight = weights[expert * self.n + col]
                    act0, act1 = _swiglu_pair(gate0, gate1, up0, up1,
                        route_weight, route_weight, Float32(0), Float32(1), False, False, self.fast_math)
                    values[col, 0], values[col, 1] = act0, act1
                    peak0, peak1 = abs_f32(act0), abs_f32(act1)
                    for shift in cutlass.range_constexpr(5):
                        peak0 = fmax_f32(peak0, cute.arch.shuffle_sync_bfly(peak0, 1 << shift))
                        peak1 = fmax_f32(peak1, cute.arch.shuffle_sync_bfly(peak1, 1 << shift))
                    if lane == 0:
                        amax[col * 8 + warp * 2] = peak0
                        amax[col * 8 + warp * 2 + 1] = peak1
            if cutlass.const_expr(self.swiglu):
                cute.arch.barrier()
                for col in cutlass.range_constexpr(self.n):
                    peak0 = fmax_f32(amax[col * 8 + warp * 2], amax[col * 8 + (warp ^ 1) * 2])
                    peak1 = fmax_f32(amax[col * 8 + warp * 2 + 1], amax[col * 8 + (warp ^ 1) * 2 + 1])
                    exponent0, exponent1 = ue8m0_fp8_scale_exp(peak0), ue8m0_fp8_scale_exp(peak1)
                    inverse0, inverse1 = ue8m0_fp8_inv(exponent0), ue8m0_fp8_inv(exponent1)
                    act0, act1 = values[col, 0], values[col, 1]
                    q0, q1 = cute.arch.mul_packed_f32x2((act0, act1), (inverse0, inverse1), rnd='rn', ftz=False)
                    packed = f32x2_to_e4m3x2_bits(q0, q1)
                    if lane & 8 == 0:
                        channel = (tid // 16) * 8 + tid % 8
                        if cutlass.const_expr(self.debug_output):
                            activation[(expert * self.n + col) * (self.rows // 2) + tile * 128 + channel] = act0
                            activation[(expert * self.n + col) * (self.rows // 2) + tile * 128 + 64 + channel] = act1
                        payload[(expert * self.n + col) * (self.rows // 2) + tile * 128 + channel] = Uint8(packed & Uint32(255))
                        payload[(expert * self.n + col) * (self.rows // 2) + tile * 128 + 64 + channel] = Uint8((packed >> Uint32(8)) & Uint32(255))
                    if lane == 0 and warp % 2 == 0:
                        scales[(expert * self.n + col) * (self.rows // 64) + tile * 4 + warp // 2] = Uint8(exponent0)
                        scales[(expert * self.n + col) * (self.rows // 64) + tile * 4 + 2 + warp // 2] = Uint8(exponent1)
        else:
            for col in cutlass.range_constexpr(self.n):
                raw0 = load_column_1cta(tbase + Uint32(col) + Uint32(warp * 32 << 16))
                raw1 = Float32(0)
                if cutlass.const_expr(self.halves == 2):
                    raw1 = load_column_1cta(tbase + Uint32(self.n + col) + Uint32(warp * 32 << 16))
                if cutlass.const_expr(self.debug_output or not self.swiglu):
                    output[(expert * self.n + col) * self.rows + tile * self.tile_rows + tid] = output.element_type(raw0)
                    if cutlass.const_expr(self.halves == 2):
                        output[(expert * self.n + col) * self.rows + tile * self.tile_rows + 128 + tid] = output.element_type(raw1)
                if cutlass.const_expr(self.swiglu):
                    gate0 = cute.arch.shuffle_sync(raw0, Uint32(lane & ~8))
                    up0 = cute.arch.shuffle_sync(raw0, Uint32(lane | 8))
                    gate1 = cute.arch.shuffle_sync(raw1, Uint32(lane & ~8))
                    up1 = cute.arch.shuffle_sync(raw1, Uint32(lane | 8))
                    route_weight = weights[expert * self.n + col]
                    act0, act1 = _swiglu_pair(gate0, gate1, up0, up1,
                        route_weight, route_weight, Float32(0), Float32(1), False, False, self.fast_math)
                    peak0, peak1 = abs_f32(act0), abs_f32(act1)
                    for shift in cutlass.range_constexpr(5):
                        peak0 = fmax_f32(peak0, cute.arch.shuffle_sync_bfly(peak0, 1 << shift))
                        peak1 = fmax_f32(peak1, cute.arch.shuffle_sync_bfly(peak1, 1 << shift))
                    if lane == 0:
                        amax[warp * 2] = peak0
                        amax[warp * 2 + 1] = peak1
                    cute.arch.barrier()
                    peak0 = fmax_f32(amax[warp * 2], amax[(warp ^ 1) * 2])
                    peak1 = fmax_f32(amax[warp * 2 + 1], amax[(warp ^ 1) * 2 + 1])
                    exponent0, exponent1 = ue8m0_fp8_scale_exp(peak0), ue8m0_fp8_scale_exp(peak1)
                    inverse0, inverse1 = ue8m0_fp8_inv(exponent0), ue8m0_fp8_inv(exponent1)
                    q0, q1 = cute.arch.mul_packed_f32x2((act0, act1), (inverse0, inverse1), rnd='rn', ftz=False)
                    packed = f32x2_to_e4m3x2_bits(q0, q1)
                    if lane & 8 == 0:
                        channel = (tid // 16) * 8 + tid % 8
                        if cutlass.const_expr(self.debug_output):
                            activation[(expert * self.n + col) * (self.rows // 2) + tile * 128 + channel] = act0
                            activation[(expert * self.n + col) * (self.rows // 2) + tile * 128 + 64 + channel] = act1
                        payload[(expert * self.n + col) * (self.rows // 2) + tile * 128 + channel] = Uint8(packed & Uint32(255))
                        payload[(expert * self.n + col) * (self.rows // 2) + tile * 128 + 64 + channel] = Uint8((packed >> Uint32(8)) & Uint32(255))
                    if lane == 0 and warp % 2 == 0:
                        scales[(expert * self.n + col) * (self.rows // 64) + tile * 4 + warp // 2] = Uint8(exponent0)
                        scales[(expert * self.n + col) * (self.rows // 64) + tile * 4 + 2 + warp // 2] = Uint8(exponent1)
                    cute.arch.barrier()
        cute.arch.fence_view_async_tmem_load()
        tcgen05_before_thread_sync()
        cute.arch.barrier()
        if cutlass.const_expr(self.tracing):
            if tid == 0:
                _probe_stamp(trace, job, 6)
        if warp == 0:
            free_1cta(tbase, Uint32(self.cols))

    @cute.jit
    def __call__(self, maps: cute.Tensor, output: cute.Tensor, weights: cute.Tensor,
                 activation: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor, trace: cute.Tensor, stream: cuda.CUstream):
        self.kernel(maps, output, weights, activation, payload, scales, trace).launch(
            grid=(self.experts * self.tiles, 1, 1), block=(128, 1, 1), max_number_threads=(128, 1, 1), stream=stream)


class ReferenceSwiGLU:
    """Production arithmetic on global reference accumulators, no TMEM or reduction."""
    def __init__(self, fast_math=True):
        self.fast_math = fast_math

    @cute.kernel
    def kernel(self, raw: cute.Tensor, weights: cute.Tensor, activation: cute.Tensor):
        token = cute.arch.block_idx()[0]
        channel = cute.arch.thread_idx()[0]
        row = (channel // 8) * 16 + channel % 8
        gate = raw[token * 256 + row]
        up = raw[token * 256 + row + 8]
        value, unused = _swiglu_pair(gate, gate, up, up, weights[token], weights[token],
                                    Float32(0), Float32(1), False, False, self.fast_math)
        activation[token * 128 + channel] = value

    @cute.jit
    def __call__(self, raw: cute.Tensor, weights: cute.Tensor, activation: cute.Tensor):
        self.kernel(raw, weights, activation).launch(grid=(weights.shape[0], 1, 1), block=(128, 1, 1))
