"""One persistent cluster per expert/I partition; no task-claim atomics.

W1 emits part_i/128 cluster tiles, followed by all H tiles of partial W2.
Only the prefix through the owned expert is needed to locate its pool range.
Shared-expert clusters can start immediately, without a routed count quorum.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Uint32,Uint64,Int32
from .gc_moe import GCBlockPhase,wait_task_slot,publish_iteration
from ..ptx.ld_st import ld_volatile_u64,ld_acquire_sys_u64

@cute.jit
def schedule_fused_i(task:cute.Pointer, full:cute.Pointer, empty:cute.Pointer,
                     recv:cute.Pointer, lane:Uint32, block:Uint32, tokens:Uint32,
                     bm:cutlass.Constexpr, hidden:cutlass.Constexpr,
                     intermediate:cutlass.Constexpr, part_i:cutlass.Constexpr,
                     local_experts:cutlass.Constexpr, ranks:cutlass.Constexpr,
                     route_publishers:cutlass.Constexpr):
    parts = intermediate // part_i
    owner = (block // Uint32(2)) // Uint32(parts)
    partition = (block // Uint32(2)) % Uint32(parts)
    shared = owner == Uint32(local_experts)
    count = tokens
    pool_base = Uint32(0)
    if not shared:
        packed = Uint64(0)
        if lane <= owner:
            while Uint32(packed >> Uint64(32)) != Uint32(ranks * route_publishers):
                packed = ld_volatile_u64(recv + lane * Uint32(2))
            packed = ld_acquire_sys_u64(recv + lane * Uint32(2))
        lane_count = Uint32(packed)
        count = cute.arch.shuffle_sync(lane_count, owner)
        before = Uint32(0)
        if lane < owner:
            before = (lane_count + Uint32(bm - 1)) // Uint32(bm)
        pool_base = cute.arch.warp_redux_sync(before, 'add')
    blocks = (count + Uint32(bm - 1)) // Uint32(bm)
    iteration = Uint32(0)
    m = Uint32(0)
    while m < blocks:
        valid = min(Uint32(bm), count - m * Uint32(bm))
        expert = Uint32(0) if shared else owner
        phase1 = Uint32(GCBlockPhase.SharedLinear1) if shared else Uint32(GCBlockPhase.Linear1)
        phase2 = Uint32(GCBlockPhase.SharedLinear2) if shared else Uint32(GCBlockPhase.Linear2)
        for tile in cutlass.range_constexpr(part_i // 128):
            wait_task_slot(empty, iteration)
            publish_iteration(task,full,iteration,Int32(lane),phase1,expert,m,
                              partition * Uint32(part_i // 128) + Uint32(tile),
                              pool_base + m, valid, Uint32(2 * intermediate),Uint32(hidden))
            iteration += Uint32(1)
        for n in cutlass.range(hidden // 256):
            wait_task_slot(empty, iteration)
            publish_iteration(task,full,iteration,Int32(lane),phase2,expert,m,
                              Uint32(n),pool_base+m,valid,Uint32(hidden),Uint32(part_i))
            iteration += Uint32(1)
        m += Uint32(1)
    wait_task_slot(empty,iteration)
    publish_iteration(task,full,iteration,Int32(lane),Uint32(GCBlockPhase.None_),
                      Uint32(0),Uint32(0),Uint32(0),Uint32(0),Uint32(0),Uint32(0),Uint32(0))
