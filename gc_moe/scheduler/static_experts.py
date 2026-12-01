"""Eight fixed clusters per expert; full-K W2 with the existing global pool.

This isolates static scheduling from split-I arithmetic and private caches.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Uint32,Uint64,Int32
from .gc_moe import GCBlockPhase,wait_task_slot,publish_iteration,claim_task,locate_routed_pool_block
from ..ptx.ld_st import ld_volatile_u64,ld_acquire_sys_u64

@cute.jit
def schedule_static_experts(task:cute.Pointer, full:cute.Pointer, empty:cute.Pointer,
                     recv:cute.Pointer, lane:Uint32, block:Uint32, tokens:Uint32,
                     bm:cutlass.Constexpr, hidden:cutlass.Constexpr,
                     intermediate:cutlass.Constexpr, part_i:cutlass.Constexpr,
                     local_experts:cutlass.Constexpr, ranks:cutlass.Constexpr,
                     route_publishers:cutlass.Constexpr, w2_counter:cute.Pointer, dynamic_w2:cutlass.Constexpr):
    parts = 8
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
        for tile in cutlass.range_constexpr(intermediate // 128 // 8):
            wait_task_slot(empty, iteration)
            publish_iteration(task,full,iteration,Int32(lane),phase1,expert,m,
                              partition + Uint32(tile * 8),
                              pool_base + m, valid, Uint32(2 * intermediate),Uint32(hidden))
            iteration += Uint32(1)
        if cutlass.const_expr(not dynamic_w2):
            for n in cutlass.range_constexpr(hidden // 256 // 8):
                wait_task_slot(empty, iteration)
                publish_iteration(task,full,iteration,Int32(lane),phase2,expert,m,
                                  partition+Uint32(n*8),pool_base+m,valid,Uint32(hidden),Uint32(intermediate))
                iteration += Uint32(1)
        m += Uint32(1)
    if cutlass.const_expr(dynamic_w2):
        counts=cute.make_rmem_tensor((1,),Uint32)
        received=Uint64(0)
        if lane<Uint32(local_experts):
            while Uint32(received>>Uint64(32)) != Uint32(ranks*route_publishers):
                received=ld_volatile_u64(recv+lane*Uint32(2))
            received=ld_acquire_sys_u64(recv+lane*Uint32(2))
        counts[0]=Uint32(received)
        routed_blocks=cute.arch.warp_redux_sync((Uint32(received)+Uint32(bm-1))//Uint32(bm),'add')
        shared_blocks=(tokens+Uint32(bm-1))//Uint32(bm)
        shared_tasks=shared_blocks*Uint32(hidden//256)
        total_tasks=(shared_blocks+routed_blocks)*Uint32(hidden//256)
        work=True
        while work:
            wait_task_slot(empty,iteration)
            index=claim_task(w2_counter,Int32(lane))
            if index>=total_tasks:
                work=False
            else:
                phase=Uint32(GCBlockPhase.SharedLinear2)
                expert=Uint32(0)
                task_m=index//Uint32(hidden//256)
                pool=task_m
                valid=min(Uint32(bm),tokens-task_m*Uint32(bm))
                n=index%Uint32(hidden//256)
                if index>=shared_tasks:
                    phase=Uint32(GCBlockPhase.Linear2)
                    pool=(index-shared_tasks)//Uint32(hidden//256)
                    expert,task_m,valid=locate_routed_pool_block(counts,pool,lane,local_experts,bm)
                publish_iteration(task,full,iteration,Int32(lane),phase,expert,task_m,n,pool,
                                  valid,Uint32(hidden),Uint32(intermediate))
                iteration+=Uint32(1)
    wait_task_slot(empty,iteration)
    publish_iteration(task,full,iteration,Int32(lane),Uint32(GCBlockPhase.None_),
                      Uint32(0),Uint32(0),Uint32(0),Uint32(0),Uint32(0),Uint32(0),Uint32(0))
