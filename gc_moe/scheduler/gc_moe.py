"""Two-CTA GC task handoff and the four task phase identifiers.

The 32-byte task lives in each CTA's SMEM. The scheduler warp in the leader
CTA publishes both copies with transaction-counted DSM stores; the two
epilogue warpgroups per CTA retire a slot through the leader empty barrier.
"""

from __future__ import annotations

from enum import IntEnum

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32, Uint64

from ..common.math import warp_inclusive_sum
from ..ptx.ld_st import (
    ld_volatile_u32,
    ld_volatile_u64,
    ld_acquire_sys_u64,
    atom_add_u32,
    st_async_cluster_u32x4,
)
from ..ptx.tma import prefetch_g2s_4d
from ..ptx.utils import (
    elect_one_sync,
    read_clock64,
    warp_first_set_bit,
)


class GCBlockPhase(IntEnum):
    None_ = 0
    Linear1 = 1
    Linear2 = 2
    SharedLinear1 = 3
    SharedLinear2 = 4


TASK_WORDS = 8
TASK_BYTES = 32
SCHEDULE_STAGES = 2
TASK_EMPTY_CONSUMERS = 512


@cute.jit
def prefetch_w2_tiles(w2_map: cute.Pointer, n_cluster: Uint32, expert: Uint32,
                      lane: Uint32,
                      k_blocks: cutlass.Constexpr) -> None:
    """L2-prefetch the W2 tiles a cluster pair will TMA for one task.

    Lanes cover the task's two N tiles (leader and peer CTA) times its
    k_blocks K tiles, so a typical shape issues one fire-and-forget
    instruction per lane. The producer warp would otherwise first touch
    gmem only after the task's Linear1 output lands.
    """
    lane_tile = lane
    while lane_tile < Uint32(2 * k_blocks):
        n_block = n_cluster * Uint32(2) + (lane_tile % Uint32(2))
        k_block = lane_tile // Uint32(2)
        prefetch_g2s_4d(w2_map, Uint32(0), n_block * Uint32(128),
                        k_block, expert)
        lane_tile += Uint32(32)


@cute.jit
def prefetch_w1_prefix(w1_map: cute.Pointer, cluster: Uint32, lane: Uint32,
                       kb_blocks: cutlass.Constexpr,
                       n_blocks: cutlass.Constexpr,
                       experts: cutlass.Constexpr,
                       sched_threads: cutlass.Constexpr) -> None:
    """Prefetch the first experts' routed W1 tiles while dispatch runs.

    The scheduler issues these fire-and-forget before waiting on receive
    counts, harvesting otherwise-idle DRAM during the role1 window. Every
    tile is one the loader warps fetch anyway, so total traffic is
    unchanged and the later TMA loads hit L2 instead of gmem.
    """
    tile = cluster * Uint32(32) + lane
    while tile < Uint32(kb_blocks * n_blocks * experts):
        expert = tile // Uint32(kb_blocks * n_blocks)
        rem = tile % Uint32(kb_blocks * n_blocks)
        n_block = rem // Uint32(kb_blocks)
        k_block = rem % Uint32(kb_blocks)
        prefetch_g2s_4d(w1_map, Uint32(0), n_block * Uint32(128),
                        k_block, expert)
        tile += Uint32(sched_threads)


@cute.jit
def publish_task32(task_ptr: cute.Pointer, full_ptr: cute.Pointer,
                   stage: Int32, peer_cta: Int32,
                   block_phase: Uint32, local_expert: Uint32,
                   m_block: Uint32, n_cluster: Uint32,
                   pool_block: Uint32, valid_m: Uint32,
                   shape_n: Uint32, shape_k: Uint32) -> None:
    cute.arch.mbarrier_arrive_and_expect_tx(full_ptr + stage, TASK_BYTES, peer_cta)
    base = stage * TASK_WORDS
    st_async_cluster_u32x4(task_ptr, full_ptr + stage, peer_cta, base,
                  block_phase, local_expert, m_block, n_cluster)
    st_async_cluster_u32x4(task_ptr, full_ptr + stage, peer_cta, base + 4,
                  pool_block, valid_m, shape_n, shape_k)


@cute.jit
def release_task_info(empty_ptr: cute.Pointer, stage: Int32) -> None:
    cute.arch.fence_acq_rel_cta()
    cute.arch.mbarrier_arrive(empty_ptr + stage, peer_cta_rank_in_cluster=0)


@cute.jit
def claim_task(task_count_ptr: cute.Pointer, lane: Int32) -> Uint32:
    task_idx = Uint32(0)
    if elect_one_sync():
        task_idx = atom_add_u32(task_count_ptr, Uint32(1))
    return cute.arch.shuffle_sync(task_idx, 0)


@cute.jit
def wait_task_slot(empty_ptr: cute.Pointer, iteration: Uint32) -> None:
    """Wait for the next task slot before entering its claim loop."""
    stage = Int32(iteration % 2)
    parity = Int32((iteration // 2) % 2)
    cute.arch.mbarrier_wait(empty_ptr + stage, parity ^ 1)


@cute.jit
def publish_iteration(task_ptr: cute.Pointer, full_ptr: cute.Pointer,
                      iteration: Uint32,
                      lane: Int32, block_phase: Uint32,
                      local_expert: Uint32,
                      m_block: Uint32, n_cluster: Uint32,
                      pool_block: Uint32, valid_m: Uint32,
                      shape_n: Uint32, shape_k: Uint32) -> None:
    stage = Int32(iteration % 2)
    if lane < 2:
        publish_task32(task_ptr, full_ptr, stage, lane,
                       block_phase, local_expert, m_block, n_cluster,
                       pool_block, valid_m, shape_n, shape_k)
    cute.arch.sync_warp()


@cute.jit
def publish_shared_phase(task_ptr: cute.Pointer, full_ptr: cute.Pointer,
                         empty_ptr: cute.Pointer, counter_ptr: cute.Pointer,
                         iteration: Uint32, lane: Int32,
                         cluster_idx: Uint32,
                         phase: Uint32, num_tokens: Uint32,
                         block_m: cutlass.Constexpr,
                         n_clusters: cutlass.Constexpr,
                         num_compute_sms: cutlass.Constexpr,
                         shape_n: cutlass.Constexpr,
                         shape_k: cutlass.Constexpr,
                         w2_map: cute.Pointer = None,
                         w2_prefetch: cutlass.Constexpr = 0) -> Uint32:
    """Reference shared_mainloop: static one task/cluster, else global claims."""
    m_blocks = (num_tokens + Uint32(block_m - 1)) // Uint32(block_m)
    total = m_blocks * Uint32(n_clusters)
    if total <= Uint32(num_compute_sms // 2):
        wait_task_slot(empty_ptr, iteration)
        if cluster_idx < Uint32(total):
            m_block = cluster_idx // Uint32(n_clusters)
            n_cluster = cluster_idx % Uint32(n_clusters)
            valid_m = min(Uint32(block_m), Uint32(num_tokens) - m_block * Uint32(block_m))
            if cutlass.const_expr(w2_prefetch):
                prefetch_w2_tiles(w2_map, n_cluster, Uint32(0),
                                  Uint32(lane), shape_k // 128)
            publish_iteration(task_ptr, full_ptr, iteration,
                              lane, phase, Uint32(0), m_block, n_cluster, m_block,
                              valid_m, Uint32(shape_n), Uint32(shape_k))
            iteration += Uint32(1)
            # Match the reference's wait before the static path's failed claim.
            wait_task_slot(empty_ptr, iteration)
    else:
        scheduling = True
        while scheduling:
            wait_task_slot(empty_ptr, iteration)
            task_idx = claim_task(counter_ptr, lane)
            if task_idx >= Uint32(total):
                scheduling = False
            else:
                m_block = task_idx // Uint32(n_clusters)
                n_cluster = task_idx % Uint32(n_clusters)
                valid_m = min(Uint32(block_m), Uint32(num_tokens) - m_block * Uint32(block_m))
                if cutlass.const_expr(w2_prefetch):
                    prefetch_w2_tiles(w2_map, n_cluster, Uint32(0),
                                      Uint32(lane), shape_k // 128)
                publish_iteration(task_ptr, full_ptr, iteration,
                                  lane, phase, Uint32(0), m_block, n_cluster, m_block,
                                  valid_m, Uint32(shape_n), Uint32(shape_k))
                iteration += Uint32(1)
    return iteration


@cute.jit
def locate_routed_pool_block(counts: cute.Tensor,
                             pool_block: Uint32, lane: Uint32,
                             local_experts: cutlass.Constexpr,
                             block_m: cutlass.Constexpr):
    """Reference GCMoEScheduler::create_task from per-lane count registers."""
    expert = Uint32(0)
    m_block = Uint32(0)
    valid_m = Uint32(0)
    block_offset = Uint32(0)
    for wave in cutlass.range_constexpr((local_experts + 31) // 32):
        expert_idx = Uint32(wave * 32) + lane
        received = counts[wave]
        blocks = (received + Uint32(block_m - 1)) // Uint32(block_m)
        inclusive = warp_inclusive_sum(blocks, lane)
        lane_offset = block_offset + inclusive - blocks
        is_owner = expert_idx < Uint32(local_experts) and \
            pool_block >= lane_offset and pool_block < lane_offset + blocks
        owner_mask = Uint32(cute.arch.vote_ballot_sync(is_owner))
        if owner_mask != Uint32(0):
            owner_lane = warp_first_set_bit(owner_mask)
            local_m = pool_block - lane_offset
            local_valid = min(Uint32(block_m),
                              received - local_m * Uint32(block_m))
            expert = cute.arch.shuffle_sync(expert_idx, owner_lane)
            m_block = cute.arch.shuffle_sync(local_m, owner_lane)
            valid_m = cute.arch.shuffle_sync(local_valid, owner_lane)
        block_offset += cute.arch.shuffle_sync(inclusive, 31)
    return expert, m_block, valid_m


@cute.jit
def cached_num_tokens(counts: cute.Tensor, expert: Int32,
                      lane: Uint32,
                      local_experts: cutlass.Constexpr) -> Uint32:
    """GCMoEScheduler::get_num_tokens from expert wave*32+lane registers."""
    selected = Uint32(0)
    for wave in cutlass.range_constexpr((local_experts + 31) // 32):
        if Uint32(expert) == Uint32(wave * 32) + lane:
            selected = counts[wave]
    return cute.arch.shuffle_sync(selected, Uint32(expert) % Uint32(32))


@cute.jit
def advance_expert(counts: cute.Tensor, token_idx: Uint32,
                   current_expert: Int32, expert_start: Uint32,
                   expert_end: Uint32, pool_block_offset: Uint32,
                   lane: Uint32, local_experts: cutlass.Constexpr,
                   block_m: cutlass.Constexpr):
    """Advance the unpadded token interval and its padded pool prefix."""
    while token_idx >= expert_end and current_expert < Int32(local_experts):
        current_expert += Int32(1)
        if current_expert < Int32(local_experts):
            pool_block_offset += (expert_end - expert_start +
                                  Uint32(block_m - 1)) // Uint32(block_m)
            expert_start = expert_end
            expert_end += cached_num_tokens(
                counts, current_expert, lane, local_experts)
    return current_expert, expert_start, expert_end, pool_block_offset


@cute.jit
def schedule_tasks(task: cute.Pointer, full: cute.Pointer, empty: cute.Pointer,
                   recv_ptr: cute.Pointer, l1_count_ptr: cute.Pointer,
                   l2_count_ptr: cute.Pointer, shared_l1_count_ptr: cute.Pointer,
                   shared_l2_count_ptr: cute.Pointer, expert_counts: cute.Tensor,
                   iteration: Uint32, lane: Int32, block: Int32, num_tokens: Uint32,
                   block_m: cutlass.Constexpr,
                   compute_sms: cutlass.Constexpr,
                   dispatch_sms: cutlass.Constexpr,
                   hidden: cutlass.Constexpr,
                   intermediate: cutlass.Constexpr,
                   l1_clusters: cutlass.Constexpr,
                   l2_clusters: cutlass.Constexpr,
                   local_experts: cutlass.Constexpr,
                   num_ranks: cutlass.Constexpr,
                   shared_experts: cutlass.Constexpr,
                   l1_group: cutlass.Constexpr = 1,
                   routed_w2_map: cute.Pointer = None,
                   shared_w2_map: cute.Pointer = None,
                   w2_prefetch: cutlass.Constexpr = 0,
                   routed_w1_map: cute.Pointer = None,
                   w1_prefetch: cutlass.Constexpr = 0,
                   w1_prefetch_experts: cutlass.Constexpr = 0,
                   sched_trace: cutlass.Constexpr = 0,
                   incremental: cutlass.Constexpr = 0,
                   dense: cutlass.Constexpr = 0,
                   fixed_pool_blocks: cutlass.Constexpr = 0,
) -> None:
    """Publish shared and interleaved routed tasks, then the end sentinel."""
    if cutlass.const_expr(sched_trace):
        r2s_t0 = read_clock64()
        r2s_l1 = Uint64(0)
        r2s_l2 = Uint64(0)
    shared_m_blocks = (num_tokens + Uint32(block_m - 1)) // \
        Uint32(block_m)
    shared_l2_early = (shared_m_blocks * Uint32(l2_clusters) <=
                       Uint32(compute_sms))
    if cutlass.const_expr(shared_experts > 0):
        shared_l1_clusters = l1_clusters * shared_experts
        iteration = publish_shared_phase(
            task, full, empty, shared_l1_count_ptr, iteration,
            Int32(lane), Uint32(block // 2),
            Uint32(GCBlockPhase.SharedLinear1),
            num_tokens, block_m, shared_l1_clusters,
            compute_sms, 2 * intermediate * shared_experts,
            hidden)
        if shared_l2_early:
            iteration = publish_shared_phase(
                task, full, empty, shared_l2_count_ptr, iteration,
                Int32(lane), Uint32(block // 2),
                Uint32(GCBlockPhase.SharedLinear2),
                num_tokens, block_m, l2_clusters,
                compute_sms, hidden,
                intermediate * shared_experts,
                shared_w2_map, w2_prefetch)
    if cutlass.const_expr(w1_prefetch):
        # Issue before the receive-count poll: role1 is still routing, and
        # only the shared stage's TMA competes for DRAM in this window.
        prefetch_w1_prefix(routed_w1_map, Uint32(block // 2), Uint32(lane),
                           hidden // 128, 2 * intermediate // 128,
                           w1_prefetch_experts, (compute_sms // 2) * 32)
    if cutlass.const_expr(sched_trace):
        r2s_shared = read_clock64()
    # Each lane owns experts wave*32+lane in registers, as in
    # GCMoEScheduler. The count cache survives routed L1/L2 task
    # claims, without an E-dependent shared prefix allocation.
    if cutlass.const_expr(dense):
        # Dense static dispatch: every local expert processes every
        # global token, so each expert's count is the full gather width
        # and the routed pool layout is static. No receive quorum is
        # polled at all: the routed L1/L2 task stream below starts as
        # soon as the shared phase published, so the weight stream
        # overlaps dispatch instead of waiting for the count chain.
        total_tokens = num_tokens * Uint32(num_ranks)
        for wave in cutlass.range_constexpr(
                (local_experts + 31) // 32):
            local_expert = Uint32(wave * 32 + lane)
            static_count = Uint32(0)
            if local_expert < Uint32(local_experts):
                static_count = total_tokens
            expert_counts[wave] = static_count
    elif cutlass.const_expr(incremental and local_experts <= 32):
        # Staggered publication: per-expert receive-count quorums land
        # at different times, and the routed task stream's pool-block
        # prefix only depends on experts 0..e. Once a prefix of experts
        # has quorumed, publish their leading L1 tasks immediately while
        # later experts are still in flight. Publication keeps the global
        # task-index order and the same claim counters, so the interleaved
        # loop below continues exactly where this left off. Pending
        # (still-zero) experts contribute no pool blocks, so already
        # published prefixes stay stable; the cap keeps the first L2
        # wave's L1 lead intact so the interleave rhythm is unchanged.
        # A speculative claim that outruns the prefix waits as pending
        # (never dropped) and is flushed once the final count is known.
        expected = Uint32(dispatch_sms * num_ranks)
        for wave in cutlass.range_constexpr(
                (local_experts + 31) // 32):
            expert_counts[wave] = Uint32(0)
        own_arrived = Uint32(0)
        if lane >= Int32(local_experts):
            own_arrived = Uint32(1)
        pending_idx = Uint32(0xffffffff)
        # Loop-carried names get a typed seed so every join point sees
        # one type; the poll/publish body reassigns them before use.
        count = Uint64(0)
        local_expert = Uint32(0)
        m_block = Uint32(0)
        valid_m = Uint32(0)
        task_idx = Uint32(0)
        pool_block = Uint32(0)
        n_cluster = Uint32(0)
        l1_tasks_const = (l1_clusters + l1_group - 1) // l1_group
        inc_cap_blocks = (compute_sms // 2 + l2_clusters - 1) // l2_clusters
        polling = True
        while polling:
            for wave in cutlass.range_constexpr(
                    (local_experts + 31) // 32):
                local_expert = Uint32(wave * 32 + lane)
                if local_expert < Uint32(local_experts) and \
                        own_arrived == Uint32(0):
                    count = ld_volatile_u64(
                        recv_ptr + local_expert * 2)
                    if Uint32(count >> 32) == expected:
                        count = ld_acquire_sys_u64(
                            recv_ptr + local_expert * 2)
                        expert_counts[wave] = Uint32(count)
                        own_arrived = Uint32(1)
            cute.arch.sync_warp()
            done_mask = Uint32(
                cute.arch.vote_ballot_sync(own_arrived == Uint32(1)))
            if done_mask == Uint32(0xffffffff):
                polling = False
            else:
                # Longest run of quorumed experts from expert 0; lanes
                # past the expert count hold zero blocks.
                prefix_mask = (done_mask ^ (done_mask + Uint32(1))) \
                    >> Uint32(1)
                lane_blocks = Uint32(0)
                for wave in cutlass.range_constexpr(
                        (local_experts + 31) // 32):
                    if (prefix_mask >> Uint32(wave * 32 + lane)) & \
                            Uint32(1) != Uint32(0):
                        received = expert_counts[wave]
                        lane_blocks += (received + Uint32(block_m - 1)) \
                            // Uint32(block_m)
                prefix_blocks = cute.arch.warp_redux_sync(
                    lane_blocks, 'add')
                limit = min(prefix_blocks, Uint32(inc_cap_blocks)) * \
                    Uint32(l1_tasks_const)
                publish_idx = Uint32(0xffffffff)
                if pending_idx < limit:
                    publish_idx = pending_idx
                    pending_idx = Uint32(0xffffffff)
                if publish_idx == Uint32(0xffffffff) and \
                        pending_idx == Uint32(0xffffffff):
                    # One speculative claim per round; a warp holding a
                    # pending index waits instead of claiming another.
                    task_idx = claim_task(l1_count_ptr, Int32(lane))
                    if task_idx < limit:
                        publish_idx = task_idx
                    else:
                        pending_idx = task_idx
                if publish_idx != Uint32(0xffffffff):
                    wait_task_slot(empty, iteration)
                    pool_block = publish_idx // Uint32(l1_tasks_const)
                    n_cluster = (publish_idx % Uint32(l1_tasks_const)) * \
                        Uint32(l1_group)
                    local_expert, m_block, valid_m = \
                        locate_routed_pool_block(
                            expert_counts, pool_block, Uint32(lane),
                            local_experts, block_m)
                    for offset in cutlass.range_constexpr(l1_group):
                        if n_cluster + Uint32(offset) < Uint32(l1_clusters):
                            if cutlass.const_expr(offset > 0):
                                wait_task_slot(empty, iteration)
                            publish_iteration(task, full, iteration, Int32(lane),
                                              Uint32(GCBlockPhase.Linear1), local_expert,
                                              m_block, n_cluster + Uint32(offset),
                                              local_expert * Uint32(fixed_pool_blocks) + m_block if cutlass.const_expr(fixed_pool_blocks) else pool_block, valid_m,
                                              Uint32(2 * intermediate), Uint32(hidden))
                            iteration = Uint32(iteration + Uint32(1))
                    if cutlass.const_expr(sched_trace):
                        if r2s_l1 == Uint64(0):
                            r2s_l1 = read_clock64()
                cute.arch.sync_warp()
    else:
        for wave in cutlass.range_constexpr(
                (local_experts + 31) // 32):
            local_expert = Uint32(wave * 32 + lane)
            count = Uint64(0)
            if local_expert < Uint32(local_experts):
                while Uint32(count >> 32) != Uint32(
                        dispatch_sms * num_ranks):
                    count = ld_volatile_u64(recv_ptr + local_expert * 2)
                count = ld_acquire_sys_u64(recv_ptr + local_expert * 2)
            expert_counts[wave] = Uint32(count)
            if cutlass.const_expr(sched_trace):
                if local_expert < Uint32(local_experts):
                    cute.printf('TRACE_R2Q e={} q={}\n', local_expert,
                                Uint32(read_clock64() - r2s_t0))
    cute.arch.sync_warp()
    if cutlass.const_expr(sched_trace):
        r2s_counts = read_clock64()
    lane_m_blocks = Uint32(0)
    for wave in cutlass.range_constexpr(
            (local_experts + 31) // 32):
        received = expert_counts[wave]
        own_blocks = (received + Uint32(block_m - 1)) // \
            Uint32(block_m)
        lane_m_blocks += own_blocks
    routed_m_blocks = cute.arch.warp_redux_sync(
        lane_m_blocks, 'add')
    if cutlass.const_expr(incremental and local_experts <= 32):
        # A speculative claim can sit past the quorum-time prefix; the
        # final block count now decides whether it was a real task.
        if pending_idx < routed_m_blocks * l1_tasks_const:
            wait_task_slot(empty, iteration)
            pool_block = pending_idx // Uint32(l1_tasks_const)
            n_cluster = (pending_idx % Uint32(l1_tasks_const)) * \
                Uint32(l1_group)
            local_expert, m_block, valid_m = \
                locate_routed_pool_block(
                    expert_counts, pool_block, Uint32(lane),
                    local_experts, block_m)
            for offset in cutlass.range_constexpr(l1_group):
                if n_cluster + Uint32(offset) < Uint32(l1_clusters):
                    if cutlass.const_expr(offset > 0):
                        wait_task_slot(empty, iteration)
                    publish_iteration(task, full, iteration, Int32(lane),
                                      Uint32(GCBlockPhase.Linear1), local_expert,
                                      m_block, n_cluster + Uint32(offset),
                                              local_expert * Uint32(fixed_pool_blocks) + m_block if cutlass.const_expr(fixed_pool_blocks) else pool_block, valid_m,
                                      Uint32(2 * intermediate), Uint32(hidden))
                    iteration = Uint32(iteration + Uint32(1))
            if cutlass.const_expr(sched_trace):
                if r2s_l1 == Uint64(0):
                    r2s_l1 = read_clock64()
    # Match GCMoEScheduler::get_gc_num_l1_warmup_waves and
    # get_next_task for one locality domain: enough L1 work is
    # issued before the first L2 wave, then one L1 follows each
    # successful L2 claim until the L1 queue is exhausted.
    num_clusters = compute_sms // 2
    l1_tasks = (l1_clusters + l1_group - 1) // l1_group
    first_l2_m_blocks = (num_clusters + l2_clusters - 1) // l2_clusters
    first_l2_warmup = (first_l2_m_blocks * l1_tasks +
                       num_clusters - 1) // num_clusters
    interleave_diff = max(l1_tasks - l2_clusters, 0)
    l1_warmup = Uint32(0)
    if routed_m_blocks > 0:
        interleave_warmup = (l1_tasks +
                             (routed_m_blocks - 1) * interleave_diff +
                             num_clusters - 1) // num_clusters + 1
        total_l1_waves = (routed_m_blocks * l1_tasks +
                          num_clusters - 1) // num_clusters
        l1_warmup = min(total_l1_waves,
                        max(Uint32(first_l2_warmup), interleave_warmup))
    l1_done = Uint32(0xffffffff)
    # Loop-carried names get a typed seed so every join point in the
    # scheduling loop sees one type on both the incremental and the
    # non-incremental path; the body reassigns them before use.
    local_expert = Uint32(0)
    m_block = Uint32(0)
    valid_m = Uint32(0)
    task_idx = Uint32(0)
    pool_block = Uint32(0)
    n_cluster = Uint32(0)
    scheduling = True
    while scheduling:
        wait_task_slot(empty, iteration)
        fetching = True
        while fetching:
            if l1_warmup != l1_done and l1_warmup > 0:
                l1_warmup -= Uint32(1)
                task_idx = claim_task(l1_count_ptr, Int32(lane))
                if task_idx >= routed_m_blocks * l1_tasks:
                    l1_warmup = l1_done
                else:
                    pool_block = task_idx // l1_tasks
                    n_cluster = (task_idx % l1_tasks) * Uint32(l1_group)
                    local_expert, m_block, valid_m = \
                        locate_routed_pool_block(
                            expert_counts, pool_block, Uint32(lane),
                            local_experts, block_m)
                    for offset in cutlass.range_constexpr(l1_group):
                        if n_cluster + Uint32(offset) < Uint32(l1_clusters):
                            if cutlass.const_expr(offset > 0):
                                wait_task_slot(empty, iteration)
                            publish_iteration(task, full, iteration, Int32(lane),
                                              Uint32(GCBlockPhase.Linear1), local_expert,
                                              m_block, n_cluster + Uint32(offset),
                                              local_expert * Uint32(fixed_pool_blocks) + m_block if cutlass.const_expr(fixed_pool_blocks) else pool_block, valid_m,
                                              Uint32(2 * intermediate), Uint32(hidden))
                            iteration = Uint32(iteration + Uint32(1))
                    if cutlass.const_expr(sched_trace):
                        if r2s_l1 == Uint64(0):
                            r2s_l1 = read_clock64()
                    fetching = False
            else:
                task_idx = claim_task(l2_count_ptr, Int32(lane))
                if task_idx >= routed_m_blocks * l2_clusters:
                    scheduling = False
                    fetching = False
                else:
                    if l1_warmup != l1_done:
                        l1_warmup = Uint32(1)
                    pool_block = task_idx // l2_clusters
                    n_cluster = task_idx % l2_clusters
                    local_expert, m_block, valid_m = \
                        locate_routed_pool_block(
                            expert_counts, pool_block, Uint32(lane),
                            local_experts, block_m)
                    required_l1 = (pool_block + 1) * l1_tasks
                    if cutlass.const_expr(w2_prefetch):
                        # The producer first waits the task's Linear1 output
                        # mask before its first W2 TMA; move that gmem fetch
                        # into the Linear1 phase instead.
                        prefetch_w2_tiles(routed_w2_map, n_cluster,
                                          local_expert, Uint32(lane),
                                          intermediate // 128)
                    while ld_volatile_u32(l1_count_ptr) < required_l1:
                        pass
                    publish_iteration(task, full, iteration, Int32(lane),
                                      Uint32(GCBlockPhase.Linear2), local_expert,
                                      m_block, n_cluster,
                                      local_expert * Uint32(fixed_pool_blocks) + m_block if cutlass.const_expr(fixed_pool_blocks) else pool_block, valid_m,
                                      Uint32(hidden), Uint32(intermediate))
                    iteration = Uint32(iteration + Uint32(1))
                    if cutlass.const_expr(sched_trace):
                        if r2s_l2 == Uint64(0):
                            r2s_l2 = read_clock64()
                    fetching = False
    if cutlass.const_expr(shared_experts > 0):
        if not shared_l2_early:
            iteration = publish_shared_phase(
                task, full, empty, shared_l2_count_ptr, iteration,
                Int32(lane), Uint32(block // 2),
                Uint32(GCBlockPhase.SharedLinear2),
                num_tokens, block_m, l2_clusters,
                compute_sms, hidden,
                intermediate * shared_experts,
                shared_w2_map, w2_prefetch)
    wait_task_slot(empty, iteration)
    publish_iteration(task, full, iteration, Int32(lane),
                      Uint32(GCBlockPhase.None_), Uint32(0),
                      Uint32(0), Uint32(0),
                      Uint32(0), Uint32(0), Uint32(0), Uint32(0))
    if cutlass.const_expr(sched_trace):
        if lane == Int32(0):
            cute.printf('TRACE_R2S c0={} shared={} counts={} l1={} l2={} end={}\n',
                        Uint32(r2s_t0 & Uint64(0xffffffff)),
                        Uint32(r2s_shared - r2s_t0),
                        Uint32(r2s_counts - r2s_t0),
                        Uint32(r2s_l1 - r2s_t0),
                        Uint32(r2s_l2 - r2s_t0),
                        Uint32(read_clock64() - r2s_t0))
