# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The PP sampled-result broadcast on CUDA copy engines, synchronized on the GPU.

The last PP rank sends each step's sampled tokens, sample counts and (with spec
decode) drafts to every other rank, which applies them `pp_size` steps later.
Over NCCL, each receiver posts a receive kernel that occupies SMs until the last
rank sends. Here, nothing runs on the receivers until the result is used.

Each receiver shares a ring of `depth` slots and a `full` flag; the last rank
shares one `empty` flag per receiver. For the k-th broadcast (`seq = k`, slot
`k % depth`):

- last rank: pack the result into a local staging slot on the main stream; on a
  side stream, wait every receiver's `empty >= seq - depth`, peer-copy the slot
  to each receiver, then write each receiver's `full = seq`. With drafts, the
  flag is written after the drafts' copy.
- receiver: when the result is used, the main stream waits `full >= seq`, reads
  the slot in place, then writes `empty = seq` on the last rank.

Both sides count broadcasts alike, since whether a step broadcasts depends only
on the scheduler output (`compute_need_sampled_mask`).

With `depth >= pp_size`, the last rank's wait is already satisfied when it is
queued: a receiver uses broadcast k at the start of step k + pp_size (in steps),
before its model runs for that step, and the last rank sends broadcast
k + depth only after computing a step >= k + pp_size, which needs that model
output. So the last rank's copies never wait on a receiver's later work, and
unlike a posted NCCL receive, a receiver can synchronize its device (or compile
a kernel) at any point without deadlocking the pipeline.

Same requirements as `CopyEngineTransport` (one NVLink domain), CUDA only.
"""

from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.pp_transport.copy_engine import (
    _DATA_OFFSET,
    CopyEngineUnavailable,
    _ChainSetup,
    _check,
    _CudaCopyEngines,
    _device_bytes,
)

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator


def _round_up(n: int, to: int) -> int:
    return -(-n // to) * to


class CopyEngineBroadcast:
    def __init__(
        self,
        pp_group: "GroupCoordinator",
        max_num_reqs: int,
        max_sample_len: int,
        num_speculative_steps: int,
        depth: int,
    ) -> None:
        """Collective over the PP, TP and PCP groups. Raises
        `CopyEngineUnavailable` on every rank alike if copy engines are not
        usable on some rank."""
        from vllm.platforms import current_platform

        if not current_platform.is_cuda():
            raise CopyEngineUnavailable("the PP sampled-result broadcast needs CUDA")
        assert depth >= pp_group.world_size
        setup = _ChainSetup(pp_group)
        rank, world = pp_group.rank_in_group, pp_group.world_size
        last = world - 1
        self.is_last_rank = rank == last
        self.depth = depth
        self.num_speculative_steps = num_speculative_steps
        # Tokens (int64), num_sampled and num_rejected (int32), drafts (int64).
        row_bytes = 8 * max_sample_len + 8 + 8 * num_speculative_steps
        self.slot_bytes = _round_up(max_num_reqs * row_bytes, 256)
        # Receivers: `full` at 0, the staging for a cross-node `empty` write at
        # 8, the ring from _DATA_OFFSET. Last rank: receiver r's `empty` at
        # 8 * r, the staging for a cross-node `full` write at 8 * last.
        recv_nbytes = _DATA_OFFSET + depth * self.slot_bytes
        send_nbytes = _round_up(8 * world, 256)
        nbytes = send_nbytes if self.is_last_rank else recv_nbytes

        def allocate() -> tuple[Any, ...]:
            phys, _ = setup.device()
            ptr, handle = setup.share(nbytes)
            return ptr, handle, phys

        ranks = setup.step(allocate)
        ptr = ranks[rank][0]

        def connect() -> Any:
            setup.check_connected([r[2] for r in ranks])
            if not self.is_last_rank:
                return setup.open(ranks[last][1], send_nbytes)
            peers = [setup.open(ranks[r][1], recv_nbytes) for r in range(last)]
            return peers, setup.share_local(depth * self.slot_bytes)

        connected = setup.step(connect)[rank]

        self.cross_node = not setup.one_node
        self.seq = 0
        if self.is_last_rank:
            peers, staging_ptr = connected
            self.staging_ptr = staging_ptr
            self.staging = _device_bytes(staging_ptr, depth * self.slot_bytes)
            self.peer_full = peers
            self.peer_ring = [p + _DATA_OFFSET for p in peers]
            self.empty = [ptr + 8 * r for r in range(last)]
            self.flag_staging = ptr + 8 * last
            self.stream = torch.cuda.Stream()
            # Per slot, the last peer copy out of its staging.
            self.slot_done: list[torch.cuda.Event | None] = [None] * depth
            # The slot and row count whose drafts are still to be sent.
            self.drafts_pending: tuple[int, int, int] | None = None
        else:
            self.ring = _device_bytes(ptr + _DATA_OFFSET, depth * self.slot_bytes)
            self.full = ptr
            self.peer_empty = connected + 8 * rank
            self.flag_staging = ptr + 8

    def _slot(self, buf: torch.Tensor, slot: int, n: int, sample_len: int):
        """Views of slot `slot` of `buf` for `n` rows: tokens [n, sample_len],
        counts [2, n] and drafts [n, num_speculative_steps]."""
        base = slot * self.slot_bytes
        counts_at = base + 8 * n * sample_len
        drafts_at = counts_at + 8 * n
        tokens = buf[base:counts_at].view(torch.int64).view(n, sample_len)
        counts = buf[counts_at:drafts_at].view(torch.int32).view(2, n)
        drafts = buf[drafts_at : drafts_at + 8 * n * self.num_speculative_steps]
        drafts = drafts.view(torch.int64).view(n, self.num_speculative_steps)
        return tokens, counts, drafts

    def _write_flag(self, stream: torch.cuda.Stream, addr: int, value: int) -> None:
        if self.cross_node:
            _CudaCopyEngines.write_remote_flag(stream, addr, value, self.flag_staging)
        else:
            _CudaCopyEngines.write_flag(stream, addr, value)

    # Last rank.

    def send(
        self,
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        with_drafts: bool,
    ) -> None:
        """Send this step's sampled tokens and counts. With `with_drafts`, the
        receivers see them only once `send_drafts` has been called too."""
        assert self.is_last_rank and self.drafts_pending is None
        n, sample_len = sampled_tokens.shape
        self.seq += 1
        slot = self.seq % self.depth
        main = torch.cuda.current_stream()
        if (done := self.slot_done[slot]) is not None:
            main.wait_event(done)
        tokens, counts, _ = self._slot(self.staging, slot, n, sample_len)
        tokens.copy_(sampled_tokens)
        torch.stack((num_sampled, num_rejected), out=counts)
        nbytes = 8 * n * (sample_len + 1)
        self._copy(slot, 0, nbytes, publish=not with_drafts)
        if with_drafts:
            self.drafts_pending = (slot, n, sample_len)

    def send_drafts(self, draft_tokens: torch.Tensor) -> None:
        assert self.is_last_rank and self.drafts_pending is not None
        slot, n, sample_len = self.drafts_pending
        self.drafts_pending = None
        _, _, drafts = self._slot(self.staging, slot, n, sample_len)
        drafts.copy_(draft_tokens)
        start = 8 * n * (sample_len + 1)
        self._copy(slot, start, start + drafts.nbytes, publish=True)

    def _copy(self, slot: int, start: int, end: int, publish: bool) -> None:
        """Copy bytes [start, end) of the staging slot to every receiver once
        the main stream has packed them, then optionally publish the slot."""
        from cuda.bindings import runtime as cudart

        stream = self.stream
        stream.wait_stream(torch.cuda.current_stream())
        if start == 0 and self.seq > self.depth:
            # Already satisfied when queued; see the module docstring.
            for empty in self.empty:
                _CudaCopyEngines.wait_flag(stream, empty, self.seq - self.depth)
        offset = slot * self.slot_bytes + start
        kind = cudart.cudaMemcpyKind.cudaMemcpyDefault
        for ring in self.peer_ring:
            result = cudart.cudaMemcpyAsync(
                ring + offset,
                self.staging_ptr + offset,
                end - start,
                kind,
                stream.cuda_stream,
            )
            _check(result)
        if publish:
            for full in self.peer_full:
                self._write_flag(stream, full, self.seq)
        done = torch.cuda.Event()
        done.record(stream)
        self.slot_done[slot] = done

    # Receivers.

    def recv(
        self, n: int, sample_len: int, with_drafts: bool
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """The sequence number and slot views (tokens, counts, drafts) of this
        step's broadcast. Read them only after `wait`, and call `release` once
        the reads are queued."""
        assert not self.is_last_rank
        self.seq += 1
        tokens, counts, drafts = self._slot(
            self.ring, self.seq % self.depth, n, sample_len
        )
        return self.seq, tokens, counts, drafts if with_drafts else None

    def wait(self, stream: torch.cuda.Stream, seq: int) -> None:
        _CudaCopyEngines.wait_flag(stream, self.full, seq)

    def release(self, stream: torch.cuda.Stream, seq: int) -> None:
        """Let the last rank reuse broadcast `seq`'s slot once `stream`'s
        queued work is done. Needed for every broadcast, read or not."""
        self._write_flag(stream, self.peer_empty, seq)
