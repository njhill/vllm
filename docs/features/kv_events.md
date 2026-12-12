# KV event snapshots

A cache-aware router builds its index from the ZMQ KV event stream. When it
starts late, restarts or misses events, it can load a snapshot of a publisher's
current cache state through the replay socket and then follow the live stream
from where the snapshot ends.

## Enable snapshots

```bash
vllm serve Qwen/Qwen3-0.6B --enable-prefix-caching \
  --kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:5558","enable_snapshots":true,"topic":"kv-events"}'
```

Snapshots are served on `replay_endpoint`, which they require. TCP ports are
offset by the data-parallel rank, and `tcp://*:0` picks a free port. The
`/kv_event_sources` route and the Rust frontend's `GetKvEventSources` gRPC call
report each rank's addresses.

To try it, run the example subscriber:

```bash
.venv/bin/python examples/features/kv_events/kv_events_snapshot_subscriber.py \
  --endpoint tcp://localhost:5557 \
  --replay-endpoint tcp://localhost:5558 --topic kv-events
```

It loads a snapshot, follows live events, and starts over after a sequence gap,
a publisher restart or a missed heartbeat. It prints the events; building a
routing index is the router's job. Run one subscriber per publisher and
data-parallel rank. These sockets follow the existing trusted-network ZMQ model;
see [security guidance](../usage/security.md).

## Wire format

Without `enable_snapshots`, nothing changes. With it:

- Live sequences start at 1. Live and replay batches are
  `IdentifiedKVEventBatch`: a `KVEventBatch` with one more trailing element,
  the 16-byte `publisher_id`, which changes only when the publisher restarts.
  Decoders that skip extra trailing elements, such as msgspec's `KVEventBatch`,
  read it unchanged. Decoders that require the exact element count reject it,
  among them llm-d-router builds without
  [llm-d/llm-d-router#2946](https://github.com/llm-d/llm-d-router/pull/2946).
  Upgrade those consumers before you enable snapshots.
- An idle publisher sends a heartbeat every second: an empty batch under the
  last sequence it published, or 0 if it has published nothing. Published
  batches are never empty. A heartbeat whose sequence a subscriber has not
  received exposes a lost final batch.
- A replay request from sequence 0 returns every batch from the start. While
  the replay buffer still holds sequence 1, that is an ordinary replay.
  Otherwise the first message is a snapshot, shaped like any replayed batch:
  the topic, the sequence S of the last batch it covers, and one
  `IdentifiedKVEventBatch` holding all its events. The batches after S follow
  as an ordinary replay, then the usual end marker with sequence `-1`. An end marker with sequence `-2` means
  snapshots are unavailable.
- A replay request from a later sequence the buffer no longer holds returns no
  batches and ends with sequence `-2`; the consumer must clear its state and
  replay from 0. Other replay requests are unchanged.

## Load a snapshot and follow live events

1. Subscribe to live events and wait for one message before you send the
   replay request. A SUB socket drops messages until its subscription reaches
   the publisher, and an idle publisher sends heartbeats.
2. Keep buffering live messages while the replay is outstanding.
3. Send a replay request from sequence 0 and apply its batches in order to an
   index that holds nothing for this publisher. The first message covers
   everything up to its sequence; later ones must be consecutive.
4. Drop buffered messages at or below the last replayed sequence. Apply the
   rest only if their `publisher_id` matches and their sequences continue with
   no gaps.
5. Keep applying consecutive live messages. Skip messages below the next
   expected sequence; a heartbeat at or above it means a batch was lost.
6. On a gap, an identity change, a timeout, a `-2` end marker or a full buffer,
   clear this publisher's state and start again. Do not route on an index that
   has not finished loading.

`SnapshotClient` in the example does the transport part of these steps.
`bootstrap()` returns the replayed payloads followed by the checked buffered
messages. Its `ready` flag only reports that the transport is in sync; the
caller decides when its own index is ready.

## How a snapshot is built

The recorder keeps one record per block hash: parent, tokens and hash inputs,
plus a reference count per scope (medium, KV cache group, locality,
ownership). It keeps a record while the block is resident anywhere, while a
kept record names it as parent, and for 64 event-carrying batches after the
block was last resident, because an offload store can land after the GPU copy
is gone.

A snapshot replays the records as an eviction history would, parents first:

1. Store each block it can rebuild with its tokens, in one of its live scopes,
   where the store counts toward its residency. A block without a live scope
   that its tokens were stated in, such as an evicted ancestor or a block left
   only in an offload tier, is stored in its group's GPU scope instead.
2. After the descendants of a block stored in its GPU scope instead, store it
   by hash, without tokens, in its live scopes, then remove the GPU-scope copy.
3. Store the remaining live blocks by hash until every scope has its count.

No event removes a live copy, so consumers that count references per scope and
hash and consumers that keep sets of blocks both end with the live state.
`AllBlocksCleared` from the GPU block pool clears GPU residency; offloaded
blocks and their metadata stay. Consumers must treat the live stream the same
way.

KV cache groups with the same block size share one record per hash. Groups
that skip null or masked blocks, such as sliding-window or Mamba groups, list
fewer hashes than their token span. Their stores only add residency to blocks
another store taught, and a snapshot restores that residency with token-less
stores. Offload stores can omit `extra_keys` and `lookahead_token_ids`; the
recorder compares them once a store states them.

## Limits, cost and failures

- The recorder runs on its own thread in the engine process and builds a
  snapshot when a replay request needs one. The publisher thread serves it,
  followed by the batches after it, and reuses it for later requests while
  the replay buffer still holds those batches. Requests that arrive during a
  build share it.
- Its input queue holds 4,096 batches. When the queue is full, the publisher
  waits up to one second for room.
- Records and live references are each capped at `snapshot_max_blocks` (one
  million by default), recently dead records at 65,536 (the oldest leave
  first), and snapshots at `snapshot_max_response_bytes` (256 MiB by default).
  The example caps buffered bootstrap data at 64 MiB.
- The recorder shares the engine's Python GIL, so the engine slows down while a
  snapshot is built, for about as long as the build takes. A snapshot of 375K
  blocks takes about one second under load.
- Snapshots are best effort. A block cannot be rebuilt when no store taught its
  tokens, for example a store whose parent or own record is already gone, or a
  store that skips blocks no other store taught. A hash restated with other
  inputs cannot be rebuilt either; KV cache groups with different block sizes
  do this. A snapshot leaves such blocks and their descendants out, and
  consumers learn them when they are stored again.
- A queue that stays full for one second, an unsupported event, or an exceeded
  limit stops the recorder. It logs, frees its state and answers `-2` until the
  engine restarts. Live publishing continues.
- Use incremental KV event reporting. Per-request `full` reporting re-announces
  existing blocks as new stores, and reference counts cannot tell the two
  apart.
