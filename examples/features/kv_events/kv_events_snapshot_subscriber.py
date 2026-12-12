# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bootstrap from a KV snapshot and resynchronize after gaps or restarts."""

import argparse
import time

import msgspec
import zmq


class ResyncRequired(RuntimeError):
    pass


class _Identity(msgspec.Struct, array_like=True):
    """The publisher identity of a batch; events stay encoded."""

    ts: float
    events: list[msgspec.Raw]
    data_parallel_rank: int | None = None
    publisher_id: bytes | None = None


_identity = msgspec.msgpack.Decoder(_Identity)


class SnapshotClient:
    """One publisher's snapshot/live transport; use from a single thread.

    `ready` describes transport continuity. Callers must build and install a
    private index before advertising it to their own request-serving path.
    """

    MAX_BUFFER_BYTES = 64 * 1024 * 1024

    def __init__(self, live_endpoint, replay_endpoint, topic=b""):
        self.context = zmq.Context.instance()
        self.sub = self.context.socket(zmq.SUB)
        self.sub.setsockopt(zmq.SUBSCRIBE, topic)
        self.sub.connect(live_endpoint)
        self.endpoint = replay_endpoint
        self.ready = False
        self.publisher_id = None
        self.next_seq = None
        self.last_receive = time.monotonic()

    def _read(self):
        """Return (publisher id, sequence, payload, whether a heartbeat)."""
        frames = self.sub.recv_multipart()
        self.last_receive = time.monotonic()
        if len(frames) != 3 or len(frames[1]) != 8:
            self.ready = False
            raise ResyncRequired("malformed live message")
        _, sequence, payload = frames
        batch = _identity.decode(payload)
        if batch.publisher_id is None:
            self.ready = False
            raise ResyncRequired("publisher does not serve snapshots")
        seq = int.from_bytes(sequence, "big")
        return batch.publisher_id, seq, payload, not batch.events

    def bootstrap(self, timeout=10):
        """Return the payloads of a replay from sequence 0, which starts with a
        snapshot once the publisher's history has left its replay buffer, plus
        the contiguous buffered live suffix.

        Build a private index from these payloads and only then expose it. On
        any exception the source stays unready.
        """
        self.ready = False
        deadline = time.monotonic() + timeout
        # Seeing a live message establishes subscription delivery. An idle
        # publisher sends heartbeats, so this does not require inference.
        if not self.sub.poll(max(0, int((deadline - time.monotonic()) * 1000))):
            raise ResyncRequired("live subscription timed out")
        buffered = [self._read()]
        size = len(buffered[0][2])
        publisher_id = buffered[0][0]
        payloads, last = [], None
        with self.context.socket(zmq.DEALER) as replay:
            replay.setsockopt(zmq.LINGER, 0)
            replay.connect(self.endpoint)
            replay.send_multipart([b"", (0).to_bytes(8, "big")])
            poller = zmq.Poller()
            poller.register(replay, zmq.POLLIN)
            poller.register(self.sub, zmq.POLLIN)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ResyncRequired("replay timed out")
                available = dict(poller.poll(max(1, int(remaining * 1000))))
                if self.sub in available:
                    message = self._read()
                    size += len(message[2])
                    if size > self.MAX_BUFFER_BYTES:
                        raise ResyncRequired("bootstrap buffer exhausted")
                    buffered.append(message)
                if replay not in available:
                    continue
                # [empty, topic, sequence, payload]; the first message covers
                # everything up to its sequence.
                frames = replay.recv_multipart()
                seq = int.from_bytes(frames[2], "big", signed=True)
                if seq == -2:
                    raise ResyncRequired("history unavailable")
                if seq < 0:
                    break
                payload = frames[3]
                if _identity.decode(payload).publisher_id != publisher_id:
                    raise ResyncRequired("publisher restarted during bootstrap")
                if last is not None and seq != last + 1:
                    raise ResyncRequired("gap in replay")
                payloads.append(payload)
                last = seq
        next_seq = 1 if last is None else last + 1
        for epoch, number, payload, heartbeat in buffered:
            if epoch != publisher_id:
                raise ResyncRequired("publisher restarted during bootstrap")
            if number >= next_seq and (heartbeat or number > next_seq):
                raise ResyncRequired("gap during bootstrap")
            if number == next_seq:
                payloads.append(payload)
                next_seq += 1
        self.publisher_id = publisher_id
        self.next_seq = next_seq
        self.ready = True
        return next_seq - 1, payloads

    def poll(self, timeout_ms=1000):
        if not self.ready:
            raise ResyncRequired("source has not bootstrapped")
        if not self.sub.poll(timeout_ms):
            if time.monotonic() - self.last_receive > 5:
                self.ready = False
                raise ResyncRequired("publisher heartbeat timed out")
            return None
        epoch, seq, payload, heartbeat = self._read()
        if epoch != self.publisher_id:
            self.ready = False
            raise ResyncRequired("publisher restart")
        if seq < self.next_seq:
            return None
        if heartbeat or seq > self.next_seq:
            # A heartbeat repeats the last published sequence.
            self.ready = False
            raise ResyncRequired("live sequence gap")
        self.next_seq += 1
        return payload

    def close(self):
        self.ready = False
        self.sub.close(linger=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="tcp://localhost:5557")
    parser.add_argument("--replay-endpoint", default="tcp://localhost:5558")
    parser.add_argument("--topic", default="kv-events")
    args = parser.parse_args()
    client = SnapshotClient(args.endpoint, args.replay_endpoint, args.topic.encode())
    try:
        while True:
            try:
                if not client.ready:
                    sequence, payloads = client.bootstrap()
                    print(f"Bootstrapped through sequence {sequence}:", flush=True)
                    for payload in payloads:
                        print(msgspec.msgpack.decode(payload), flush=True)
                payload = client.poll()
                if payload is not None:
                    print(msgspec.msgpack.decode(payload), flush=True)
            except ResyncRequired as error:
                print(f"Source unavailable; resynchronizing: {error}", flush=True)
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        client.close()


if __name__ == "__main__":
    main()
