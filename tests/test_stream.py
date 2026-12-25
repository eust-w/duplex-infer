"""Sessions, memory and scheduling of streams, with a backend that has no model."""
import random
import threading
import time

import numpy as np
import pytest
import torch

from duplex_infer.stream import Observation, Scheduler, StreamConfig, StreamOptions
from duplex_infer.stream_test_backend import DeterministicTestBackend


def make(sessions=("a",), delay=0.0, cfg=None, **options):
    events = []
    cfg = StreamConfig(**{"max_sessions": 8, "max_window": 16, "device": "cpu", **(cfg or {})})
    s = Scheduler(DeterministicTestBackend(cfg, delay), cfg, events.extend)
    for sid in sessions:
        s.open(sid, options)
    return s, events


def see(s, sid, i, frames=2, value=None, t=None, **rest):
    x = np.full((frames, 16, 16, 3), i if value is None else value, np.uint8)
    s.observe(Observation(sid, i, i * 1000 if t is None else t, rest.pop("modality", "video"), rest.pop("payload", x), **rest))


def drain(s):
    while s.step():
        pass


def of(events, kind):
    return [e for e in events if e.type == kind]


def all_free(s):
    return sorted(s.cache.free) == list(range(s.cache.num_blocks))


def test_latents_follow_the_stream_and_predictions_follow_them():
    s, events = make(horizon_frames=4, output="full")
    for i in (10, 20, 30):
        see(s, "a", i)
        drain(s)
    updates, predictions = of(events, "latent_update"), of(events, "prediction")
    assert [e.sequence_id for e in updates] == [10, 20, 30] and [e.timestamp for e in updates] == [10000, 20000, 30000]
    assert [float(e.array[0, 0, 0]) for e in updates] == [10, 25, 42.5]  # each remembers the ones before
    assert [e.data["context_frames"] for e in updates] == [2, 4, 6]
    assert predictions[-1].array.shape == (2, 4, 8) and predictions[-1].array[:, 0, 0].tolist() == [43.5, 44.5]
    assert all(set(e.latency) == {"queue_ms", "run_ms", "total_ms", "batch"} for e in updates + predictions)
    d = s.describe("a")
    assert (d["input_cursor"], d["output_cursor"], d["context_frames"], d["queued_frames"]) == (30, 30, 6, 0)


def test_the_window_slides():
    s, events = make(window_frames=6)
    for i in range(10):
        see(s, "a", i)
    drain(s)
    assert of(events, "latent_update")[-1].data["context_frames"] == 6
    assert [b["sequence_ids"] for b in s.describe("a")["blocks"]] == [[7, 7], [8, 8], [9, 9]]
    s.close("a")
    assert all_free(s)


def test_chunks_are_made_of_observations_of_any_length():
    s, events = make(chunk_frames=4)
    see(s, "a", 0, frames=3)
    drain(s)
    assert not of(events, "latent_update")
    see(s, "a", 1, frames=6)
    drain(s)
    assert [e.data["sequence_ids"] for e in of(events, "latent_update")] == [[0, 1], [1, 1]]
    assert s.describe("a")["queued_frames"] == 1


@pytest.mark.parametrize("bad, code", [
    (dict(i=5), "duplicate_sequence"), (dict(i=3), "out_of_order"), (dict(i=6, t=1), "out_of_order"), (dict(i=6, modality="audio"), "unsupported"),
    (dict(i=6, modality="smell"), "unsupported"), (dict(i=6, payload=np.zeros((2, 32, 16, 3), np.uint8)), "shape_changed"),
    (dict(i=6, payload=np.zeros((2, 16, 16, 3), np.float32)), "bad_payload"), (dict(i=6, payload=np.zeros((2, 16, 16), np.uint8)), "bad_payload"),
    (dict(i=6, frames=17), "too_large"), (dict(i=6, generation=3), "stale_generation"), (dict(i=6, frames=2, modality="image"), "bad_payload")])
def test_what_cannot_be_used_is_refused_aloud(bad, code):
    s, events = make()
    see(s, "a", 5)
    see(s, "a", bad.pop("i"), **bad)
    see(s, "a", 7)
    drain(s)
    (e,) = of(events, "observation_dropped")
    assert e.error["code"] == code and e.error["message"]
    assert [e.sequence_id for e in of(events, "latent_update")] == [5, 7]


def test_an_image_is_a_still_clip():
    s, events = make()
    see(s, "a", 9, frames=1, modality="image")
    drain(s)
    assert of(events, "latent_update")[0].array[0, 0] == 9


@pytest.mark.parametrize("policy, kept, lost", [("drop-oldest", [2, 3], [0, 1]), ("drop-newest", [0, 1], [2, 3])])
def test_a_full_queue_drops_as_told_and_says_so(policy, kept, lost):
    s, events = make(queue_frames=4, policy=policy)
    for i in range(4):
        see(s, "a", i)
    assert [e.sequence_id for e in of(events, "observation_dropped")] == lost
    assert all(e.error["code"] == "queue_full" for e in of(events, "observation_dropped"))
    drain(s)
    assert [e.sequence_id for e in of(events, "latent_update")] == kept
    assert [e.data["state"] for e in of(events, "backpressure")] == ["on", "off"]


def test_a_full_queue_can_also_block():
    s, events = make(queue_frames=4, policy="block")
    for i in range(3):
        see(s, "a", i)
    assert len(of(events, "accepted")) == 2  # the connection reads on only after this
    s.step()
    assert len(of(events, "accepted")) == 3
    drain(s)
    assert [e.sequence_id for e in of(events, "latent_update")] == [0, 1, 2] and not of(events, "observation_dropped")
    assert [e.data["state"] for e in of(events, "backpressure")] == ["on", "off"]


def test_sessions_share_batches_but_no_state():
    s, events = make(("a", "b", "c"))
    for i in range(3):
        for sid, v in (("a", 10), ("b", 20), ("c", 40)):
            see(s, sid, i, value=v)
    drain(s)
    assert [len(b) for b in s.backend.batches] == [3, 3, 3]
    last = {e.sid: float(e.array[0, 0]) for e in of(events, "latent_update")}
    assert last == {"a": 17.5, "b": 35, "c": 70}
    held = [b.id for h in s.cache.held.values() for b in h]
    assert len(set(held)) == len(held) == 9


def test_only_what_fits_together_shares_a_batch():
    s, _ = make(())
    for sid, chunk in (("a", 2), ("b", 4), ("c", 2)):
        s.open(sid, {"chunk_frames": chunk})
        see(s, sid, 0, frames=4)
    s.open("d", {})
    s.observe(Observation("d", 0, 0, "video", np.zeros((2, 32, 16, 3), np.uint8)))
    drain(s)
    for batch in s.backend.batches:
        assert len({(u.fresh, u.frames[0].shape) for u in batch}) == 1
    assert sorted(sorted(u.sid for u in b) for b in s.backend.batches) == [["a", "c"], ["a", "c"], ["b"], ["d"]]


def test_a_batch_waits_for_others_only_so_long():
    s, _ = make(("a", "b"), cfg={"max_wait_ms": 80})
    worker = threading.Thread(target=s.run)
    worker.start()
    see(s, "a", 0)
    time.sleep(0.02)
    see(s, "b", 0)
    time.sleep(0.03)
    assert [len(b) for b in s.backend.batches] == [2]  # everybody is there: no need to wait any longer
    start = time.monotonic()
    see(s, "a", 1)
    while len(s.backend.batches) < 2:
        time.sleep(0.002)
    assert 0.07 < time.monotonic() - start < 0.3
    s.stop()
    worker.join()


def test_watching_goes_first_and_nobody_waits_forever():
    s, _ = make(("live", "batch"), queue_frames=512)
    s.sessions["batch"].options.offline = True
    see(s, "live", 0)
    see(s, "batch", 0)
    drain(s)
    s.backend.batches.clear()
    s.backend.batch = 1
    s.turn = 0
    s.predict("live", "p", horizon_frames=2)
    s.predict("live", "r", actions=np.ones((1, 1, 1)))
    s.predict("batch", "o", horizon_frames=2)
    for i in range(1, 30):
        see(s, "live", i)
    drain(s)
    order = [(b[0].kind, b[0].id) for b in s.backend.batches]
    assert [k for k, _ in order[:3]] == ["encode"] * 3 and order[3][1] == "p"  # that is when the one that waited longest is due
    waited = [i for i, (_, id) in enumerate(order) if id]
    assert waited == [3, 7, 11] and len(order) == 32


def test_the_nearest_deadline_goes_first():
    s, events = make(("a", "b"))
    see(s, "a", 0)
    see(s, "b", 0)
    drain(s)
    s.backend.batch, s.turn = 1, 0
    s.backend.batches.clear()
    s.predict("a", "later", horizon_frames=2, deadline_ms=5000)
    s.predict("b", "never", horizon_frames=2)
    s.predict("a", "sooner", horizon_frames=2, deadline_ms=1000)
    s.predict("b", "missed", horizon_frames=2, deadline_ms=0.001)
    time.sleep(0.002)
    drain(s)
    assert [b[0].id for b in s.backend.batches] == ["sooner", "later", "never"]
    (e,) = of(events, "cancelled")
    assert e.data == {"kind": "predict", "reason": "deadline", "request_id": "missed"}


def test_interrupt_stops_output_but_not_watching():
    s, events = make(horizon_frames=2)
    see(s, "a", 0)
    s.step()
    s.predict("a", "mine", horizon_frames=2)
    assert s.interrupt("a")["state"] == "interrupted"
    see(s, "a", 1)
    drain(s)
    assert {b[0].kind for b in s.backend.batches} == {"encode"}  # what was cancelled never ran
    assert len(of(events, "cancelled")) == 2 and not of(events, "prediction")
    assert [e.sequence_id for e in of(events, "latent_update")] == [0, 1]
    with pytest.raises(ValueError, match="interrupted"):
        s.predict("a", horizon_frames=2)
    s.resume("a")
    see(s, "a", 2)
    drain(s)
    assert [e.sequence_id for e in of(events, "prediction")] == [2]


def during(s, action):
    """Do something while a batch runs."""
    def once(_):
        s.backend.fail = None
        t = threading.Thread(target=action)
        t.start()
        t.join(5)
        assert not t.is_alive(), "blocked by the worker"

    s.backend.fail = once


def test_results_from_before_a_reset_are_thrown_away():
    s, events = make(horizon_frames=2)
    see(s, "a", 7, value=100)
    see(s, "a", 8, value=100)
    during(s, lambda: s.reset("a"))
    assert s.step()
    assert not of(events, "latent_update") and all_free(s) and s.stats["stale"] == 1
    (e,) = of(events, "session_reset")
    assert e.generation == 1 and e.data["dropped_sequence_ids"] == [7, 8]
    see(s, "a", 0, value=4)
    drain(s)
    (e,) = of(events, "latent_update")
    assert e.generation == 1 and e.array[0, 0] == 4 and e.data["context_frames"] == 2


@pytest.mark.parametrize("how", ["reset", "interrupt", "close"])
def test_running_requests_can_be_called_off(how):
    s, events = make()
    see(s, "a", 0)
    drain(s)
    s.predict("a", "x", horizon_frames=2)
    during(s, lambda: getattr(s, how)("a"))
    s.step()
    assert not of(events, "prediction") and len(of(events, "cancelled")) == (how != "close")
    if how != "interrupt":
        assert all_free(s)


def test_observing_never_waits_for_the_worker():
    s, events = make(delay=0.2)
    worker = threading.Thread(target=s.run)
    worker.start()
    see(s, "a", 0)
    time.sleep(0.05)
    start = time.monotonic()
    for i in range(1, 20):
        see(s, "a", i)
    assert time.monotonic() - start < 0.05
    s.stop()
    worker.join()


def test_when_memory_is_short_the_longest_memory_is_cut():
    s, events = make(("a", "b", "c"), cfg={"max_sessions": 4, "num_blocks": 12}, window_frames=16, queue_frames=512)
    for i in range(8):
        see(s, "a", i)
    drain(s)
    for i in range(8):
        see(s, "b", i)
        see(s, "c", i)
    drain(s)
    sizes = {sid: s.describe(sid)["context_frames"] for sid in "abc"}
    assert sum(sizes.values()) <= 24 and min(sizes.values()) >= 6 and s.report()["cache_evictions"] > 0
    assert not of(events, "worker_error")
    for sid in "abc":
        s.close(sid)
    assert all_free(s)


def test_failures_stay_with_those_they_concern():
    s, events = make(("a", "b", "c", "d"))

    def full(units):
        if len(units) > 1 or units[0].sid == "c":
            raise torch.OutOfMemoryError("too much")

    s.backend.fail = full
    for sid in "abcd":
        see(s, sid, 3)
    drain(s)
    assert sorted(e.sid for e in of(events, "latent_update")) == ["a", "b", "d"]  # in smaller batches
    (e,), (d,) = of(events, "worker_error"), of(events, "observation_dropped")
    assert e.sid == d.sid == "c" and e.error["code"] == "out_of_memory" and d.sequence_id == 3
    s.backend.fail = None
    see(s, "c", 4)
    drain(s)
    assert of(events, "latent_update")[-1].sid == "c"


def test_a_worker_that_only_fails_gives_up():
    s, events = make()

    def broken(_):
        raise RuntimeError("the GPU is gone")

    s.backend.fail = broken
    for i in range(3):
        see(s, "a", i)
    with pytest.raises(RuntimeError, match="in a row"):
        drain(s)
    assert [e.error["message"] for e in of(events, "worker_error")] == ["the GPU is gone"] * 3
    assert not of(events, "latent_update")


def test_a_long_request_lets_the_stream_through():
    s, events = make()
    see(s, "a", 0)
    drain(s)
    s.predict("a", "long", horizon_frames=2)
    whole, parts = s.backend.request, []

    def request(units):
        r = whole(units)
        parts.append(units[0].id)
        see(s, "a", len(parts))
        r[0].more = len(parts) < 4
        return r

    s.backend.request = request
    s.turn = 0
    drain(s)
    kinds = [b[0].kind for b in s.backend.batches[1:]]
    assert kinds.count("predict") == 4 and "encode" in kinds[1:3] and len(of(events, "prediction")) == 1
    assert of(events, "prediction")[0].sequence_id == 0  # from when it began
    s.predict("a", "long", horizon_frames=2)
    parts.clear()
    s.step(), s.step()
    s.close("a")
    drain(s)
    assert all_free(s)


def test_requests_that_make_no_sense():
    s, events = make()
    with pytest.raises(ValueError, match="nothing has been observed"):
        s.predict("a", horizon_frames=2)
    see(s, "a", 0)
    for bad in ({}, {"horizon_frames": 3}, {"horizon_frames": 0}, {"horizon_frames": True}, {"horizon_frames": 2, "task": "brightness"},
                {"task": "cooking"}, {"actions": [[1]]}, {"horizon_frames": 2, "output": "gold"}, {"horizon_frames": 2, "context_frames": 1}):
        with pytest.raises(ValueError):
            s.predict("a", **bad)
    s.predict("a", "early", task="brightness")  # waits for the frames that are still to be encoded
    s.predict("a", "gone", actions=np.ones((1, 1, 1)), goal_sequence_id=99)
    drain(s)
    assert of(events, "task_result")[0].data["brightness"] == 0
    assert "not in the window" in of(events, "worker_error")[0].error["message"]
    for bad in ({"window_frames": 0}, {"chunk_frames": 3}, {"policy": "hope"}, {"output": "x"}, {"window_frames": 99}, {"colour": 1}, {"task": "x"},
                {"chunk_frames": 8, "window_frames": 4}, {"queue_frames": 1}, {"deadline_ms": -1}, {"horizon_frames": 1}):
        with pytest.raises(ValueError):
            s.open("z", bad)
    assert "z" not in s.sessions
    with pytest.raises(KeyError):
        s.reset("nobody")


def test_options_are_checked():
    for bad in ({"window_frames": 1.5}, {"window_frames": True}, {"queue_frames": "7"}):
        with pytest.raises(ValueError):
            StreamOptions(**bad)


def test_nothing_leaks_whatever_happens():
    rng = random.Random(0)
    s, events = make((), cfg={"num_blocks": 20, "max_sessions": 6}, delay=0.0002)
    worker = threading.Thread(target=s.run)
    worker.start()
    ids, seq, made = [], {}, 0
    for step in range(3000):
        what = rng.random()
        time.sleep(0.0001)
        if (what < 0.03 or not ids) and len(ids) < 6:
            made += 1
            ids.append(f"s{made}")
            seq[ids[-1]] = 0
            s.open(ids[-1], {"policy": rng.choice(("drop-oldest", "drop-newest", "block")), "horizon_frames": rng.choice((0, 2)),
                             "queue_frames": rng.choice((4, 16)), "window_frames": rng.choice((2, 8, 16))})
            continue
        sid = rng.choice(ids)
        if what < 0.75:
            seq[sid] += 1
            see(s, sid, seq[sid], frames=rng.choice((1, 2, 4)), value=1)
        elif what < 0.9:
            try:
                s.predict(sid, horizon_frames=2, deadline_ms=rng.choice((None, 1)))
            except ValueError:
                pass
        elif what < 0.93:
            s.reset(sid)
            seq[sid] = 0
        elif what < 0.96:
            s.interrupt(sid)
        elif what < 0.985:
            s.resume(sid)
        else:
            s.close(sid)
            ids.remove(sid)
    for sid in ids:
        s.close(sid)
    time.sleep(0.05)
    s.stop()
    worker.join()
    assert all_free(s) and not any(b.pins for h in s.cache.held.values() for b in h)
    assert not of(events, "worker_error") and s.stats["frames"] > 100
    last = {}
    for e in of(events, "latent_update"):  # in order, within a generation
        assert e.sequence_id >= last.get((e.sid, e.generation), -1)
        last[e.sid, e.generation] = e.sequence_id
