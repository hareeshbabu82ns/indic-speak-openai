"""Offline checks for live (pseudo-streaming) transcription: windowing, commits, priorities.
No models, no server.

    python test_live_asr.py
"""
import asyncio
import threading
import time

import numpy as np

from live_asr import SR, LiveConfig, LiveSessions, LiveTranscriber
from model_manager import PRIORITY_LIVE, PRIORITY_NORMAL, PriorityExecutor


def speech(seconds, amp=0.2):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds, noise=0.001):
    return (noise * np.random.default_rng(0).standard_normal(int(seconds * SR))).astype(np.float32)


class FakeDecoder:
    """Returns the clip length as its "text", so tests can see which audio was decoded."""

    def __init__(self):
        self.calls = []

    async def __call__(self, wav, final):
        self.calls.append((round(len(wav) / SR, 1), final))
        return {"text": f"{len(wav) / SR:.1f}s", "model": "fake"}


async def stream(lt, wav, chunk_s=0.25):
    events, step = [], int(chunk_s * SR)
    for i in range(0, len(wav), step):
        lt.feed(wav[i:i + step])
        events += await lt.poll()
    return events


def run(coro):
    return asyncio.run(coro)


def check(name, cond, detail=""):
    assert cond, f"{name}: {detail}"
    print(f"ok  {name}")


async def t_silence_only():
    dec = FakeDecoder()
    lt = LiveTranscriber(dec)
    ev = await stream(lt, silence(5))
    ev += await lt.finish()
    check("silence is never decoded", not ev and not dec.calls, f"{ev} {dec.calls}")
    check("silence is not kept", len(lt.buf) <= int(0.6 * SR), len(lt.buf) / SR)


async def t_utterance_then_pause():
    dec = FakeDecoder()
    lt = LiveTranscriber(dec)
    ev = await stream(lt, np.concatenate([silence(0.5), speech(2.5), silence(1.5)]))
    kinds = [e["type"] for e in ev]
    check("partials while speaking", kinds.count("partial") >= 2, kinds)
    finals = [e for e in ev if e["type"] == "final"]
    check("pause commits one final", len(finals) == 1, ev)
    f = finals[0]
    check("final covers the utterance", 2.5 <= f["end"] - f["start"] <= 3.5, f)
    check("final carries decoder fields", f.get("model") == "fake", f)
    check("committed audio is dropped", len(lt.buf) < int(1.5 * SR), len(lt.buf) / SR)
    ev2 = await lt.finish()
    check("finish after a pause adds nothing", not [e for e in ev2 if e["type"] == "final"], ev2)
    check("partial windows stay small", max(c[0] for c in dec.calls) <= 4.0, dec.calls)


async def t_two_utterances():
    dec = FakeDecoder()
    lt = LiveTranscriber(dec)
    wav = np.concatenate([speech(2), silence(1), speech(3), silence(1)])
    ev = await stream(lt, wav)
    ev += await lt.finish()
    finals = [e for e in ev if e["type"] == "final"]
    check("two utterances, two finals", len(finals) == 2, finals)
    check("finals are in order", finals[0]["end"] <= finals[1]["start"] + 0.01, finals)
    check("text joins finals", lt.text() == " ".join(f["text"] for f in finals), lt.text())


async def t_long_monologue():
    dec = FakeDecoder()
    lt = LiveTranscriber(dec, LiveConfig(max_window_s=20.0))
    # 45 s of speech with only short (0.2 s) breaths: no pause long enough to commit.
    parts = []
    for _ in range(15):
        parts += [speech(2.8), silence(0.2)]
    ev = await stream(lt, np.concatenate(parts))
    finals = [e for e in ev if e["type"] == "final"]
    check("long speech is cut into finals", len(finals) >= 2, [f["end"] for f in finals])
    check("no decode longer than the window", max(c[0] for c in dec.calls) <= 20.0, max(dec.calls))
    check("forced cuts land on a breath", all(abs(((f["end"] + 0.1) % 3.0)) < 0.25 or
                                              abs(((f["end"] + 0.1) % 3.0) - 3.0) < 0.25 for f in finals),
          [f["end"] for f in finals])
    ev += await lt.finish()
    total = sum(e["end"] - e["start"] for e in ev if e["type"] == "final")
    check("finals cover all the speech", total >= 44.0, total)


async def t_tail_without_pause():
    dec = FakeDecoder()
    lt = LiveTranscriber(dec)
    await stream(lt, speech(1.6))
    ev = await lt.finish()
    check("stop mid-sentence commits the tail", [e["type"] for e in ev] == ["final"], ev)


async def t_pcm16():
    dec = FakeDecoder()
    lt = LiveTranscriber(dec)
    pcm = (np.concatenate([speech(1.5), silence(1)]) * 32767).astype("<i2").tobytes()
    for i in range(0, len(pcm), 4001):         # odd chunk sizes split samples
        lt.feed_pcm16(pcm[i:i + 4001])
    ev = await lt.poll()
    check("pcm16 input decodes", any(e["type"] == "final" for e in ev), ev)


def t_priority_executor():
    ex = PriorityExecutor()
    gate = threading.Event()
    order = []
    first = ex.submit(gate.wait)                # occupies the worker
    time.sleep(0.05)
    futs = [ex.submit(order.append, "job1", priority=PRIORITY_NORMAL),
            ex.submit(order.append, "job2", priority=PRIORITY_NORMAL),
            ex.submit(order.append, "live", priority=PRIORITY_LIVE)]
    gate.set()
    for f in [first] + futs:
        f.result(timeout=2)
    check("live work jumps the queue, FIFO otherwise", order == ["live", "job1", "job2"], order)
    err = ex.submit(lambda: 1 / 0)
    try:
        err.result(timeout=2)
        raised = False
    except ZeroDivisionError:
        raised = True
    check("executor passes exceptions back", raised)
    ex.shutdown(wait=True)


async def t_sessions():
    s = LiveSessions(max_sessions=1)
    check("idle when nothing is open", await s.wait_idle(0.01))
    check("opens one", s.try_open())
    check("refuses past the limit", not s.try_open())
    check("waits at most the timeout", not await s.wait_idle(0.05))
    asyncio.get_running_loop().call_later(0.05, s.close)
    check("wakes when the session closes", await s.wait_idle(1.0))


async def t_jobs_give_way():
    from asr_service import TranscriptionJobs
    s = LiveSessions()
    started = []

    async def runner(content, filename, params):
        started.append(time.monotonic())
        return {"text": "x"}

    jobs = TranscriptionJobs(runner, live=s, live_hold_s=0.3)
    s.try_open()
    t0 = time.monotonic()
    jobs.submit(b"a", None, {})
    await asyncio.sleep(0.1)
    check("job waits while a live session is open", not started)
    await asyncio.sleep(0.4)
    check("but not longer than the hold", started and 0.25 <= started[0] - t0 <= 0.5, started)
    s.close()
    jobs.submit(b"b", None, {})
    await asyncio.sleep(0.05)
    check("no wait without live sessions", len(started) == 2)


run(t_silence_only())
run(t_utterance_then_pause())
run(t_two_utterances())
run(t_long_monologue())
run(t_tail_without_pause())
run(t_pcm16())
t_priority_executor()
run(t_sessions())
run(t_jobs_give_way())
print("all live transcription checks passed")
