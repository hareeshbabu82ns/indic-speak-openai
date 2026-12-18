"""Stream an audio file to the live transcription WebSocket at real-time speed and print
what comes back, with the time since the stream started.

    python live_client.py clip.wav [--url ws://localhost:8100] [--language te] [--speed 1]
"""
import argparse
import asyncio
import json
import ssl
import time

import websockets

from audio_utils import ASR_SR, decode_audio, float_to_pcm16


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--url", default="ws://localhost:8100/v1/audio/transcriptions/stream",
                    help="WebSocket URL (a bare ws://host:port gets the default path)")
    ap.add_argument("--language", default="auto")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--speed", type=float, default=1.0, help="2 sends twice as fast as real time")
    ap.add_argument("--chunk-ms", type=int, default=100)
    ap.add_argument("--insecure", action="store_true", help="accept any TLS certificate (wss://)")
    args = ap.parse_args()

    url = args.url if "/v1/" in args.url or "/api/" in args.url else args.url.rstrip("/") + "/v1/audio/transcriptions/stream"
    sep = "&" if "?" in url else "?"
    url += f"{sep}language={args.language}&model={args.model}&format=pcm16&sample_rate={ASR_SR}"
    pcm = float_to_pcm16(decode_audio(open(args.file, "rb").read(), ASR_SR))
    ctx = None
    if url.startswith("wss://") and args.insecure:
        ctx = ssl.create_default_context()
        ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE

    async with websockets.connect(url, ssl=ctx, max_size=None) as ws:
        t0 = time.monotonic()
        step = int(ASR_SR * args.chunk_ms / 1000) * 2

        async def send():
            for i in range(0, len(pcm), step):
                await ws.send(pcm[i:i + step])
                await asyncio.sleep(args.chunk_ms / 1000 / args.speed)
            await ws.send(json.dumps({"type": "stop"}))
            print(f"[{time.monotonic() - t0:6.2f}s] -> stop ({len(pcm) / 2 / ASR_SR:.1f} s of audio sent)")

        sender = asyncio.create_task(send())
        async for raw in ws:
            ev = json.loads(raw)
            sent = min(len(pcm), int((time.monotonic() - t0) * args.speed * ASR_SR) * 2) / 2 / ASR_SR
            extra = {k: v for k, v in ev.items() if k not in ("type", "text")}
            print(f"[{time.monotonic() - t0:6.2f}s audio {sent:5.1f}s] {ev['type']:7} {ev.get('text', '')!r} {extra or ''}")
            if ev["type"] in ("done", "error"):
                break
        sender.cancel()


if __name__ == "__main__":
    asyncio.run(main())
