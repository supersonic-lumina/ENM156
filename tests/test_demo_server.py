"""
Checks demos/web/server.py with a stand-in session that has #114's interface,
without a browser:
  - the checkpoint list: each checkpoint's settings and info, its test scores
    or none, why it can't run live; other files left out
  - a client sends blocks of any length and gets each back with its streams
    lined up and as long as it, in order, with the session's stats
  - without added noise there is no voice and no noise stream
  - blocks queue behind a slow model and all come back; another page is
    answered meanwhile
  - a preview of a mix, a new mix while running, and errors for a block before
    start, an unknown checkpoint and a wrong sample rate
  - the page is served from static/, and the server listens on 127.0.0.1 unless told otherwise

  .venv/bin/python tests/test_demo_server.py
"""
import asyncio
import copy
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demos" / "web"))
import server  # noqa: E402
from denoiser.config import load_config, merge  # noqa: E402
from denoiser.model import make_model, save_checkpoint  # noqa: E402

SMALL = {"stft": {"n_fft": 128, "hop": 64, "long_factor": 0, "causal": True},
         "model": {"type": "mlp", "hidden": [16], "output": "mask", "filterbank": ""}}
LATENCY = 100  # samples the stand-in session delays everything by
failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


class StandInNoise:
    """NoiseMix.from_link(link, sample_rate): a constant level read from the link."""

    def __init__(self, link: str, sample_rate: int) -> None:
        self.level = float(link.split("=")[1])

    def read(self, n: int) -> np.ndarray:
        return np.full(n, self.level, dtype=np.float32)


class StandInSession:
    """#114's Session: voice is the mic, noise comes from the mix, model A
    halves the noisy sound and B negates it; all delayed by LATENCY."""
    slow_seconds = 0.0

    def __init__(self, models: list[Path], sample_rate: int, noise: Any) -> None:
        self.models = models
        self.noise = noise
        self.history = torch.zeros(LATENCY)
        self.frames = 0

    def set_noise(self, noise: Any) -> None:
        self.noise = noise

    def process(self, block: torch.Tensor) -> dict[str, Any]:
        time.sleep(self.slow_seconds)
        delayed = torch.cat([self.history, block])
        voice, self.history = delayed[:len(block)], delayed[len(block):]
        noise = torch.zeros(len(block)) if self.noise is None else torch.from_numpy(self.noise.read(len(block)))
        noisy = voice + noise
        self.frames += 1
        return {"voice": None if self.noise is None else voice, "noise": None if self.noise is None else noise,
                "noisy": noisy, "models": [noisy / 2, -noisy],
                "stats": {"frames": self.frames, "pj": [1.5, 2.5], "snr": None}}


def write_checkpoints(folder: Path) -> None:
    cfg = merge(copy.deepcopy(load_config()), copy.deepcopy(SMALL))
    model = make_model(cfg)
    save_checkpoint(model, cfg, folder / "plain.pt", epoch=3)
    (folder / "scored").mkdir()
    save_checkpoint(model, cfg, folder / "scored" / "best.pt", epoch=5, test={"PESQ": 2.5, "split": "test"})
    cfg["stft"]["causal"] = False
    save_checkpoint(model, cfg, folder / "centred.pt", epoch=1)
    (folder / "broken.pt").write_bytes(b"not a checkpoint")
    torch.save({"weights": torch.zeros(2)}, folder / "bare.pt")


async def receive_json(ws: Any) -> dict[str, Any]:
    return json.loads((await ws.receive(timeout=10)).data)


async def receive_block(ws: Any) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    header = await receive_json(ws)
    data = np.frombuffer((await ws.receive(timeout=10)).data, dtype="<f4")
    n = header["samples"]
    return header, {name: data[i * n:(i + 1) * n] for i, name in enumerate(header["streams"])}


async def check_checkpoint_list(client: TestClient) -> None:
    ws = await client.ws_connect("/ws")
    hello = await receive_json(ws)
    models = {entry["name"]: entry for entry in hello["models"]}
    check(sorted(models) == ["centred.pt", "plain.pt", "scored/best.pt"],
          f"the list has the checkpoints and leaves out other files: {sorted(models)}")
    check(models["plain.pt"]["config"]["model"]["hidden"] == [16] and models["plain.pt"]["info"] == {"epoch": 3},
          "each checkpoint comes with its stored settings and info")
    check(models["scored/best.pt"]["test"] == {"PESQ": 2.5, "split": "test"} and models["plain.pt"]["test"] is None,
          "test scores are shown where the checkpoint has them, none otherwise")
    check(models["plain.pt"]["live"] is None and "causal" in (models["centred.pt"]["live"] or ""),
          "a checkpoint that can't run live says why")
    check(hello["sources"] == [{"name": "hum", "levels": [0, 100]}], "the noise sources come with the list")
    await ws.close()


async def check_blocks(client: TestClient) -> None:
    ws = await client.ws_connect("/ws")
    await receive_json(ws)
    await ws.send_json({"type": "start", "models": ["plain.pt", "scored/best.pt"], "sample_rate": 48000,
                        "noise": "hum=0.25"})
    started = await receive_json(ws)
    check(started == {"type": "started", "models": ["plain.pt", "scored/best.pt"]}, f"start answers: {started}")
    mic = torch.linspace(-1, 1, 1000)
    sizes = [300, 1, 450, 249]
    for block in mic.split(sizes):
        await ws.send_bytes(block.numpy().astype("<f4").tobytes())
    got = [await receive_block(ws) for _ in sizes]
    headers = [header for header, _ in got]
    check([h["index"] for h in headers] == [0, 1, 2, 3] and [h["samples"] for h in headers] == sizes,
          "each block comes back once, in order, as long as it was sent")
    check(all(h["streams"] == ["voice", "noise", "noisy", "A", "B"] for h in headers),
          "the streams are voice, noise, noisy and the models in the order of start")
    joined = {name: np.concatenate([streams[name] for _, streams in got]) for name in headers[0]["streams"]}
    expected_voice = np.concatenate([np.zeros(LATENCY), mic.numpy()[:-LATENCY]])
    check(np.allclose(joined["voice"], expected_voice) and np.allclose(joined["noise"], 0.25)
          and np.allclose(joined["A"], joined["noisy"] / 2) and np.allclose(joined["B"], -joined["noisy"]),
          "the streams arrive as the session lined them up")
    check([h["stats"]["frames"] for h in headers] == [1, 2, 3, 4] and headers[0]["stats"]["pj"] == [1.5, 2.5],
          "each block carries the session's stats as they are")

    await ws.send_json({"type": "noise", "noise": "hum=0.5"})
    await ws.send_bytes(np.zeros(10, dtype="<f4").tobytes())
    _, streams = await receive_block(ws)
    check(np.allclose(streams["noise"], 0.5), "a new mix applies to the blocks after it")

    await ws.send_json({"type": "start", "models": ["plain.pt", "plain.pt"], "sample_rate": 44100, "noise": None})
    await receive_json(ws)
    await ws.send_bytes(np.ones(64, dtype="<f4").tobytes())
    header, _ = await receive_block(ws)
    check(header["streams"] == ["noisy", "A", "B"] and header["index"] == 0,
          "without added noise there is no voice and no noise, and a new start counts from 0")

    await ws.send_json({"type": "preview", "noise": "hum=0.125", "sample_rate": 16000, "seconds": 2})
    preview = await receive_json(ws)
    audio = np.frombuffer((await ws.receive(timeout=10)).data, dtype="<f4")
    check(preview == {"type": "preview", "samples": 32000} and len(audio) == 32000 and np.allclose(audio, 0.125),
          "a preview gives the seconds of the mix asked for")
    await ws.close()


async def check_errors(client: TestClient) -> None:
    ws = await client.ws_connect("/ws")
    await receive_json(ws)
    await ws.send_bytes(np.zeros(10, dtype="<f4").tobytes())
    early = await receive_json(ws)
    await ws.send_json({"type": "start", "models": ["plain.pt", "../plain.pt"], "sample_rate": 48000, "noise": None})
    unknown = await receive_json(ws)
    await ws.send_json({"type": "start", "models": ["plain.pt", "plain.pt"], "sample_rate": 0, "noise": None})
    rate = await receive_json(ws)
    check(early["type"] == "error" and "start" in early["message"], f"a block before start is an error: {early}")
    check(unknown["type"] == "error" and "../plain.pt" in unknown["message"],
          f"a checkpoint that isn't in the list is refused: {unknown}")
    check(rate["type"] == "error" and "sample rate" in rate["message"], f"a wrong sample rate is refused: {rate}")
    await ws.send_json({"type": "start", "models": ["plain.pt", "plain.pt"], "sample_rate": 48000, "noise": None})
    check((await receive_json(ws))["type"] == "started", "the connection goes on after an error")
    await ws.close()


async def check_queue(client: TestClient) -> None:
    ws = await client.ws_connect("/ws")
    await receive_json(ws)
    await ws.send_json({"type": "start", "models": ["plain.pt", "plain.pt"], "sample_rate": 48000, "noise": None})
    await receive_json(ws)
    StandInSession.slow_seconds = 0.05
    for _ in range(10):
        await ws.send_bytes(np.ones(100, dtype="<f4").tobytes())
    started = time.monotonic()
    other = await client.ws_connect("/ws")
    hello = await receive_json(other)
    answered = time.monotonic() - started
    check(hello["type"] == "hello" and answered < 0.25,
          f"another page is answered while a slow model runs ({answered:.2f} s)")
    got = [await receive_block(ws) for _ in range(10)]
    StandInSession.slow_seconds = 0.0
    check([h["index"] for h, _ in got] == list(range(10)), "no block is dropped when the model falls behind")
    check(got[0][0]["queued"] > 0 and got[-1][0]["queued"] == 0, "each block says how many still wait")
    await other.close()
    await ws.close()


async def check_server(models: Path, static: Path) -> None:
    server.STATIC = static
    app = server.make_app(models, StandInSession, StandInNoise, [{"name": "hum", "levels": [0, 100]}])
    async with TestClient(TestServer(app)) as client:
        page = await client.get("/")
        check(page.status == 200 and "demo page" in await page.text(), "the page is served at /")
        script = await client.get("/app.js")
        check(script.status == 200, "the page's other files are served too")
        await check_checkpoint_list(client)
        await check_blocks(client)
        await check_errors(client)
        await check_queue(client)


def check_arguments() -> None:
    args = server.parse_args(["--models", "runs"])
    check(args.host == "127.0.0.1" and args.port == 8000, "it listens on 127.0.0.1:8000 by default")
    check(server.parse_args(["--host", "0.0.0.0"]).host == "0.0.0.0", "--host changes where it listens")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        models, static = Path(tmp) / "models", Path(tmp) / "static"
        models.mkdir()
        static.mkdir()
        (static / "index.html").write_text("<p>demo page</p>")
        (static / "app.js").write_text("")
        write_checkpoints(models)
        asyncio.run(check_server(models, static))
    check_arguments()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
