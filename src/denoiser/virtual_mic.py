"""
A microphone other programs can pick, fed with the denoised sound (live_demo.py).

Only PipeWire (most current Linux desktops) can make one without installing a driver:
pw-loopback creates a sink and a source that plays what the sink gets, and pw-cat plays
our blocks into that sink. Both run as child processes, so the microphone is gone when
they are stopped. On other systems live_demo.py sends the sound to a virtual cable the
user has installed (--send-to), which needs nothing from this file.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

import torch

NODE_NAME = "enm156_denoised"
DESCRIPTION = "Denoised microphone"
TOOLS = ("pw-loopback", "pw-cat", "pw-dump", "pw-metadata")
DEFAULT_SOURCE_KEY = "default.configured.audio.source"
SETTLE_SECONDS = 0.6  # for PipeWire's session manager to move streams after the default changed
Run = Callable[..., subprocess.CompletedProcess]
Popen = Callable[..., subprocess.Popen]


def unavailable() -> str | None:
    """Why this system can't make a virtual microphone, or None if it can."""
    missing = [tool for tool in TOOLS if shutil.which(tool) is None]
    if missing:
        return f"it needs PipeWire's tools ({', '.join(missing)} not found)"
    return None


def _nodes(graph: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in graph if str(item.get("type", "")).endswith("Node")]


def _props(item: dict[str, Any]) -> dict[str, Any]:
    return item.get("info", {}).get("props", {})


def _default_settings(graph: list[dict[str, Any]]) -> dict[str, Any]:
    """The entries of PipeWire's "default" metadata that belong to no single node, by key."""
    return {entry["key"]: entry.get("value") for item in graph
            if item.get("props", {}).get("metadata.name") == "default"
            for entry in item.get("metadata", []) if entry.get("subject", 0) == 0}


def _has_target(graph: list[dict[str, Any]], node: int) -> bool:
    """Whether something already decides where this stream connects (a session tool, the user)."""
    return any(entry.get("subject") == node and entry.get("key") in ("target.object", "target.node")
               for item in graph if item.get("props", {}).get("metadata.name") == "default"
               for entry in item.get("metadata", []))


def _own_captures(graph: list[dict[str, Any]]) -> list[int]:
    """The ids of this process's own capture streams."""
    clients = {str(item["id"]) for item in graph if str(item.get("type", "")).endswith("Client")
               and str(_props(item).get("application.process.id")) == str(os.getpid())}
    return [node["id"] for node in _nodes(graph)
            if str(_props(node).get("media.class", "")).startswith("Stream/Input/Audio")
            and str(_props(node).get("client.id")) in clients]


def feedback_through(graph: list[dict[str, Any]]) -> str | None:
    """Who feeds our microphone's sound back into this process's own capture, or None.
    That is this process itself, if its capture is connected to our microphone, or a program
    in between (an effects program, say): one that both gets our microphone's sound and
    owns the source our capture is connected to. Returns its name."""
    nodes = {node["id"]: node for node in _nodes(graph)}
    links = [(item["info"]["output-node-id"], item["info"]["input-node-id"])
             for item in graph if str(item.get("type", "")).endswith("Link")]
    ours = {node_id for node_id, node in nodes.items() if _props(node).get("node.name") == NODE_NAME}
    heard_by = {listener for source, listener in links if source in ours}
    captures = set(_own_captures(graph))
    if heard_by & captures:
        return "this script itself"
    our_sources = {source for source, listener in links if listener in captures}
    owners = {str(_props(nodes[source]).get("client.id")) for source in our_sources if source in nodes}
    clients = {str(item["id"]): _props(item) for item in graph if str(item.get("type", "")).endswith("Client")}
    for listener in heard_by:
        owner = str(_props(nodes.get(listener, {})).get("client.id"))
        if owner in owners:
            return str(clients.get(owner, {}).get("application.name") or "another program")
    return None


class VirtualMicrophone:
    """The microphone "Denoised microphone", for as long as it is started."""

    def __init__(self, sample_rate: int, run: Run = subprocess.run, popen: Popen = subprocess.Popen) -> None:
        self.sample_rate = sample_rate
        self.run, self.popen = run, popen
        self.loopback: subprocess.Popen | None = None
        self.player: subprocess.Popen | None = None
        self.active = False
        self.previous_default: str | None = None  # the default microphone's setting before ours, as JSON
        self.is_default = False
        self.pinned: list[int] = []  # our own capture streams that were told to stay on the real microphone

    def _dump(self) -> list[dict[str, Any]]:
        return json.loads(self.run(["pw-dump"], capture_output=True, text=True, timeout=10, check=True).stdout)

    def _exists(self) -> bool:
        names = [node.get("info", {}).get("props", {}).get("node.name") for node in self._dump()]
        return f"{NODE_NAME}_sink" in names and NODE_NAME in names

    def start(self, wait_seconds: float = 3.0) -> None:
        """Creates the microphone and starts playing into it. Raises RuntimeError if it doesn't appear."""
        sink = f'media.class=Audio/Sink node.name={NODE_NAME}_sink node.description="{DESCRIPTION} (input)"'
        source = f'media.class=Audio/Source node.name={NODE_NAME} node.description="{DESCRIPTION}"'
        self.loopback = self.popen(
            ["pw-loopback", "--name", NODE_NAME, "--channels", "1", "--channel-map", "[ MONO ]",
             "--capture-props", sink, "--playback-props", source],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + wait_seconds
        while not self._exists():
            if time.monotonic() > deadline or self.loopback.poll() is not None:
                self.stop()
                raise RuntimeError("PipeWire didn't create the virtual microphone")
            time.sleep(0.1)
        self.player = self.popen(
            ["pw-cat", "--playback", "--raw", "--target", f"{NODE_NAME}_sink", "--rate", str(self.sample_rate),
             "--channels", "1", "--format", "f32", "--latency", "20ms", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, bufsize=0)
        self.active = True

    def write(self, block: torch.Tensor) -> None:
        """Plays a block into the microphone; if the player has gone, the microphone is stopped."""
        if not self.active or self.player is None or self.player.stdin is None:
            return
        try:
            self.player.stdin.write(block.clamp(-1, 1).numpy().astype("<f4").tobytes())
        except (BrokenPipeError, OSError):
            self.stop()

    def _metadata(self, *args: str) -> None:
        self.run(["pw-metadata", "-n", "default", *args], capture_output=True, timeout=10, check=True)

    def set_default(self, on: bool, settle_seconds: float = SETTLE_SECONDS) -> None:
        """Makes it the system's default microphone, or puts the one from before back.
        Raises RuntimeError, with the default left as it was, if that would feed the
        microphone its own sound (see feedback_through)."""
        if on == self.is_default or (on and not self.active):
            return
        if not on:
            self._restore_default()
            return
        graph = self._dump()
        settings = _default_settings(graph)
        configured = settings.get(DEFAULT_SOURCE_KEY)
        self.previous_default = json.dumps(configured) if configured is not None else None
        real = settings.get("default.audio.source", {}).get("name")
        # Our own capture follows the default microphone unless it is told to stay where it is
        self.pinned = [node for node in _own_captures(graph) if real and not _has_target(graph, node)]
        for node in self.pinned:
            self._metadata(str(node), "target.object", real)
        self._metadata("0", DEFAULT_SOURCE_KEY, json.dumps({"name": NODE_NAME}))
        self.is_default = True
        time.sleep(settle_seconds)
        culprit = feedback_through(self._dump())
        if culprit is not None:
            self._restore_default()
            raise RuntimeError(f"{culprit} follows the default microphone, so the sound would loop: "
                               f"choose \"{DESCRIPTION}\" in the other program instead")

    def _restore_default(self) -> None:
        if self.previous_default is not None:
            self._metadata("0", DEFAULT_SOURCE_KEY, self.previous_default)
        else:  # there was no setting: remove ours, so the system chooses again
            self._metadata("-d", "0", DEFAULT_SOURCE_KEY)
        for node in self.pinned:
            self._metadata("-d", str(node), "target.object")
        self.pinned = []
        self.is_default = False

    def stop(self) -> None:
        """Puts the default microphone back and removes ours. Safe to call twice."""
        self.active = False
        if self.is_default:
            try:
                self._restore_default()
            except (subprocess.SubprocessError, OSError) as error:
                # stopping goes on, so the microphone is still removed, but the listener has to know
                print(f"Couldn't put the default microphone back ({error}); "
                      "choose it again in the sound settings.", file=sys.stderr)
                self.is_default = False
        for process in (self.player, self.loopback):
            if process is None or process.poll() is not None:
                continue
            if process.stdin is not None:
                process.stdin.close()
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
        self.player = self.loopback = None
