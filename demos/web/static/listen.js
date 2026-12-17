// Listening: the microphone goes to the server, the streams that come back play
// through a switch. With speakers nothing plays while recording, so the
// microphone never picks up the demo's own sound.

import { mic } from "./mic.js";
import { STREAMS } from "./server.js";

const FADE = 0.01; // time constant of the crossfade, in seconds

export const listening = new EventTarget(); // "micblock" events carry each microphone block
export const take = { state: "idle" }; // "idle" or "recording"

let session, player, out, gains;
let chosen = "noisy";

export async function setupListening(serverSession) {
  session = serverSession;
  const context = mic.context;
  await context.audioWorklet.addModule("worklets.js");

  const capture = new AudioWorkletNode(context, "capture", {
    numberOfOutputs: 0,
    channelCount: 1,
    channelCountMode: "explicit",
    processorOptions: { blockSize: session.blockSize },
  });
  capture.port.onmessage = ({ data }) => {
    listening.dispatchEvent(new MessageEvent("micblock", { data }));
    if (take.state === "recording") session.send(data);
  };
  mic.input.connect(capture);

  player = new AudioWorkletNode(context, "player", {
    numberOfInputs: 0,
    numberOfOutputs: STREAMS.length,
    outputChannelCount: STREAMS.map(() => 1),
  });
  out = context.createGain();
  out.connect(context.destination);
  gains = STREAMS.map((name, i) => {
    const gain = context.createGain();
    gain.gain.value = name === chosen ? 1 : 0;
    player.connect(gain, i).connect(out);
    return gain;
  });
  session.addEventListener("blocks", ({ data }) => player.port.postMessage({ blocks: data }));
  mic.events.addEventListener("change", applyOutputRule);
  applyOutputRule();

  for (const radio of document.querySelectorAll('input[name="stream"]')) {
    radio.checked = radio.value === chosen;
    radio.addEventListener("change", () => choose(radio.value));
  }
  const record = document.getElementById("record");
  record.addEventListener("click", () => {
    setState(take.state === "recording" ? "idle" : "recording");
    record.textContent = take.state === "recording" ? "Stop" : "Record";
  });
  document.getElementById("listen").hidden = false;
}

// Switches what is heard, with a short crossfade so it doesn't click.
export function choose(name) {
  chosen = name;
  const now = mic.context.currentTime;
  STREAMS.forEach((s, i) => gains[i].gain.setTargetAtTime(s === name ? 1 : 0, now, FADE));
}

function applyOutputRule() {
  const silent = take.state === "recording" && mic.output === "speakers";
  out.gain.setTargetAtTime(silent ? 0 : 1, mic.context.currentTime, FADE);
}

export function setState(state) {
  take.state = state;
  applyOutputRule();
  listening.dispatchEvent(new Event("state"));
}
