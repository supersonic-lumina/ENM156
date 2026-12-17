// The chosen microphone and the AudioContext, shared with the rest of the page.
//
// Other modules connect to `mic.input`, a GainNode that stays the same when the
// microphone changes, and listen for "change" events on `mic.events`.

const PROCESSING = ["echoCancellation", "noiseSuppression", "autoGainControl"];

export const mic = {
  context: null, // AudioContext, created on the first user click
  input: null, // GainNode carrying the chosen microphone
  stream: null, // MediaStream of the chosen microphone
  track: null, // its audio track
  output: "speakers", // "headphones" or "speakers"
  events: new EventTarget(),
};

let source = null;

// Why the microphone can't be used here, or null if it can.
export function unsupportedReason() {
  if (!window.isSecureContext) {
    return "The browser only allows the microphone on https or on localhost. Open the page as http://localhost.";
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    return "This browser has no microphone access (getUserMedia).";
  }
  return null;
}

// Opens a microphone, by device id or the browser's default, and makes it the chosen one.
export async function openMic(deviceId) {
  const audio = Object.fromEntries(PROCESSING.map((name) => [name, false]));
  if (deviceId) audio.deviceId = { exact: deviceId };
  const stream = await navigator.mediaDevices.getUserMedia({ audio });

  if (!mic.context) {
    mic.context = new AudioContext();
    mic.input = mic.context.createGain();
  }
  await mic.context.resume();

  source?.disconnect();
  mic.stream?.getTracks().forEach((t) => t.stop());
  mic.stream = stream;
  mic.track = stream.getAudioTracks()[0];
  source = mic.context.createMediaStreamSource(stream);
  source.connect(mic.input);
  mic.events.dispatchEvent(new Event("change"));
}

// Audio inputs, as {deviceId, label}. Labels are only known after permission.
export async function listMics() {
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices
    .filter((d) => d.kind === "audioinput")
    .map((d, i) => ({ deviceId: d.deviceId, label: d.label || `Microphone ${i + 1}` }));
}

// For each kind of processing: true (on), false (off) or undefined (not reported).
export function processingSettings() {
  const settings = mic.track?.getSettings() ?? {};
  return Object.fromEntries(PROCESSING.map((name) => [name, settings[name]]));
}

export function setOutput(output) {
  mic.output = output;
  mic.events.dispatchEvent(new Event("change"));
}
