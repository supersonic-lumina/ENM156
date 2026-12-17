// Talks to the demo server (#116, messages in demos/web/README.md). Only this
// module knows the message format.
//
// Without the server (any other web server, or ?stand-in in the address) a
// stand-in runs in the page instead: every stream is the microphone block as
// it came in, and the noise preview is white noise at the mix's level.

import { mixDbfs, parseLink } from "./mixlink.js";

export const STREAMS = ["voice", "noise", "noisy", "a", "b"];
const SERVER_STREAMS = { voice: "voice", noise: "noise", noisy: "noisy", A: "a", B: "b" };
const CONNECT_SECONDS = 3;

// A checkpoint the server offers, as the page shows it:
//   { name: "runs/snn/best.pt", type: "snn", hidden: [256, 256], sampleRate: 16000,
//     scores: { PESQ: 2.31, STOI: 0.89 }, live: null }
// name is its path, starting with its --models folder. type is the
// checkpoint's model.type, hidden its layer sizes. scores holds #110's test
// scores, or null. live says why it can't run live, or is null.
function pageModel({ name, config, test, live }) {
  const type = config.model?.type ?? "?";
  const hidden =
    type === "snn" ? config.snn?.hidden
    : type === "tcn" ? (config.tcn?.dilations ?? []).map(() => config.tcn.channels)
    : config.model?.hidden;
  return { name, type, hidden: hidden ?? [], sampleRate: config.data?.sample_rate ?? null, scores: test, live };
}

const STAND_IN_MODELS = [
  { name: "stand-in/snn.pt", type: "snn", hidden: [256, 256], sampleRate: 16000, scores: null, live: null },
  { name: "stand-in/mlp.pt", type: "mlp", hidden: [512, 512], sampleRate: 16000, scores: null, live: null },
];

// What both kinds of session share. Events: "blocks" (one Float32Array per
// stream, in STREAMS order) and "error" (a message for the page to show).
class BaseSession extends EventTarget {
  constructor(sampleRate) {
    super();
    this.sampleRate = sampleRate;
    this.blockSize = 2048;
    this.pending = 0; // blocks sent that haven't come back
    this.link = "";
  }

  // Which checkpoints run as models A and B, by name, from the next start().
  chooseModels(a, b) {
    this.chosen = { a, b };
  }

  receive(blocks) {
    this.pending = Math.max(0, this.pending - 1);
    this.dispatchEvent(new MessageEvent("blocks", { data: blocks }));
    if (this.pending === 0) this.dispatchEvent(new Event("idle"));
  }

  // Resolves once every block sent has come back.
  finish() {
    if (this.pending === 0) return Promise.resolve();
    return new Promise((resolve) => this.addEventListener("idle", resolve, { once: true }));
  }
}

class StandInSession extends BaseSession {
  constructor(sampleRate) {
    super(sampleRate);
    this.standIn = true;
    this.models = STAND_IN_MODELS;
    this.sources = null; // mixlink.js's own list
  }

  start() {}

  // Noise settings as in the link, or "" for none.
  setNoise(link) {
    this.link = link;
  }

  send(block) {
    this.pending++;
    setTimeout(() => this.receive(STREAMS.map(() => block)), 0);
  }

  // A few seconds of the noise mix on its own, at this.sampleRate.
  async preview(link) {
    const samples = new Float32Array(4 * this.sampleRate);
    const scale = Math.sqrt(3) * 10 ** (mixDbfs(parseLink(link).levels) / 20); // uniform noise in [-1, 1] has an RMS of 1/sqrt(3)
    for (let i = 0; i < samples.length; i++) samples[i] = (2 * Math.random() - 1) * scale;
    return samples;
  }
}

class ServerSession extends BaseSession {
  constructor(sampleRate, socket, hello) {
    super(sampleRate);
    this.standIn = false;
    this.started = false;
    this.socket = socket;
    this.models = hello.models.map(pageModel);
    this.sources = Object.fromEntries(Object.entries(hello.sources).map(([name, [, highest]]) => [name, highest]));
    this.header = null; // the text message that the next binary one belongs to
    this.previews = []; // resolve functions of the previews asked for, oldest first
    socket.onmessage = ({ data }) => (typeof data === "string" ? this.text(JSON.parse(data)) : this.binary(data));
    socket.onclose = () => this.fail("The connection to the server closed. Reload the page.");
  }

  json(message) {
    this.socket.send(JSON.stringify(message));
  }

  // A new session on the server, with the chosen models and the current
  // noise. The server handles messages in order, so blocks can follow at once.
  start() {
    this.json({ type: "start", models: [this.chosen?.a, this.chosen?.b], sample_rate: this.sampleRate, noise: this.link });
    this.started = true;
  }

  setNoise(link) {
    this.link = link;
    if (this.started) this.json({ type: "noise", noise: link });
  }

  send(block) {
    this.pending++;
    this.socket.send(block);
  }

  // A few seconds of the mix, or null if the server refused.
  preview(link) {
    this.json({ type: "preview", noise: link, sample_rate: this.sampleRate, seconds: 4 });
    return new Promise((resolve) => this.previews.push(resolve));
  }

  text(message) {
    if (message.type === "error") this.fail(message.message);
    if (message.type === "block" || message.type === "preview") this.header = message;
  }

  // An error can't be traced to the message that caused it, so the take stops
  // waiting for blocks and every preview asked for gives up.
  fail(text) {
    this.dispatchEvent(new MessageEvent("error", { data: text }));
    this.previews.splice(0).forEach((resolve) => resolve(null));
    this.pending = 0;
    this.dispatchEvent(new Event("idle"));
  }

  binary(data) {
    const header = this.header;
    this.header = null;
    const samples = new Float32Array(data);
    if (header?.type === "preview") {
      this.previews.shift()?.(samples);
    } else if (header?.type === "block") {
      // Without added noise there is no voice or noise stream: silence stands in.
      const n = header.samples;
      const byName = Object.fromEntries(
        header.streams.map((name, i) => [SERVER_STREAMS[name], samples.slice(i * n, (i + 1) * n)]),
      );
      this.receive(STREAMS.map((name) => byName[name] ?? new Float32Array(n)));
    }
  }
}

// The server's session, or the stand-in when there's no server to connect to.
export async function connect(sampleRate) {
  if (new URLSearchParams(location.search).has("stand-in")) return new StandInSession(sampleRate);
  const url = new URL("ws", location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  const opened = await new Promise((resolve) => {
    const socket = new WebSocket(url);
    socket.binaryType = "arraybuffer";
    const timer = setTimeout(() => socket.close(), CONNECT_SECONDS * 1000);
    socket.onmessage = ({ data }) => {
      clearTimeout(timer);
      resolve({ socket, hello: JSON.parse(data) });
    };
    socket.onerror = socket.onclose = () => {
      clearTimeout(timer);
      resolve(null);
    };
  });
  if (opened?.hello.type !== "hello") return new StandInSession(sampleRate);
  opened.socket.onerror = null;
  return new ServerSession(sampleRate, opened.socket, opened.hello);
}
