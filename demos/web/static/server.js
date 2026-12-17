// Talks to the demo server (#116). Only this module knows the message format.
//
// For now it is a stand-in that runs in the page: every stream is the
// microphone block as it came in, and the noise preview is white noise at the
// mix's level.

import { mixDbfs, parseLink } from "./mixlink.js";

export const STREAMS = ["voice", "noise", "noisy", "a", "b"];

export class Session extends EventTarget {
  constructor(sampleRate) {
    super();
    this.sampleRate = sampleRate;
    this.blockSize = 2048;
    this.pending = 0; // blocks sent that haven't come back
  }

  // Noise settings as in the link, or "" for none.
  setNoise(link) {
    this.link = link;
  }

  // Sends a microphone block. A "blocks" event later carries one block per stream, in STREAMS order.
  send(block) {
    this.pending++;
    setTimeout(() => this.receive(STREAMS.map(() => block)), 0);
  }

  receive(blocks) {
    this.pending--;
    this.dispatchEvent(new MessageEvent("blocks", { data: blocks }));
    if (this.pending === 0) this.dispatchEvent(new Event("idle"));
  }

  // Resolves once every block sent has come back.
  finish() {
    if (this.pending === 0) return Promise.resolve();
    return new Promise((resolve) => this.addEventListener("idle", resolve, { once: true }));
  }

  // A few seconds of the noise mix on its own, at this.sampleRate.
  async preview(link) {
    const samples = new Float32Array(4 * this.sampleRate);
    const scale = Math.sqrt(3) * 10 ** (mixDbfs(parseLink(link).levels) / 20); // uniform noise in [-1, 1] has an RMS of 1/sqrt(3)
    for (let i = 0; i < samples.length; i++) samples[i] = (2 * Math.random() - 1) * scale;
    return samples;
  }
}

export async function connect(sampleRate) {
  return new Session(sampleRate);
}
