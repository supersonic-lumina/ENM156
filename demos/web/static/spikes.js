// The SNN's spikes: a raster of which neurons spiked in each frame (one pixel
// column per frame, layers stacked), and spikes per second.

import { colour, theme } from "./theme.js";

class Raster {
  constructor(slot, session) {
    this.slot = slot;
    this.session = session;
    this.box = document.getElementById(`spikes-${slot}`);
    this.canvas = document.getElementById(`raster-${slot}`);
    this.context = this.canvas.getContext("2d");
    this.reset();
  }

  reset() {
    this.columns = []; // per frame, the pixel rows of its spikes
    this.draw();
    this.recent = []; // [spikes, seconds] of the frames in the last second
    this.total = 0;
    this.show();
  }

  add({ frames, frameSeconds }) {
    if (!frames.length) return;
    const snn = frames[0].spikes !== null;
    this.box.hidden = !snn;
    if (!snn) return;
    this.canvas.hidden = !frames[0].spiked; // the session may give only the counts
    const name = this.session.chosen?.[this.slot];
    const hidden = this.session.models.find((m) => m.name === name)?.hidden ?? frames[0].spikes.map(() => 1);
    const neurons = hidden.reduce((a, b) => a + b, 0);
    const { width, height } = this.canvas;
    for (const { spikes, spiked } of frames) {
      const count = spikes.reduce((sum, n) => sum + n, 0);
      this.total += count;
      this.recent.push([count, frameSeconds]);
      if (!spiked) continue;
      const rows = [];
      let offset = 0;
      spiked.forEach((layer, l) => {
        for (const i of layer) rows.push(Math.floor(((offset + i) / neurons) * height));
        offset += hidden[l];
      });
      this.columns.push(rows);
      if (this.columns.length > width) this.columns.shift();
    }
    let seconds = this.recent.reduce((sum, [, s]) => sum + s, 0);
    while (seconds > 1) seconds -= this.recent.shift()[1];
    this.draw();
    this.show();
  }

  draw() {
    const { width, height } = this.canvas;
    this.context.fillStyle = colour("bg");
    this.context.fillRect(0, 0, width, height);
    this.context.fillStyle = colour(`model-${this.slot}`);
    const left = width - this.columns.length;
    this.columns.forEach((rows, c) => rows.forEach((y) => this.context.fillRect(left + c, y, 1, 1)));
  }

  show() {
    const seconds = this.recent.reduce((sum, [, s]) => sum + s, 0);
    const count = this.recent.reduce((sum, [c]) => sum + c, 0);
    const rate = seconds ? Math.round(count / seconds) : 0;
    document.getElementById(`spike-rate-${this.slot}`).textContent =
      `${rate.toLocaleString("en")} spikes/s, ${this.total.toLocaleString("en")} in this take`;
  }
}

export function setupSpikes(session, onReset) {
  const rasters = ["a", "b"].map((slot) => new Raster(slot, session));
  session.addEventListener("stats", ({ data }) => rasters.forEach((r) => r.add(data.models[r.slot])));
  onReset(() => rasters.forEach((r) => r.reset()));
  theme.addEventListener("change", () => rasters.forEach((r) => r.draw()));
}
