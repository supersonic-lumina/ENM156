// The SNN's spikes: a raster of which neurons spiked in each frame (one pixel
// column per frame, layers stacked), and spikes per second.

export const COLOURS = { a: "#257de0", b: "#f47230" }; // models A and B, in every chart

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
    this.context.fillStyle = "#fff";
    this.context.fillRect(0, 0, this.canvas.width, this.canvas.height);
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
      this.context.drawImage(this.canvas, -1, 0);
      this.context.fillStyle = "#fff";
      this.context.fillRect(width - 1, 0, 1, height);
      this.context.fillStyle = COLOURS[this.slot];
      let offset = 0;
      spiked.forEach((layer, l) => {
        for (const i of layer) this.context.fillRect(width - 1, Math.floor(((offset + i) / neurons) * height), 1, 1);
        offset += hidden[l];
      });
    }
    let seconds = this.recent.reduce((sum, [, s]) => sum + s, 0);
    while (seconds > 1) seconds -= this.recent.shift()[1];
    this.show();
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
}
