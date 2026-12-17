// Audio worklets: they run on the browser's audio thread.

// Cuts the microphone into blocks of `blockSize` samples and posts each to the page.
class Capture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.size = options.processorOptions.blockSize;
    this.block = new Float32Array(this.size);
    this.filled = 0;
  }

  process(inputs) {
    const input = inputs[0][0];
    if (!input) return true;
    for (const sample of input) {
      this.block[this.filled++] = sample;
      if (this.filled === this.size) {
        this.port.postMessage(this.block, [this.block.buffer]);
        this.block = new Float32Array(this.size); // the posted block's buffer is detached
        this.filled = 0;
      }
    }
    return true;
  }
}

// Plays several streams in step, one output each: blocks as they come,
// or a whole take on a loop. Messages: {blocks}, {loop}, {clear}, where
// blocks and loop hold one Float32Array per stream. When blocks run out, it
// waits for two before it plays again, so a late block doesn't cut in twice.
class Player extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.at = 0;
    this.loop = null;
    this.starved = true;
    this.port.onmessage = ({ data }) => {
      if (data.blocks) this.queue.push(data.blocks);
      if (data.loop || data.clear) {
        this.queue = [];
        this.at = 0;
        this.loop = data.loop ?? null;
      }
    };
  }

  process(_, outputs) {
    if (!this.loop && this.starved && this.queue.length < 2) return true;
    this.starved = false;
    for (let i = 0; i < outputs[0][0].length; i++) {
      const streams = this.loop ?? this.queue[0];
      if (!streams) {
        this.starved = true;
        break;
      }
      outputs.forEach((output, s) => (output[0][i] = streams[s][this.at]));
      this.at++;
      if (this.at === streams[0].length) {
        this.at = 0;
        if (!this.loop) this.queue.shift();
      }
    }
    return true;
  }
}

registerProcessor("capture", Capture);
registerProcessor("player", Player);
