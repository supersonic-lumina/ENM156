// The noise mixer: a slider per source, the settings in the page's link, and the SNR.
// Levels and the link work as in #115's demos/web/noise.py.

import { listening } from "./listen.js";

// Each source's highest level, as in noise.py's SOURCES. 0 is off.
export const SOURCES = { pink: 100, brown: 100, hum: 100, fan: 100, rain: 70, clicks: 60, siren: 100 };
const VOICE_GATE = -50; // dBFS: quieter microphone blocks count as silence
const VOICE_BLOCKS = 50; // how many voiced blocks the voice level is the mean of

export const mixer = new EventTarget(); // "change" when the mix changes
const levels = Object.fromEntries(Object.keys(SOURCES).map((name) => [name, 0]));
let seed = "0";
let addNoise = true;
let session;
let voicePowers = [];

// The RMS of a source alone at this level (above 0), in dBFS.
const dbfs = (level) => -65 + level / 2;

// The RMS of a mix in dBFS: sources add up as powers. -Infinity when all are off.
export function mixDbfs(mixLevels) {
  const power = Object.values(mixLevels)
    .filter((level) => level > 0)
    .reduce((sum, level) => sum + 10 ** (dbfs(level) / 10), 0);
  return 10 * Math.log10(power);
}

// Settings like "fan=20&rain=40&seed=8f3a": the sources that are on, by name, then the seed.
export function mixLink() {
  const on = Object.keys(levels).sort().filter((name) => levels[name] > 0);
  return [...on.map((name) => `${name}=${levels[name]}`), `seed=${seed}`].join("&");
}

// Levels and seed from a link. Unknown names and bad values are left out.
export function parseLink(link) {
  const parsed = { levels: {}, seed: "0" };
  for (const part of link.replace(/^[#?]/, "").split("&")) {
    const [key, value] = part.split("=");
    if (key === "seed" && /^[0-9a-f]{1,16}$/i.test(value)) {
      parsed.seed = BigInt(`0x${value}`).toString(16);
    } else if (key in SOURCES && /^\d+$/.test(value)) {
      parsed.levels[key] = Math.min(Number(value), SOURCES[key]);
    }
  }
  return parsed;
}

const randomSeed = () => crypto.getRandomValues(new Uint32Array(1))[0].toString(16);

export function setupMixer(serverSession) {
  session = serverSession;
  const sliders = document.getElementById("sliders");
  for (const [name, highest] of Object.entries(SOURCES)) {
    const label = document.createElement("label");
    label.innerHTML = `<span>${name}</span><input type="range" min="0" max="${highest}" step="1"><output></output>`;
    label.querySelector("input").addEventListener("input", (e) => {
      levels[name] = Number(e.target.value);
      changed();
    });
    sliders.append(label);
  }
  document.getElementById("random-mix").addEventListener("click", randomMix);
  document.getElementById("add-noise").addEventListener("change", (e) => setAddNoise(e.target.checked));
  listening.addEventListener("micblock", ({ data }) => measureVoice(data));

  const fromLink = parseLink(location.hash);
  Object.assign(levels, fromLink.levels);
  seed = location.hash ? fromLink.seed : randomSeed();
  changed();
  document.getElementById("noise").hidden = false;
}

// Without noise there is no clean voice to compare with, so the voice, the
// noise and the SNR are hidden.
function setAddNoise(on) {
  addNoise = on;
  document.getElementById("mix").hidden = !on;
  for (const radio of document.querySelectorAll('input[name="stream"]')) {
    if (radio.value !== "voice" && radio.value !== "noise") continue;
    radio.parentElement.hidden = !on;
    if (!on && radio.checked) document.querySelector('input[name="stream"][value="noisy"]').click();
  }
  changed();
}

// One to three sources at random levels, and a new seed.
function randomMix() {
  const names = Object.keys(SOURCES).sort(() => Math.random() - 0.5);
  const count = 1 + Math.floor(Math.random() * 3);
  for (const name of Object.keys(levels)) levels[name] = 0;
  for (const name of names.slice(0, count)) {
    levels[name] = Math.round(SOURCES[name] * (0.4 + 0.6 * Math.random()));
  }
  seed = randomSeed();
  changed();
}

function changed() {
  for (const label of document.querySelectorAll("#sliders label")) {
    const name = label.querySelector("span").textContent;
    label.querySelector("input").value = levels[name];
    label.querySelector("output").textContent = levels[name] ? `${dbfs(levels[name]).toFixed(1)} dBFS` : "off";
  }
  document.getElementById("seed").textContent = `seed ${seed}`;
  history.replaceState(null, "", `#${mixLink()}`);
  session.setNoise(addNoise ? mixLink() : "");
  showSnr();
  mixer.dispatchEvent(new Event("change"));
}

// The voice level is the mean power of the last voiced microphone blocks.
function measureVoice(block) {
  const power = block.reduce((sum, s) => sum + s * s, 0) / block.length;
  if (10 * Math.log10(power) < VOICE_GATE) return;
  voicePowers = [...voicePowers.slice(1 - VOICE_BLOCKS), power];
  showSnr();
}

function showSnr() {
  const noise = mixDbfs(levels);
  const voice = 10 * Math.log10(voicePowers.reduce((a, b) => a + b, 0) / voicePowers.length);
  let text = Number.isFinite(noise) ? `Noise ${noise.toFixed(1)} dBFS` : "No noise source is on";
  if (!voicePowers.length) text += ". Speak to measure the SNR.";
  else if (Number.isFinite(noise)) text += `, voice ${voice.toFixed(1)} dBFS: SNR ${(voice - noise).toFixed(1)} dB`;
  document.getElementById("snr").textContent = text;
}
