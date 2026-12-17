import { mic, unsupportedReason, openMic, listMics } from "./mic.js";

const $ = (id) => document.getElementById(id);

function showError(text) {
  $("mic-error").textContent = text;
  $("mic-error").hidden = !text;
}

function errorText(err) {
  if (err.name === "NotAllowedError") {
    return "Microphone access was denied. Allow it in the browser's address bar, then reload.";
  }
  if (err.name === "NotFoundError") return "No microphone was found.";
  if (err.name === "NotReadableError") return "The microphone is in use by another program or can't be read.";
  return `Could not open the microphone: ${err.message}`;
}

async function fillMicList() {
  const select = $("mic-select");
  const current = mic.track?.getSettings().deviceId;
  select.replaceChildren(
    ...(await listMics()).map(({ deviceId, label }) => {
      const option = new Option(label, deviceId);
      option.selected = deviceId === current;
      return option;
    }),
  );
}

async function useMic(deviceId) {
  try {
    await openMic(deviceId);
    showError("");
  } catch (err) {
    showError(errorText(err));
    return false;
  }
  mic.track.addEventListener("ended", () => showError("The microphone stopped. Choose it again or plug it back in."));
  await fillMicList();
  return true;
}

// Level meter: the peak of each animation frame, falling back slowly.
function startMeter() {
  const analyser = mic.context.createAnalyser();
  analyser.fftSize = 2048;
  mic.input.connect(analyser);
  const samples = new Float32Array(analyser.fftSize);
  let shown = 0;

  function draw() {
    analyser.getFloatTimeDomainData(samples);
    let peak = 0;
    for (const s of samples) peak = Math.max(peak, Math.abs(s));
    shown = Math.max(peak, shown * 0.95);
    const db = 20 * Math.log10(shown);
    const percent = Math.max(0, Math.min(100, ((db + 60) / 60) * 100));
    $("meter-bar").style.width = `${percent}%`;
    $("meter-bar").classList.toggle("clip", shown >= 0.99);
    $("meter-db").textContent = Number.isFinite(db) ? `${db.toFixed(1)} dB` : "-∞ dB";
    requestAnimationFrame(draw);
  }
  draw();
}

const reason = unsupportedReason();
if (reason) {
  showError(reason);
  $("mic-allow").hidden = true;
} else {
  // Permission comes first, since the browser hides microphone names until then.
  $("mic-allow").addEventListener("click", async () => {
    if (!(await useMic())) return;
    $("mic-allow").hidden = true;
    $("mic-controls").hidden = false;
    startMeter();
  });
  $("mic-select").addEventListener("change", (e) => useMic(e.target.value));
  navigator.mediaDevices.addEventListener("devicechange", () => {
    if (mic.track) fillMicList();
  });
}
