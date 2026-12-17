// Pickers for models A and B, each with the checkpoint's settings and test scores.

let session;

export function setupModels(serverSession) {
  session = serverSession;
  for (const [slot, index] of [["a", 0], ["b", 1]]) {
    const select = document.getElementById(`model-${slot}`);
    select.replaceChildren(...session.models.map((m) => new Option(m.name, m.name)));
    select.value = session.models[Math.min(index, session.models.length - 1)]?.name ?? "";
    select.addEventListener("change", changed);
  }
  changed();
}

function describe(model) {
  if (!model) return "";
  const settings = `${model.type}, layers ${model.hidden.join("-")}, ${model.sampleRate / 1000} kHz`;
  if (!model.scores) return `${settings}. No test scores.`;
  const scores = Object.entries(model.scores).map(([name, value]) => `${name} ${Number.isFinite(value) ? value.toFixed(2) : "n/a"}`);
  return `${settings}. Test: ${scores.join(", ")}.`;
}

function changed() {
  const name = (slot) => document.getElementById(`model-${slot}`).value;
  for (const slot of ["a", "b"]) {
    document.getElementById(`model-${slot}-info`).textContent = describe(session.models.find((m) => m.name === name(slot)));
  }
  session.chooseModels(name("a"), name("b"));
}
