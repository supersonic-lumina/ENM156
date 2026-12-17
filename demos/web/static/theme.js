// The page's colours, from the CSS variables in style.css, and the light/dark
// switch. The system's setting holds until the switch is used; the choice is
// then saved in localStorage.

export const theme = new EventTarget(); // "change" when the colours change

export function colour(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();
}

// A "#rrggbb" variable as [r, g, b].
export function rgb(name) {
  const hex = colour(name).slice(1);
  return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16));
}

const system = matchMedia("(prefers-color-scheme: dark)");
const root = document.documentElement;
const saved = localStorage.getItem("theme");
if (saved) root.dataset.theme = saved;

const mode = () => root.dataset.theme ?? (system.matches ? "dark" : "light");

export function setupThemeSwitch() {
  const button = document.getElementById("theme-switch");
  const changed = () => {
    button.textContent = mode() === "dark" ? "Light mode" : "Dark mode";
    theme.dispatchEvent(new Event("change"));
  };
  button.addEventListener("click", () => {
    root.dataset.theme = mode() === "dark" ? "light" : "dark";
    localStorage.setItem("theme", root.dataset.theme);
    changed();
  });
  system.addEventListener("change", changed);
  changed();
}
