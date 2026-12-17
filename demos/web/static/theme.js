// The page's colours, from the CSS variables in style.css.

export const theme = new EventTarget(); // "change" when the colours change

export function colour(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();
}

// A "#rrggbb" variable as [r, g, b].
export function rgb(name) {
  const hex = colour(name).slice(1);
  return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16));
}
