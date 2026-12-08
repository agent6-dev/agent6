// The UI's icons: one stroked path each on a 24-unit grid, drawn in the text's colour.
function icon(name) {
  const paths = {
    back: 'M15 5 8 12l7 7', forward: 'm9 5 7 7-7 7',
    stop: 'M6 6h12v12H6z', help: 'M9 8a3 3 0 0 1 6 0c0 3-3 2-3 5m0 4v.1',
    refresh: 'M20 5v6h-6M20 11a8 8 0 1 0-1 7',
    copy: 'M10 8h9a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2h-9a2 2 0 0 1-2-2v-9a2 2 0 0 1 2-2zM16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3',
    swap: 'm7 3-4 4 4 4M3 7h18M17 13l4 4-4 4M21 17H3',
  };
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  for (const [key, value] of Object.entries({class: 'ic', viewBox: '0 0 24 24',
    fill: 'none', stroke: 'currentColor', 'stroke-width': '1.75',
    'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'aria-hidden': 'true'})) svg.setAttribute(key, value);
  const path = document.createElementNS(svg.namespaceURI, 'path');
  path.setAttribute('d', paths[name]); svg.appendChild(path);
  return svg;
}
