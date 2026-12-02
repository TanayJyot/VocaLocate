// Draw arrows between absolutely positioned boxes after layout.
// link(a, b, {from:'r'|'l'|'t'|'b', to:..., dash, label, n, color, via:[[x,y],...]})
function anchor(el, side, frac) {
  const f = document.getElementById('fig').getBoundingClientRect();
  const r = el.getBoundingClientRect();
  const x0 = r.left - f.left, y0 = r.top - f.top;
  const t = frac == null ? 0.5 : frac;
  if (side === 'r') return [x0 + r.width, y0 + r.height * t];
  if (side === 'l') return [x0, y0 + r.height * t];
  if (side === 't') return [x0 + r.width * t, y0];
  return [x0 + r.width * t, y0 + r.height];
}
function link(a, b, o = {}) {
  const svg = document.getElementById('wires');
  const A = anchor(document.getElementById(a), o.from || 'r', o.ff);
  const B = anchor(document.getElementById(b), o.to || 'l', o.tf);
  let pts = [A];
  if (o.via) pts = pts.concat(o.via.map(p => p.map((v, i) => v === null ? (i ? A[1] : A[0]) : v)));
  else if (o.elbow === 'v') pts.push([A[0], B[1]]);
  else if (o.elbow === 'h') pts.push([B[0], A[1]]);
  else if (o.elbow === 'mid') { const my = (A[1] + B[1]) / 2; pts.push([A[0], my], [B[0], my]); }
  pts.push(B);
  const color = o.color || '#555';
  const p = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
  p.setAttribute('points', pts.map(q => q.join(',')).join(' '));
  p.setAttribute('fill', 'none');
  p.setAttribute('stroke', color);
  p.setAttribute('stroke-width', o.w || 1.3);
  if (o.dash) p.setAttribute('stroke-dasharray', o.dash === true ? '5 4' : o.dash);
  p.setAttribute('marker-end', `url(#arrow-${color.replace('#', '')})`);
  if (!document.getElementById(`arrow-${color.replace('#', '')}`)) {
    const m = document.createElementNS('http://www.w3.org/2000/svg', 'marker');
    m.id = `arrow-${color.replace('#', '')}`;
    ['viewBox:0 0 10 10', 'refX:9', 'refY:5', 'markerWidth:7', 'markerHeight:7', 'orient:auto-start-reverse']
      .forEach(kv => { const [k, v] = kv.split(':'); m.setAttribute(k, v); });
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', 'M0,0 L10,5 L0,10 z'); path.setAttribute('fill', color);
    m.appendChild(path); svg.querySelector('defs').appendChild(m);
  }
  svg.appendChild(p);
  if (o.n != null || o.label) {
    const seg = o.labelAt != null ? o.labelAt : Math.floor((pts.length - 1) / 2);
    const P = pts[seg], Q = pts[seg + 1];
    const t = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    t.setAttribute('x', (P[0] + Q[0]) / 2 + (o.dx || 0));
    t.setAttribute('y', (P[1] + Q[1]) / 2 - 4 + (o.dy || 0));
    t.setAttribute('text-anchor', 'middle');
    t.setAttribute('class', o.n != null ? 'num' : 'lbl');
    t.textContent = o.n != null ? o.n : o.label;
    svg.appendChild(t);
  }
}
