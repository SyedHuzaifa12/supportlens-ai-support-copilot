/**
 * Connector engine ported from the prototype: a container holds nodes marked [data-fid]; edges are drawn as
 * orthogonal SVG paths between the nodes' laid-out boxes, so a diagram stays connected when it reflows from
 * rows to one column. The SVG is decorative (aria-hidden); the nodes themselves carry the meaning.
 */
import { useEffect, type RefObject } from 'react';

export type FlowEdgeClass = 'main' | 'code' | 'opt' | 'muted' | 'human' | 'teal' | 'blue';
export type FlowEdge = [from: string, to: string, cls?: FlowEdgeClass, flags?: string];

const SVGNS = 'http://www.w3.org/2000/svg';
const MARKER_CLASSES: FlowEdgeClass[] = ['main', 'code', 'opt', 'muted', 'human', 'teal', 'blue'];
const DEFS_ID = 'sl-arrow-defs';

function ensureArrowDefs(): void {
  if (typeof document === 'undefined' || document.getElementById(DEFS_ID)) return;
  const svg = document.createElementNS(SVGNS, 'svg');
  svg.setAttribute('id', DEFS_ID);
  svg.setAttribute('width', '0');
  svg.setAttribute('height', '0');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('focusable', 'false');
  svg.style.position = 'absolute';
  const defs = document.createElementNS(SVGNS, 'defs');
  for (const c of MARKER_CLASSES) {
    const marker = document.createElementNS(SVGNS, 'marker');
    marker.setAttribute('id', `ah-${c}`);
    marker.setAttribute('viewBox', '0 0 8 8');
    marker.setAttribute('refX', '7');
    marker.setAttribute('refY', '4');
    marker.setAttribute('markerWidth', '7');
    marker.setAttribute('markerHeight', '7');
    marker.setAttribute('orient', 'auto-start-reverse');
    const path = document.createElementNS(SVGNS, 'path');
    path.setAttribute('class', `ah ah-${c}`);
    path.setAttribute('d', 'M0 0.6 L7.4 4 L0 7.4 z');
    marker.appendChild(path);
    defs.appendChild(marker);
  }
  svg.appendChild(defs);
  document.body.appendChild(svg);
}

export function elbow(sx: number, sy: number, ex: number, ey: number, horizontal: boolean): string {
  if (horizontal) {
    if (Math.abs(sy - ey) < 1.5) return `M${sx} ${sy} H${ex}`;
    const mx = (sx + ex) / 2;
    const r = Math.min(8, Math.abs(ex - sx) / 2, Math.abs(ey - sy) / 2);
    const dx = Math.sign(ex - sx);
    const dy = Math.sign(ey - sy);
    return `M${sx} ${sy} H${mx - dx * r} Q${mx} ${sy} ${mx} ${sy + dy * r} V${ey - dy * r} Q${mx} ${ey} ${mx + dx * r} ${ey} H${ex}`;
  }
  if (Math.abs(sx - ex) < 1.5) return `M${sx} ${sy} V${ey}`;
  const my = (sy + ey) / 2;
  const r = Math.min(8, Math.abs(ey - sy) / 2, Math.abs(ex - sx) / 2);
  const dx = Math.sign(ex - sx);
  const dy = Math.sign(ey - sy);
  return `M${sx} ${sy} V${my - dy * r} Q${sx} ${my} ${sx + dx * r} ${my} H${ex - dx * r} Q${ex} ${my} ${ex} ${my + dy * r} V${ey}`;
}

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

function drawFlow(container: HTMLElement, svg: SVGSVGElement, edges: FlowEdge[], narrowAt: number): void {
  if (!container.isConnected) return;
  const box = container.getBoundingClientRect();
  if (!box.width) return;
  const narrow = box.width < narrowAt;
  const at = (id: string): Box | null => {
    const el = container.querySelector<HTMLElement>(`[data-fid="${id}"]`);
    if (!el || el.offsetParent === null) return null;
    const r = el.getBoundingClientRect();
    return { x: r.left - box.left, y: r.top - box.top, w: r.width, h: r.height };
  };
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  for (const [a, b, cls = 'main', flags = ''] of edges) {
    if (narrow && flags.includes('wide')) continue;
    const A = at(a);
    const B = at(b);
    if (!A || !B) continue;
    const sameRow = B.y < A.y + A.h - 4 && B.y + B.h > A.y + 4;
    let d: string;
    if (sameRow) {
      const right = B.x >= A.x + A.w;
      d = elbow(right ? A.x + A.w : A.x, A.y + A.h / 2, right ? B.x - 3 : B.x + B.w + 3, B.y + B.h / 2, true);
    } else {
      const down = B.y >= A.y + A.h;
      d = elbow(A.x + A.w / 2, down ? A.y + A.h : A.y, B.x + B.w / 2, down ? B.y - 3 : B.y + B.h + 3, false);
    }
    const path = document.createElementNS(SVGNS, 'path');
    path.setAttribute('class', `fe ${cls}`);
    path.setAttribute('data-a', a);
    path.setAttribute('data-b', b);
    path.setAttribute('d', d);
    path.setAttribute('marker-end', `url(#ah-${cls})`);
    svg.appendChild(path);
  }
  svg.setAttribute('viewBox', `0 0 ${box.width} ${box.height}`);
}

export function useFlowEdges(
  containerRef: RefObject<HTMLElement>,
  edges: FlowEdge[],
  opts: { narrow?: number } = {},
): void {
  const narrowAt = opts.narrow ?? 0;
  const signature = JSON.stringify(edges);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    ensureArrowDefs();
    const parsed = JSON.parse(signature) as FlowEdge[];

    let svg = container.querySelector<SVGSVGElement>(':scope > svg.flow-svg');
    let created = false;
    if (!svg) {
      svg = document.createElementNS(SVGNS, 'svg');
      svg.setAttribute('class', 'flow-svg');
      svg.setAttribute('aria-hidden', 'true');
      svg.setAttribute('focusable', 'false');
      container.prepend(svg);
      created = true;
    }
    const target = svg;
    let frame = 0;
    const redraw = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => drawFlow(container, target, parsed, narrowAt));
    };
    drawFlow(container, target, parsed, narrowAt);

    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(redraw) : null;
    observer?.observe(container);
    window.addEventListener('resize', redraw);

    // Hovering or focusing a node highlights the connectors it takes part in.
    const highlight = (e: Event, on: boolean) => {
      const node = e.target instanceof Element ? e.target.closest<HTMLElement>('[data-fid]') : null;
      if (!node || !container.contains(node)) return;
      const id = node.dataset.fid;
      if (!id) return;
      target.querySelectorAll('.fe').forEach((p) => {
        if (p.getAttribute('data-a') === id || p.getAttribute('data-b') === id) p.classList.toggle('hl', on);
      });
    };
    const over = (e: Event) => highlight(e, true);
    const out = (e: Event) => highlight(e, false);
    container.addEventListener('mouseover', over);
    container.addEventListener('mouseout', out);
    container.addEventListener('focusin', over);
    container.addEventListener('focusout', out);

    return () => {
      cancelAnimationFrame(frame);
      observer?.disconnect();
      window.removeEventListener('resize', redraw);
      container.removeEventListener('mouseover', over);
      container.removeEventListener('mouseout', out);
      container.removeEventListener('focusin', over);
      container.removeEventListener('focusout', out);
      if (created) target.remove();
    };
  }, [containerRef, signature, narrowAt]);
}
