"""
Self-contained interactive HTML force-directed graph visualizer.

Generates a single offline HTML file with zero external CDN dependencies:
- Color-coded by universe and node type
- Universe filter dropdown and live search box
- Click-to-inspect node panel showing aliases, description, and edge evidence
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .graph_store import GraphStore
from .models import Universe

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }}
  header {{
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }}
  header h1 {{
    font-size: 16px;
    margin: 0;
    font-weight: 600;
    color: var(--accent);
  }}
  input, select {{
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 13px;
  }}
  .stats {{
    margin-left: auto;
    font-size: 12px;
    color: var(--muted);
  }}
  main {{
    display: flex;
    flex: 1;
    min-height: 0;
  }}
  #canvas-wrap {{
    flex: 1;
    position: relative;
    overflow: hidden;
  }}
  canvas {{
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }}
  canvas:active {{ cursor: grabbing; }}
  aside {{
    width: 320px;
    background: var(--panel);
    border-left: 1px solid var(--border);
    padding: 14px;
    overflow-y: auto;
    font-size: 13px;
  }}
  aside h2 {{
    margin: 0 0 6px 0;
    font-size: 15px;
    color: #fff;
  }}
  .badge {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11px;
    margin-right: 4px;
    margin-bottom: 4px;
    background: #0f172a;
    border: 1px solid var(--border);
  }}
  .section-title {{
    margin: 12px 0 6px 0;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }}
  .edge-item {{
    padding: 6px 8px;
    border-radius: 6px;
    background: var(--bg);
    margin-bottom: 6px;
    border: 1px solid var(--border);
    line-height: 1.35;
  }}
  .edge-rel {{ color: var(--accent); font-weight: 600; font-size: 11px; }}
  .edge-ev {{ color: var(--muted); font-size: 11px; margin-top: 3px; }}
  .legend {{
    position: absolute;
    left: 12px;
    bottom: 12px;
    background: rgba(30, 41, 59, 0.9);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 11px;
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .dot {{
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 4px;
  }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <select id="universe-filter">
    <option value="all">All universes</option>
  </select>
  <input id="search-input" type="search" placeholder="Search entity, alias, or type..." />
  <span class="stats" id="stats-label"></span>
</header>
<main>
  <div id="canvas-wrap">
    <canvas id="graph"></canvas>
    <div class="legend" id="legend"></div>
  </div>
  <aside id="inspector">
    <h2>Select a node</h2>
    <p style="color:var(--muted)">Click any node on the canvas to inspect its aliases, description, and grounded evidence. Drag nodes to rearrange.</p>
  </aside>
</main>
<script>
const GRAPH_DATA = {graph_json};
const UNIVERSE_COLORS = {{
  one_piece: "#f97316",
  jujutsu_kaisen: "#a855f7",
  one_punch_man: "#facc15"
}};
const TYPE_RADIUS = {{
  Character: 14,
  Faction: 17,
  Event: 16,
  Location: 15,
  Ability: 11
}};

const canvas = document.getElementById("graph");
const ctx = canvas.getContext("2d");
const universeSelect = document.getElementById("universe-filter");
const searchInput = document.getElementById("search-input");
const statsLabel = document.getElementById("stats-label");
const inspector = document.getElementById("inspector");
const legendEl = document.getElementById("legend");

let width = 800, height = 600;
function resize() {{
  const rect = canvas.parentElement.getBoundingClientRect();
  width = Math.max(300, rect.width);
  height = Math.max(300, rect.height);
  canvas.width = width * devicePixelRatio;
  canvas.height = height * devicePixelRatio;
  ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
}}
window.addEventListener("resize", resize);
resize();

const universes = [...new Set(GRAPH_DATA.nodes.map(n => n.id.split("::")[0]))];
for (const u of universes) {{
  const opt = document.createElement("option");
  opt.value = u;
  opt.textContent = u.replace(/_/g, " ");
  universeSelect.appendChild(opt);

  const item = document.createElement("span");
  item.innerHTML = `<span class="dot" style="background:${{UNIVERSE_COLORS[u] || "#38bdf8"}}"></span>${{u.replace(/_/g, " ")}}`;
  legendEl.appendChild(item);
}}

const nodes = GRAPH_DATA.nodes.map((n, i) => {{
  const angle = (i / Math.max(1, GRAPH_DATA.nodes.length)) * Math.PI * 2;
  const r = Math.min(width, height) * 0.32;
  return {{
    ...n,
    universe: n.id.split("::")[0],
    x: width / 2 + Math.cos(angle) * r,
    y: height / 2 + Math.sin(angle) * r,
    vx: 0,
    vy: 0,
    radius: TYPE_RADIUS[n.node_type] || 13
  }};
}});
const nodeById = new Map(nodes.map(n => [n.id, n]));
const edges = GRAPH_DATA.edges
  .map(e => ({{ ...e, source: nodeById.get(e.source_id), target: nodeById.get(e.target_id) }}))
  .filter(e => e.source && e.target);

let selectedNode = null;
let dragNode = null;

function isVisible(n) {{
  const u = universeSelect.value;
  if (u !== "all" && n.universe !== u) return false;
  const q = searchInput.value.trim().toLowerCase();
  if (!q) return true;
  const hay = [n.name, n.id, n.node_type, n.description || "", ...(n.aliases || [])].join(" ").toLowerCase();
  return hay.includes(q);
}}

function escapeHtml(s) {{
  return String(s || "").replace(/[&<>"']/g, c => ({{
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }}[c]));
}}

function inspectNode(n) {{
  selectedNode = n;
  if (!n) return;
  const connected = edges.filter(e => e.source_id === n.id || e.target_id === n.id);
  const aliasesHtml = (n.aliases || []).length
    ? `<div class="section-title">Aliases</div>${{n.aliases.map(a => `<span class="badge">${{escapeHtml(a)}}</span>`).join("")}}`
    : "";
  const edgesHtml = connected.map(e => {{
    const ev = (e.properties && e.properties.evidence) ? `<div class="edge-ev">${{escapeHtml(e.properties.evidence)}}</div>` : "";
    return `<div class="edge-item"><div><strong>${{escapeHtml(e.source.name)}}</strong> <span class="edge-rel">${{escapeHtml(e.relation)}}</span> <strong>${{escapeHtml(e.target.name)}}</strong></div>${{ev}}</div>`;
  }}).join("");
  inspector.innerHTML = `
    <h2>${{escapeHtml(n.name)}}</h2>
    <div>
      <span class="badge" style="border-color:${{UNIVERSE_COLORS[n.universe] || "#38bdf8"}}">${{escapeHtml(n.universe)}}</span>
      <span class="badge">${{escapeHtml(n.node_type)}}</span>
    </div>
    <div style="color:var(--muted);font-size:11px;margin-top:4px">${{escapeHtml(n.id)}}</div>
    ${{n.description ? `<p>${{escapeHtml(n.description)}}</p>` : ""}}
    ${{aliasesHtml}}
    <div class="section-title">Relationships (${{connected.length}})</div>
    ${{edgesHtml || '<p style="color:var(--muted)">No edges.</p>'}}
  `;
}}

function step() {{
  const visibleNodes = nodes.filter(isVisible);
  const visibleIds = new Set(visibleNodes.map(n => n.id));
  const visibleEdges = edges.filter(e => visibleIds.has(e.source_id) && visibleIds.has(e.target_id));
  statsLabel.textContent = `${{visibleNodes.length}} nodes · ${{visibleEdges.length}} edges`;

  for (let i = 0; i < visibleNodes.length; i++) {{
    const a = visibleNodes[i];
    if (a === dragNode) continue;
    a.vx += (width / 2 - a.x) * 0.0025;
    a.vy += (height / 2 - a.y) * 0.0025;
    for (let j = i + 1; j < visibleNodes.length; j++) {{
      const b = visibleNodes[j];
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      const distSq = Math.max(25, dx * dx + dy * dy);
      const force = 2600 / distSq;
      const dist = Math.sqrt(distSq);
      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;
      if (a !== dragNode) {{ a.vx += fx; a.vy += fy; }}
      if (b !== dragNode) {{ b.vx -= fx; b.vy -= fy; }}
    }}
  }}

  for (const e of visibleEdges) {{
    const dx = e.target.x - e.source.x;
    const dy = e.target.y - e.source.y;
    const dist = Math.max(1, Math.sqrt(dx * dx + dy * dy));
    const targetLen = 110;
    const pull = (dist - targetLen) * 0.012;
    const fx = (dx / dist) * pull;
    const fy = (dy / dist) * pull;
    if (e.source !== dragNode) {{ e.source.vx += fx; e.source.vy += fy; }}
    if (e.target !== dragNode) {{ e.target.vx -= fx; e.target.vy -= fy; }}
  }}

  for (const n of visibleNodes) {{
    if (n === dragNode) continue;
    n.vx *= 0.85;
    n.vy *= 0.85;
    n.x = Math.max(24, Math.min(width - 24, n.x + n.vx));
    n.y = Math.max(24, Math.min(height - 24, n.y + n.vy));
  }}

  ctx.clearRect(0, 0, width, height);

  ctx.lineWidth = 1.25;
  ctx.font = "10px sans-serif";
  for (const e of visibleEdges) {{
    const active = selectedNode && (e.source_id === selectedNode.id || e.target_id === selectedNode.id);
    ctx.strokeStyle = active ? "#38bdf8" : "rgba(148,163,184,0.35)";
    ctx.beginPath();
    ctx.moveTo(e.source.x, e.source.y);
    ctx.lineTo(e.target.x, e.target.y);
    ctx.stroke();
    if (active) {{
      const mx = (e.source.x + e.target.x) / 2;
      const my = (e.source.y + e.target.y) / 2;
      ctx.fillStyle = "#bae6fd";
      ctx.fillText(e.relation, mx + 4, my - 4);
    }}
  }}

  for (const n of visibleNodes) {{
    const color = UNIVERSE_COLORS[n.universe] || "#38bdf8";
    ctx.beginPath();
    ctx.arc(n.x, n.y, n.radius, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = (selectedNode && selectedNode.id === n.id) ? 3 : 1.5;
    ctx.strokeStyle = (selectedNode && selectedNode.id === n.id) ? "#fff" : "#0f172a";
    ctx.stroke();

    ctx.font = "11px sans-serif";
    ctx.fillStyle = "#e2e8f0";
    ctx.textAlign = "center";
    ctx.fillText(n.name, n.x, n.y + n.radius + 13);
  }}

  requestAnimationFrame(step);
}}

function pickNode(clientX, clientY) {{
  const rect = canvas.getBoundingClientRect();
  const x = clientX - rect.left;
  const y = clientY - rect.top;
  const visible = nodes.filter(isVisible);
  for (let i = visible.length - 1; i >= 0; i--) {{
    const n = visible[i];
    const dx = x - n.x;
    const dy = y - n.y;
    if (dx * dx + dy * dy <= (n.radius + 5) * (n.radius + 5)) return n;
  }}
  return null;
}}

canvas.addEventListener("pointerdown", e => {{
  const hit = pickNode(e.clientX, e.clientY);
  if (hit) {{
    dragNode = hit;
    inspectNode(hit);
  }}
}});
window.addEventListener("pointermove", e => {{
  if (!dragNode) return;
  const rect = canvas.getBoundingClientRect();
  dragNode.x = e.clientX - rect.left;
  dragNode.y = e.clientY - rect.top;
  dragNode.vx = 0;
  dragNode.vy = 0;
}});
window.addEventListener("pointerup", () => {{ dragNode = null; }});

requestAnimationFrame(step);
</script>
</body>
</html>
"""


def export_graph_html(
    graph_store: GraphStore,
    output_path: str | Path,
    universe: Optional[Universe] = None,
    title: str = "AnimeloreGraph Explorer",
) -> Path:
    """Export *graph_store* to a self-contained interactive HTML explorer."""
    raw = graph_store.to_dict()
    nodes: List[Dict[str, Any]] = raw["nodes"]
    edges: List[Dict[str, Any]] = raw["edges"]

    if universe is not None:
        prefix = f"{universe.value}::"
        nodes = [n for n in nodes if n["id"].startswith(prefix)]
        allowed_ids = {n["id"] for n in nodes}
        edges = [
            e
            for e in edges
            if e["source_id"] in allowed_ids and e["target_id"] in allowed_ids
        ]

    payload = json.dumps({"nodes": nodes, "edges": edges}, ensure_ascii=False).replace(
        "</", "<\\/"
    )
    rendered = _HTML_TEMPLATE.format(title=html.escape(title), graph_json=payload)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rendered, encoding="utf-8")
    return out
