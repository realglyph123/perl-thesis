"""Live progress page for a Tinker GRPO run: runs/tinker/<tag>/dashboard.html.

The trainer rewrites it after every step and validation check; the page reloads itself every minute,
so it can stay open in a browser. It reads only the run folder (log.jsonl, validation.json, state.json,
run_config.json, billing.json). billing.json holds Tinker's own usage records for the run's sessions
(perl.train.tinker_grpo tags them), which lag real time by up to a few hours; the token-count estimate
is current but prices every prefill token at the full rate.

  python -m perl.train.tinker_dashboard runs/tinker/<tag>            # rewrite the page
  python -m perl.train.tinker_dashboard runs/tinker/<tag> --billing  # also refresh billing.json first
"""

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

BILLING_KEY = "perl_run"  # Tinker session user_metadata key naming the run


def _read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def fetch_billing(out_dir, run=None, service=None):
    """Tinker's billed usage for the run's sessions (all sessions when `run` is None) since the run
    started, written to billing.json. Returns the record, or None if the API call failed."""
    import tinker

    out = Path(out_dir)
    config = _read_json(out / "run_config.json", {})
    started = datetime.fromtimestamp(config.get("started_at") or (out / "run_config.json").stat().st_mtime,
                                     timezone.utc).replace(minute=0, second=0, microsecond=0)
    end = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
    service = service or tinker.ServiceClient()
    response = service.create_rest_client().get_billing_usage(started.isoformat().replace("+00:00", "Z"),
                                                              end.isoformat().replace("+00:00", "Z")).result()
    totals = {"training": 0.0, "sampling_prefill": 0.0, "sampling_sample": 0.0, "other": 0.0}
    tokens = {"training": 0, "prefill_full": 0, "prefill_cached": 0, "sample": 0}
    unpriced = 0
    for event in response.data:
        meta = (response.sessions.get(event.session_id) or tinker.types.BillingUsageSession()).user_metadata or {}
        if run is not None and meta.get(BILLING_KEY) != run:
            continue
        info = event.event_info
        kind = info.type if info.type in totals else "other"
        if event.estimated_cost_usd is None:
            unpriced += info.type != "checkpoint"
        else:
            totals[kind] += event.estimated_cost_usd
        if info.type == "training":
            tokens["training"] += info.token_count
        elif info.type == "sampling_prefill":
            tokens["prefill_cached" if info.cached else "prefill_full"] += info.token_count
        elif info.type == "sampling_sample":
            tokens["sample"] += info.token_count
    record = {"billed_usd": round(sum(totals.values()), 4), "by_type": {k: round(v, 4) for k, v in totals.items()},
              "tokens": tokens, "unpriced_rows": unpriced, "since": started.isoformat(),
              "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "run": run, "note": "Tinker usage records lag real time by up to a few hours"}
    (out / "billing.json").write_text(json.dumps(record, indent=1))
    return record


def write_dashboard(out_dir, max_cost=None):
    """Rewrite dashboard.html from the run folder's files."""
    out = Path(out_dir)
    log = []
    if (out / "log.jsonl").exists():
        log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines() if line.strip()]
    validation = _read_json(out / "validation.json", {"history": []})
    state = _read_json(out / "state.json", {})
    config = _read_json(out / "run_config.json", {})
    data = {
        "tag": out.name if out.parent.name == "tinker" else f"{out.parent.name}/{out.name}",
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "max_steps": config.get("max_steps"), "gate": config.get("gate"), "max_cost": max_cost or config.get("max_cost"),
        "model": config.get("model"), "groups": (config.get("recipe") or {}).get("groups_per_step"),
        "stopped": state.get("stopped"), "step": state.get("step", 0),
        "steps": [{k: r.get(k) for k in ("step", "reward", "joint_f1", "ans_f1", "evidence_recall", "searches",
                                          "answered", "kept_groups", "generated_groups", "rollouts_generated",
                                          "cost_estimate", "jev_cost", "seconds", "capped_replies")}
                  for r in log],
        "validation": [{k: r.get(k) for k in ("step", "joint_f1", "joint_em", "ans_f1", "searches", "answered",
                                               "rollouts", "cost_estimate")}
                       for r in validation.get("history", [])],
        "best": validation.get("best"), "val_stopped": validation.get("stopped"),
        "billing": _read_json(out / "billing.json"),
    }
    payload = json.dumps(data).replace("</", "<\\/")
    html = PAGE.replace("/*DATA*/null", payload)
    tmp = out / "dashboard.tmp"
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(out / "dashboard.html")
    return out / "dashboard.html"


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="60">
<title>Tinker run progress</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface-1: #fcfcfb; --text-primary: #0b0b0b; --text-secondary: #52514e;
  --muted: #898781; --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
  --series-1: #2a78d6; --series-2: #eb6834; --good: #006300; --critical: #d03b3b; --warning-ink: #8a5a00;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0d0d0d; --surface-1: #1a1a19; --text-primary: #f0efec; --text-secondary: #c3c2b7;
    --muted: #898781; --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    --series-1: #3987e5; --series-2: #d95926; --good: #0ca30c; --critical: #e66767; --warning-ink: #fab219;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface-1: #1a1a19; --text-primary: #f0efec; --text-secondary: #c3c2b7;
  --muted: #898781; --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
  --series-1: #3987e5; --series-2: #d95926; --good: #0ca30c; --critical: #e66767; --warning-ink: #fab219;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--text-primary);
       font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1120px; margin: 0 auto; padding: 24px 16px 48px; }
header { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 16px; margin-bottom: 16px; }
h1 { font-size: 20px; margin: 0; font-weight: 600; }
.sub { color: var(--text-secondary); }
.status { font-weight: 600; }
.status.ok { color: var(--good); } .status.stop { color: var(--critical); } .status.run { color: var(--text-secondary); }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }
.tile, .card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.tile .label { color: var(--text-secondary); font-size: 13px; }
.tile .value { font-size: 26px; font-weight: 600; margin-top: 2px; }
.tile.hero .value { font-size: 48px; line-height: 1.05; }
.tile .note { color: var(--muted); font-size: 12px; margin-top: 4px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 12px; }
.card h2 { font-size: 14px; font-weight: 600; margin: 0; }
.card .desc { color: var(--text-secondary); font-size: 12px; margin: 2px 0 8px; }
.legend { display: flex; gap: 14px; font-size: 12px; color: var(--text-secondary); margin-bottom: 4px; flex-wrap: wrap; }
.legend span::before { content: ""; display: inline-block; width: 14px; height: 2px; vertical-align: middle;
                       margin-right: 6px; background: var(--key); }
.chart { position: relative; }
svg { display: block; width: 100%; height: auto; overflow: visible; }
.tip { position: absolute; pointer-events: none; background: var(--surface-1); border: 1px solid var(--border);
       border-radius: 8px; padding: 6px 9px; font-size: 12px; box-shadow: 0 4px 14px rgba(0,0,0,.12);
       white-space: nowrap; display: none; z-index: 2; }
.tip .row { display: flex; align-items: center; gap: 6px; }
.tip .row i { width: 12px; height: 2px; background: var(--key); display: inline-block; }
.tip b { font-weight: 600; }
.tip .head { color: var(--text-secondary); margin-bottom: 2px; }
table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 5px 8px; border-bottom: 1px solid var(--grid); }
th:first-child, td:first-child { text-align: left; }
th { color: var(--text-secondary); font-weight: 600; position: sticky; top: 0; background: var(--surface-1); }
.tablewrap { max-height: 360px; overflow: auto; }
.empty { color: var(--muted); font-size: 13px; padding: 24px 0; text-align: center; }
details summary { cursor: pointer; font-weight: 600; margin: 4px 0; }
</style>
</head>
<body>
<main>
  <header>
    <h1 id="title"></h1>
    <span class="status" id="status"></span>
    <span class="sub" id="updated"></span>
  </header>
  <section class="tiles" id="tiles"></section>
  <section class="grid" id="charts"></section>
  <p class="sub" style="font-size:12px;margin:8px 2px 0">Charts are by training step.</p>
  <section class="card" style="margin-top:12px">
    <details open><summary>Every step</summary>
      <div class="tablewrap"><table id="table"></table></div>
    </details>
  </section>
</main>
<script>
const D = /*DATA*/null;
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 3) => v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(d);
const money = (v) => v == null ? "–" : "$" + Number(v).toFixed(2);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls;
  if (text != null) e.textContent = text; return e; };

const steps = D.steps, val = D.validation;
const last = steps[steps.length - 1];
$("title").textContent = "Condition C on Tinker · " + D.tag;
const done = D.stopped && D.stopped !== null;
const statusText = !done ? `running · step ${D.step} of ${D.max_steps ?? "?"}`
  : D.stopped === "finished" ? `finished · ${D.step} steps` : `stopped (${D.stopped}) at step ${D.step}`;
$("status").textContent = statusText;
$("status").className = "status " + (!done ? "run" : D.stopped === "finished" ? "ok" : "stop");
$("updated").textContent = `updated ${D.updated} · reloads every minute`;

// ----- tiles
const secs = steps.map(s => s.seconds).filter(Boolean);
const avgSec = secs.length ? secs.slice(-5).reduce((a, b) => a + b, 0) / Math.min(5, secs.length) : null;
// spend after every step and validation check, in order (a check can come after the step's own record)
const spend = Object.entries([...steps, ...val].reduce((m, r) => (r.cost_estimate != null &&
  (m[r.step] = Math.max(m[r.step] ?? 0, r.cost_estimate)), m), {})).map(([s, c]) => [Number(s), c]).sort((a, b) => a[0] - b[0]);
const spent = spend.length ? spend[spend.length - 1][1] : 0;
const perStep = steps.length >= 2 ? (steps[steps.length - 1].cost_estimate - steps[0].cost_estimate) / (steps.length - 1)
  : (last ? last.cost_estimate : null);
const remaining = D.max_steps && D.step != null ? D.max_steps - D.step : null;
const projected = perStep != null && remaining != null && !done ? spent + perStep * remaining : spent;
const eta = avgSec && remaining && !done ? remaining * avgSec : null;
const best = D.best;
const billedIn = D.billing && Object.values(D.billing.tokens).some(v => v > 0);
const tiles = [
  { hero: true, label: "Best validation Joint F1", value: best ? fmt(best.joint_f1) : "–",
    note: best ? `step ${best.step} · ${best.answered}/${best.rollouts} answered · greedy` : "no check yet" },
  { label: "Latest validation", value: val.length ? fmt(val[val.length - 1].joint_f1) : "–",
    note: val.length ? `step ${val[val.length - 1].step} · step 0 was ${fmt(val[0].joint_f1)}` : "" },
  { label: "Tinker spend (estimate)", value: money(spent),
    note: (D.max_cost ? `cap ${money(D.max_cost)} · ` : "") + "full-rate prefill, so an upper bound" },
  { label: "Tinker billed (measured)", value: billedIn ? money(D.billing.billed_usd) : "–",
    note: !D.billing ? "not fetched yet" : billedIn ? `as of ${D.billing.fetched_at.slice(11, 16)} UTC · lags a few hours`
      : `Tinker's records not in yet (checked ${D.billing.fetched_at.slice(11, 16)} UTC)` },
  { label: "Projected total", value: money(projected),
    note: perStep != null ? `${money(perStep)} per step, ${remaining ?? "?"} steps left` : "after step 2" },
  { label: "Jev spend", value: money(last ? last.jev_cost : null), note: "reranker, OpenRouter" },
  { label: "Time per step", value: avgSec ? `${Math.round(avgSec / 60 * 10) / 10} min` : "–",
    note: eta ? `about ${Math.round(eta / 360) / 10} h to step ${D.max_steps}` : "" },
];
for (const t of tiles) {
  const tile = el("div", "tile" + (t.hero ? " hero" : ""));
  tile.append(el("div", "label", t.label), el("div", "value", t.value), el("div", "note", t.note));
  $("tiles").append(tile);
}

// ----- line charts (one y-axis each; series share the unit)
function niceMax(v) { if (!(v > 0)) return 1; const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p; return 10 * p; }

function lineChart({ title, desc, series, yMax, yFmt = (v) => fmt(v, 2), refs = [] }) {
  const card = el("div", "card");
  card.append(el("h2", null, title), el("div", "desc", desc));
  const live = series.filter(s => s.points.length);
  if (live.length > 1) {
    const lg = el("div", "legend");
    for (const s of live) { const k = el("span", null, s.name); k.style.setProperty("--key", s.color); lg.append(k); }
    card.append(lg);
  }
  const wrap = el("div", "chart"); card.append(wrap);
  if (!live.length) { wrap.append(el("div", "empty", "waiting for data")); $("charts").append(card); return; }
  const W = 520, H = 210, L = 44, R = 64, T = 10, B = 26;
  const xs = live.flatMap(s => s.points.map(p => p[0]));
  const x0 = Math.min(0, ...xs), x1 = Math.max(D.max_steps || 1, ...xs, 1);
  const ymax = yMax ?? niceMax(Math.max(...live.flatMap(s => s.points.map(p => p[1] ?? 0)), ...refs.map(r => r.y)));
  const X = (v) => L + (v - x0) / (x1 - x0) * (W - L - R);
  const Y = (v) => T + (1 - v / ymax) * (H - T - B);
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("role", "img"); svg.setAttribute("aria-label", title);
  const add = (tag, attrs, text) => { const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (text != null) e.textContent = text;
    svg.append(e); return e; };
  for (let i = 0; i <= 4; i++) {
    const v = ymax * i / 4, y = Y(v);
    add("line", { x1: L, x2: W - R, y1: y, y2: y, stroke: i ? "var(--grid)" : "var(--axis)", "stroke-width": 1 });
    add("text", { x: L - 6, y: y + 4, "text-anchor": "end", "font-size": 11, fill: "var(--muted)" }, yFmt(v));
  }
  const ticks = []; const span = x1 - x0; const stepT = span <= 10 ? 1 : span <= 30 ? 5 : 10;
  for (let t = Math.ceil(x0 / stepT) * stepT; t <= x1; t += stepT) ticks.push(t);
  for (const t of ticks) add("text", { x: X(t), y: H - 8, "text-anchor": "middle", "font-size": 11, fill: "var(--muted)" }, t);
  for (const r of refs) {
    add("line", { x1: L, x2: W - R, y1: Y(r.y), y2: Y(r.y), stroke: "var(--muted)", "stroke-width": 1 });
    add("text", { x: W - R + 6, y: Y(r.y) + 4, "font-size": 11, fill: "var(--text-secondary)" }, r.label);
  }
  for (const s of live) {
    const pts = s.points.filter(p => p[1] != null);
    if (pts.length > 1) add("path", { d: pts.map((p, i) => (i ? "L" : "M") + X(p[0]) + " " + Y(p[1])).join(" "),
      fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
    if (s.dots || pts.length === 1) for (const p of pts)
      add("circle", { cx: X(p[0]), cy: Y(p[1]), r: 4, fill: s.color, stroke: "var(--surface-1)", "stroke-width": 2 });
    const e = pts[pts.length - 1];
    if (e) add("text", { x: X(e[0]) + 8, y: Y(e[1]) + 4, "font-size": 11, fill: "var(--text-primary)" }, yFmt(e[1]));
  }
  // hover: crosshair snaps to the nearest step; one tooltip lists every series
  const cross = add("line", { y1: T, y2: H - B, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" });
  const hit = add("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" });
  const tip = el("div", "tip"); wrap.append(svg, tip);
  const allX = [...new Set(xs)].sort((a, b) => a - b);
  const show = (evt) => {
    const box = svg.getBoundingClientRect(); const px = (evt.clientX - box.left) / box.width * W;
    const vx = x0 + (px - L) / (W - L - R) * (x1 - x0);
    const sx = allX.reduce((a, b) => Math.abs(b - vx) < Math.abs(a - vx) ? b : a, allX[0]);
    cross.setAttribute("x1", X(sx)); cross.setAttribute("x2", X(sx)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(el("div", "head", "step " + sx));
    for (const s of live) { const p = s.points.find(q => q[0] === sx); if (!p) continue;
      const row = el("div", "row"); const k = el("i"); k.style.setProperty("--key", s.color);
      row.append(k, el("b", null, yFmt(p[1])), el("span", null, s.name)); tip.append(row); }
    tip.style.display = "block";
    const left = (X(sx) / W) * box.width; tip.style.left = Math.min(left + 12, box.width - tip.offsetWidth) + "px";
    tip.style.top = "8px";
  };
  hit.addEventListener("pointermove", show);
  hit.addEventListener("pointerleave", () => { tip.style.display = "none"; cross.setAttribute("visibility", "hidden"); });
  $("charts").append(card);
}

const S1 = "var(--series-1)", S2 = "var(--series-2)";
const pick = (rows, k, f = (v) => v) => rows.filter(r => r[k] != null).map(r => [r.step, f(r[k])]);
const gateRefs = D.gate && val.length ? [{ y: val[0].joint_f1 + D.gate[1], label: `gate @${D.gate[0]}` }] : [];
lineChart({ title: "Joint F1", desc: "Validation: greedy on the fixed validation questions. Training: the step's sampled rollouts (temperature 1.0).",
  series: [{ name: "validation", color: S1, points: pick(val, "joint_f1"), dots: true },
           { name: "training rollouts", color: S2, points: pick(steps, "joint_f1") }], refs: gateRefs });
lineChart({ title: "Training reward", desc: "Decision-3 reward, mean over the step's rollouts (Joint F1 + 0.05 answer F1 + 0.1 evidence recall).",
  series: [{ name: "reward", color: S1, points: pick(steps, "reward") }] });
lineChart({ title: "Searches per episode", desc: "Limit is 6. Base Qwen3.5 over-searched; fewer searches also means cheaper rollouts.",
  series: [{ name: "validation", color: S1, points: pick(val, "searches"), dots: true },
           { name: "training rollouts", color: S2, points: pick(steps, "searches") }], yMax: 6, yFmt: (v) => fmt(v, 1) });
lineChart({ title: "Share of episodes answered", desc: "Episodes that ended with an answer instead of hitting the turn limit.",
  series: [{ name: "validation", color: S1, points: val.filter(r => r.rollouts).map(r => [r.step, r.answered / r.rollouts]), dots: true },
           { name: "training rollouts", color: S2, points: pick(steps, "answered") }], yMax: 1, yFmt: (v) => Math.round(v * 100) + "%" });
lineChart({ title: "Tinker spend so far (estimate)", desc: "Token counts at list prices, validation included.",
  series: [{ name: "Tinker", color: S1, points: spend }],
  refs: D.max_cost ? [{ y: D.max_cost, label: "cap" }] : [], yFmt: (v) => "$" + fmt(v, v < 10 ? 2 : 0) });
lineChart({ title: "Minutes per step", desc: "Rollouts, training and checkpointing; validation steps take longer.",
  series: [{ name: "minutes", color: S1, points: pick(steps, "seconds", (v) => v / 60) }], yFmt: (v) => fmt(v, 1) });

// ----- table view: every value without hovering
const cols = [["step", "Step", 0], ["joint_f1", "Train Joint F1", 3], ["reward", "Reward", 3], ["searches", "Searches", 2],
  ["answered", "Answered", 2], ["kept_groups", "Informative groups", 0], ["generated_groups", "Questions", 0],
  ["val", "Validation Joint F1", 3], ["cost_estimate", "Tinker $", 2], ["jev_cost", "Jev $", 2], ["seconds", "Seconds", 0]];
const table = $("table"); const head = el("tr");
for (const [, name] of cols) head.append(el("th", null, name)); table.append(head);
const valBy = Object.fromEntries(val.map(r => [r.step, r.joint_f1]));
const rows = [...steps].reverse();
if (val.length && val[0].step === 0) rows.push({ step: 0, cost_estimate: val[0].cost_estimate });
for (const r of rows) { const tr = el("tr");
  for (const [k, , d] of cols) { const v = k === "val" ? valBy[r.step] : r[k]; tr.append(el("td", null, v == null ? "" : fmt(v, d))); }
  table.append(tr); }
</script>
</body>
</html>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--billing", action="store_true", help="refresh billing.json from Tinker first")
    p.add_argument("--all-sessions", action="store_true", help="bill every session since the run started "
                                                               "(runs started before session tagging)")
    p.add_argument("--env-file", default="~/.config/perl/tinker.env")
    args = p.parse_args()
    if args.billing:
        from perl.train.tinker_grpo import load_env_file
        load_env_file(args.env_file)
        run = None if args.all_sessions else _read_json(Path(args.run_dir) / "run_config.json", {}).get("billing_run")
        print(json.dumps(fetch_billing(args.run_dir, run), indent=1))
    print(write_dashboard(args.run_dir))


if __name__ == "__main__":
    main()
