"""Live progress page for a test-set evaluation (perl.train.tinker_eval): <run>/dashboard.html.

Shows questions done, spend, and the run's scores by question type next to other conditions' scores on exactly the
same questions, with the paired difference to a reference condition. The test file is sorted by dataset, so the
overall running mean drifts as the harder MuSiQue questions arrive; the per-type rows do not.

  python -m perl.train.tinker_eval_dashboard runs/tinker-eval/<tag> --name A \\
      --compare C=runs/tinker-eval/c-qwen35-step10-test/predictions.jsonl \\
      --compare B=runs/eval/b-qwen35-test/predictions.jsonl --reference C --watch
"""

import argparse
import json
import random
import re
import time
from pathlib import Path
from statistics import mean

TYPES = ("HotpotQA", "MuSiQue 2-hop", "MuSiQue 3-hop", "MuSiQue 4-hop")


def question_type(record):
    if record["source"] == "hotpotqa":
        return "HotpotQA"
    match = re.match(r"musique_(\d)hop", record["id"])
    return f"MuSiQue {match.group(1)}-hop" if match else "MuSiQue"


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def paired_ci(diffs, rounds=2000, seed=0):
    """95% bootstrap interval of the mean paired difference."""
    if len(diffs) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(mean(diffs[rng.randrange(len(diffs))] for _ in diffs) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def build(run_dir, name, compare, reference, gold_path, total=None):
    """The dashboard's data: progress, spend, and per-type scores for the run and each compared condition."""
    from perl.eval import score

    run = Path(run_dir)
    gold = {r["id"]: r for r in read_jsonl(gold_path)}
    done = read_jsonl(run / "predictions.jsonl")
    state = json.loads((run / "state.json").read_text()) if (run / "state.json").exists() else {}
    others = {label: {p["id"]: p for p in read_jsonl(path)} for label, path in compare.items()}
    rows = {name: {}, **{label: {} for label in others}}
    scored = {label: {} for label in rows}
    for pred in done:
        g = gold[pred["id"]]
        scored[name][pred["id"]] = score(pred, g)
        for label, preds in others.items():
            if pred["id"] in preds:
                scored[label][pred["id"]] = score(preds[pred["id"]], g)
    ids = [p["id"] for p in done]
    groups = {t: [i for i in ids if question_type(gold[i]) == t] for t in TYPES}
    groups["All done so far"] = ids
    table = []
    for group, members in groups.items():
        if not members:
            continue
        row = {"group": group, "n": len(members), "total": sum(question_type(g) == group for g in gold.values())
               if group in TYPES else len(gold)}
        for label in rows:
            have = [i for i in members if i in scored[label]]
            row[label] = {k: mean(scored[label][i][k] for i in have) for k in ("joint_f1", "joint_em")} if have else None
        if reference in scored:
            diffs = [scored[name][i]["joint_f1"] - scored[reference][i]["joint_f1"]
                     for i in members if i in scored[reference]]
            row["diff"] = mean(diffs) if diffs else None
            row["ci"] = paired_ci(diffs)
        table.append(row)
    prices = {"prefill": 0.33, "sample": 1.005, "train": 0.737}
    tokens = state.get("tokens", {})
    return {"name": name, "reference": reference, "labels": [name, *others], "table": table,
            "done": len(done), "total": total or len(gold), "seconds": state.get("seconds", 0),
            "cost": sum(tokens.get(k, 0) * p for k, p in prices.items()) / 1e6, "jev": state.get("jev_cost", 0.0),
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "run": run.name,
            "complete": (run / "summary.json").exists() and json.loads((run / "summary.json").read_text()).get("complete")}


def write(run_dir, data):
    payload = json.dumps(data).replace("</", "<\\/")
    out = Path(run_dir) / "dashboard.html"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(PAGE.replace("/*DATA*/null", payload), encoding="utf-8")
    tmp.replace(out)
    return out


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="60">
<title>Test eval progress</title>
<style>
:root { color-scheme: light; --page:#f9f9f7; --surface-1:#fcfcfb; --text-primary:#0b0b0b; --text-secondary:#52514e;
  --muted:#898781; --grid:#e1e0d9; --border:rgba(11,11,11,0.10); --series-1:#2a78d6; --good:#006300; --critical:#d03b3b; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) { color-scheme: dark; --page:#0d0d0d;
  --surface-1:#1a1a19; --text-primary:#f0efec; --text-secondary:#c3c2b7; --muted:#898781; --grid:#2c2c2a;
  --border:rgba(255,255,255,0.10); --series-1:#3987e5; --good:#0ca30c; --critical:#e66767; } }
:root[data-theme="dark"] { color-scheme: dark; --page:#0d0d0d; --surface-1:#1a1a19; --text-primary:#f0efec;
  --text-secondary:#c3c2b7; --muted:#898781; --grid:#2c2c2a; --border:rgba(255,255,255,0.10); --series-1:#3987e5;
  --good:#0ca30c; --critical:#e66767; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--text-primary); font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 20px; margin: 0 0 4px; font-weight: 600; }
.sub { color: var(--text-secondary); margin-bottom: 16px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }
.tile, .card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.tile .label { color: var(--text-secondary); font-size: 13px; }
.tile .value { font-size: 26px; font-weight: 600; margin-top: 2px; }
.tile .note { color: var(--muted); font-size: 12px; margin-top: 4px; }
.bar { height: 8px; background: var(--grid); border-radius: 4px; margin-top: 8px; overflow: hidden; }
.bar > div { height: 100%; background: var(--series-1); border-radius: 4px; }
.card h2 { font-size: 14px; margin: 0 0 2px; font-weight: 600; }
.card .desc { color: var(--text-secondary); font-size: 12px; margin-bottom: 8px; }
.tablewrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 6px 8px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--text-secondary); font-weight: 600; }
tr.total td { font-weight: 600; }
.pos { color: var(--good); } .neg { color: var(--critical); }
</style>
</head>
<body>
<main>
  <h1 id="title"></h1>
  <div class="sub" id="sub"></div>
  <section class="tiles" id="tiles"></section>
  <section class="card">
    <h2>Joint F1 by question type, on the same questions</h2>
    <div class="desc" id="desc"></div>
    <div class="tablewrap"><table id="table"></table></div>
  </section>
</main>
<script>
const D = /*DATA*/null;
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const f3 = (v) => v == null ? "–" : v.toFixed(3);
$("title").textContent = `Test-set evaluation · ${D.name} (${D.run})`;
$("sub").textContent = `${D.complete ? "finished" : "running"} · updated ${D.updated} · reloads every minute`;
const pct = D.total ? D.done / D.total : 0;
const perQ = D.done ? D.seconds / D.done : null;
const eta = perQ && !D.complete ? (D.total - D.done) * perQ : null;
const tiles = [
  ["Questions done", `${D.done} / ${D.total}`, eta ? `about ${Math.round(eta / 60)} min to go` : (D.complete ? "complete" : ""), pct],
  ["Tinker spend (estimate)", "$" + D.cost.toFixed(2), D.done ? `$${(D.cost / D.done * 100).toFixed(2)} per 100 questions, full-rate` : ""],
  ["Jev spend", "$" + D.jev.toFixed(2), "reranker, OpenRouter"],
];
const all = D.table.find(r => r.group === "All done so far");
if (all && all.diff != null) tiles.push([`${D.name} − ${D.reference}, Joint F1 so far`, (all.diff >= 0 ? "+" : "") + all.diff.toFixed(3),
  all.ci ? `95% CI ${all.ci[0].toFixed(3)} to ${all.ci[1].toFixed(3)} (paired, ${all.n} questions)` : ""]);
for (const [label, value, note, frac] of tiles) {
  const t = el("div", "tile"); t.append(el("div", "label", label), el("div", "value", value), el("div", "note", note));
  if (frac != null) { const b = el("div", "bar"); const i = el("div"); i.style.width = (frac * 100).toFixed(1) + "%"; b.append(i); t.append(b); }
  $("tiles").append(t);
}
$("desc").textContent = `Every condition is scored on exactly the questions ${D.name} has finished. The test file is sorted by dataset, so read the per-type rows; the overall row shifts as harder MuSiQue questions arrive. Paired difference and 95% bootstrap interval against ${D.reference}.`;
const head = el("tr"); head.append(el("th", null, "Question type"), el("th", null, "Done"));
for (const l of D.labels) head.append(el("th", null, l));
head.append(el("th", null, `${D.name} − ${D.reference}`), el("th", null, "95% CI"));
$("table").append(head);
for (const r of D.table) {
  const tr = el("tr", r.group === "All done so far" ? "total" : null);
  tr.append(el("td", null, r.group), el("td", null, `${r.n} / ${r.total}`));
  for (const l of D.labels) tr.append(el("td", null, r[l] ? f3(r[l].joint_f1) : "–"));
  const d = el("td", r.diff == null ? null : r.diff >= 0 ? "pos" : "neg", r.diff == null ? "–" : (r.diff >= 0 ? "+" : "") + r.diff.toFixed(3));
  tr.append(d, el("td", null, r.ci ? `${r.ci[0].toFixed(3)} to ${r.ci[1].toFixed(3)}` : "–"));
  $("table").append(tr);
}
</script>
</body>
</html>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--name", required=True)
    p.add_argument("--compare", action="append", default=[], help="LABEL=predictions.jsonl")
    p.add_argument("--reference", default=None)
    p.add_argument("--gold", default="data/processed/test.jsonl")
    p.add_argument("--watch", action="store_true", help="rewrite every 60 s until the evaluation is complete")
    args = p.parse_args()
    compare = dict(item.split("=", 1) for item in args.compare)
    while True:
        data = build(args.run_dir, args.name, compare, args.reference, args.gold)
        print(write(args.run_dir, data), data["done"], flush=True)
        if not args.watch or data["complete"]:
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
