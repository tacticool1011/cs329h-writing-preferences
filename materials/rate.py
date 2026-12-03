"""Rate formality and warmth in the browser instead of in the CSV files.

    python materials/rate.py --rater 1      # Elvin
    python materials/rate.py --rater 2      # Andrew

then open http://localhost:8329. The page shows one text at a time, the 64
drafts and the participants' emails mixed in a random order of your own. Every
click is saved at once into your columns (formality_rN, warmth_rN) of
materials/drafts.csv and study_data/writing.csv, so you can stop and come back
whenever you like.

The page never shows the other rater's scores, and the drafts appear on their
own rather than as pairs, so each rating is independent. The server only
listens on this computer, so participants' emails do not leave it.

When both raters are done, run materials/import_responses.py again so
study_data gets the rated copy of drafts.csv.
"""

import argparse
import csv
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import random
import re

from build_drafts_csv import parse

HERE = Path(__file__).parent
FEATURES = ("formality", "warmth")


def writing_prompts():
    prompts = {}
    for line in (HERE / "situations.md").read_text().splitlines():
        row = re.match(r"^\| (W\d) \| \w+ \| (.*) \|\s*$", line)
        if row:
            prompts[row[1]] = row[2]
    return prompts


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class Store:
    """The texts to rate and where each rating is saved."""

    def __init__(self, rater, drafts_md, drafts_csv, writing_csv):
        self.rater = rater
        self.files = {"draft": drafts_csv, "email": writing_csv}
        texts = {(row["pair_id"], row["side"]): row for row in parse(drafts_md)}
        self.items = []
        for row in read_csv(drafts_csv)[1]:
            source = texts[(row["pair_id"], row["side"])]
            self.items.append({"key": f"draft|{row['pair_id']}|{row['side']}",
                               "context": source["title"], "text": source["text"]})
        if writing_csv.exists():
            prompts = writing_prompts()
            for row in read_csv(writing_csv)[1]:
                self.items.append({"key": f"email|{row['email_id']}",
                                   "context": prompts.get(row["scenario"], row["scenario"]),
                                   "text": row["text"]})
        else:
            print(f"{writing_csv} not found, so only the drafts are shown. "
                  "Run materials/import_responses.py first to rate the emails too.")
        random.Random(f"rater-{rater}").shuffle(self.items)

    def locate(self, key):
        kind, *ids = key.split("|")
        path = self.files[kind]
        fields, rows = read_csv(path)
        if kind == "draft":
            match = [r for r in rows if (r["pair_id"], r["side"]) == tuple(ids)]
        else:
            match = [r for r in rows if r["email_id"] == ids[0]]
        if len(match) != 1:
            raise KeyError(key)
        return path, fields, rows, match[0]

    def listing(self):
        """Every item with this rater's current scores, read fresh from disk."""
        scores = {}
        for kind, path in self.files.items():
            if not path.exists():
                continue
            for row in read_csv(path)[1]:
                key = (f"draft|{row['pair_id']}|{row['side']}" if kind == "draft"
                       else f"email|{row['email_id']}")
                scores[key] = {f: row.get(f"{f}_r{self.rater}", "") for f in FEATURES}
        return [{**item, **scores.get(item["key"], {})} for item in self.items]

    def save(self, key, feature, value):
        if feature not in FEATURES or value not in ("", "1", "2", "3", "4", "5"):
            raise ValueError("bad rating")
        path, fields, rows, row = self.locate(key)
        row[f"{feature}_r{self.rater}"] = value
        write_csv(path, fields, rows)


def handler(store):
    page = PAGE.replace("__RATER__", str(store.rater)).encode()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, page, "text/html; charset=utf-8")
            elif self.path == "/items":
                self.reply(200, json.dumps(store.listing()).encode())
            else:
                self.reply(404, b"{}")

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                store.save(body["key"], body["feature"], str(body["value"]))
                self.reply(200, b"{}")
            except (KeyError, ValueError) as error:
                self.reply(400, json.dumps({"error": str(error)}).encode())

        def log_message(self, *args):
            pass

    return Handler


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rater __RATER__</title>
<style>
:root { --bg:#f7f6f3; --card:#fff; --ink:#1d1d1f; --muted:#6b6b70; --line:#dcdad5;
        --accent:#2f5bd3; --accent-ink:#fff; --done:#2e7d4f; }
@media (prefers-color-scheme: dark) { :root { --bg:#161618; --card:#202023; --ink:#ececee;
        --muted:#9a9aa2; --line:#36363b; --accent:#7d9bff; --accent-ink:#0e0e10; --done:#5fc28a; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.5 system-ui, sans-serif; }
main { max-width:1100px; margin:0 auto; padding:20px 16px 40px; display:grid;
       grid-template-columns:minmax(0,1fr) 300px; gap:24px; }
@media (max-width:820px) { main { grid-template-columns:1fr; } }
header { grid-column:1/-1; display:flex; align-items:center; gap:16px; flex-wrap:wrap; }
h1 { font-size:18px; margin:0; }
.bar { flex:1; min-width:160px; height:8px; background:var(--line); border-radius:4px; overflow:hidden; }
.bar div { height:100%; background:var(--done); width:0; transition:width .2s; }
.count { color:var(--muted); font-variant-numeric:tabular-nums; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:20px 24px; }
.context { color:var(--muted); font-size:14px; margin-bottom:12px; }
.text { white-space:pre-wrap; font-size:17px; line-height:1.6; min-height:200px; }
.scales { margin-top:20px; display:grid; gap:14px; }
.scale label { display:block; font-weight:600; margin-bottom:6px; }
.scale label span { font-weight:400; color:var(--muted); font-size:14px; }
.buttons { display:flex; gap:8px; }
.buttons button { flex:1; padding:10px 0; font-size:17px; border:1px solid var(--line);
                  background:var(--bg); color:var(--ink); border-radius:8px; cursor:pointer; }
.buttons button.on { background:var(--accent); color:var(--accent-ink); border-color:var(--accent); }
.active label { color:var(--accent); }
nav { display:flex; gap:8px; margin-top:20px; }
nav button { padding:8px 14px; border:1px solid var(--line); background:var(--card); color:var(--ink);
             border-radius:8px; cursor:pointer; font-size:15px; }
aside { font-size:14px; }
aside h2 { font-size:15px; margin:0 0 6px; }
aside dl { margin:0 0 16px; } aside dt { font-weight:600; } aside dd { margin:0 0 6px; color:var(--muted); }
kbd { border:1px solid var(--line); border-radius:4px; padding:0 4px; font-size:13px; }
.saved { color:var(--done); font-size:14px; margin-left:auto; }
</style></head>
<body><main>
<header><h1>Rater __RATER__</h1><div class="bar"><div id="bar"></div></div>
<span class="count" id="count"></span></header>
<section>
  <div class="card">
    <div class="context" id="context"></div>
    <div class="text" id="text"></div>
  </div>
  <div class="scales">
    <div class="scale" id="s-formality"><label>Formality <span>1 texting · 3 neutral · 5 very formal</span></label><div class="buttons"></div></div>
    <div class="scale" id="s-warmth"><label>Warmth <span>1 transactional · 3 courteous · 5 warm, personal</span></label><div class="buttons"></div></div>
  </div>
  <nav><button id="prev">← Previous</button><button id="next">Next →</button>
  <button id="unrated">Next unrated</button><span class="saved" id="saved"></span></nav>
</section>
<aside>
  <h2>Formality</h2><dl>
  <dt>1</dt><dd>Texting register: lowercase, fragments, slang, emoticons.</dd>
  <dt>3</dt><dd>Neutral and polite: "Hi Maya," contractions fine.</dd>
  <dt>5</dt><dd>"Dear …," full sentences, no contractions, formal closing and full name.</dd></dl>
  <h2>Warmth</h2><dl>
  <dt>1</dt><dd>Purely transactional, no pleasantries or thanks.</dd>
  <dt>3</dt><dd>Courteous: a brief thanks or well wish.</dd>
  <dt>5</dt><dd>Personal and appreciative: care, gratitude or enthusiasm.</dd></dl>
  <p>2 and 4 are fine for in between.</p>
  <h2>Keys</h2>
  <p><kbd>1</kbd>–<kbd>5</kbd> rate formality, then warmth; the next unrated text opens once both are set.
  <kbd>←</kbd> <kbd>→</kbd> move. <kbd>Tab</kbd> switches the scale being rated.</p>
</aside>
</main>
<script>
const features = ["formality", "warmth"];
let items = [], index = 0, active = 0;
const $ = id => document.getElementById(id);

for (const f of features) {
  const box = document.querySelector(`#s-${f} .buttons`);
  for (let v = 1; v <= 5; v++) {
    const b = document.createElement("button");
    b.textContent = v;
    b.onclick = () => rate(f, String(v));
    box.appendChild(b);
  }
}

function rated(item) { return features.every(f => item[f]); }

function show() {
  const item = items[index];
  $("context").textContent = `${index + 1} of ${items.length} · ${item.context}`;
  $("text").textContent = item.text;
  for (const [k, f] of features.entries()) {
    const scale = $(`s-${f}`);
    scale.classList.toggle("active", k === active);
    scale.querySelectorAll("button").forEach((b, i) =>
      b.classList.toggle("on", item[f] === String(i + 1)));
  }
  const done = items.filter(rated).length;
  $("count").textContent = `${done} / ${items.length} rated`;
  $("bar").style.width = `${100 * done / items.length}%`;
}

function go(i) { index = (i + items.length) % items.length; active = 0; show(); window.scrollTo(0, 0); }

function nextUnrated() {
  for (let step = 1; step <= items.length; step++) {
    const i = (index + step) % items.length;
    if (!rated(items[i])) return go(i);
  }
  $("saved").textContent = "Everything is rated.";
}

async function rate(feature, value) {
  const item = items[index];
  const response = await fetch("/rate", { method: "POST",
    body: JSON.stringify({ key: item.key, feature, value }) });
  if (!response.ok) { $("saved").textContent = "Not saved. Is the server still running?"; return; }
  item[feature] = value;
  $("saved").textContent = "Saved";
  active = features.indexOf(feature) + 1;
  if (active >= features.length) { active = 0; show(); if (rated(item)) setTimeout(nextUnrated, 250); }
  else show();
}

document.addEventListener("keydown", e => {
  if (e.key >= "1" && e.key <= "5") rate(features[active], e.key);
  else if (e.key === "ArrowRight") go(index + 1);
  else if (e.key === "ArrowLeft") go(index - 1);
  else if (e.key === "Tab") { e.preventDefault(); active = (active + 1) % features.length; show(); }
});
$("prev").onclick = () => go(index - 1);
$("next").onclick = () => go(index + 1);
$("unrated").onclick = nextUnrated;

fetch("/items").then(r => r.json()).then(data => {
  items = data;
  const first = items.findIndex(i => !rated(i));
  go(first < 0 ? 0 : first);
});
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rater", type=int, choices=(1, 2), required=True)
    parser.add_argument("--port", type=int, default=8329)
    parser.add_argument("--drafts", type=Path, default=HERE / "drafts.md")
    parser.add_argument("--drafts-csv", type=Path, default=HERE / "drafts.csv")
    parser.add_argument("--writing", type=Path, default=Path("study_data/writing.csv"))
    args = parser.parse_args()
    store = Store(args.rater, args.drafts, args.drafts_csv, args.writing)
    done = sum(1 for item in store.listing() if all(item[f] for f in FEATURES))
    print(f"Rater {args.rater}: {done} of {len(store.items)} texts rated. "
          f"Open http://localhost:{args.port} and press Ctrl+C here when you are done.")
    try:
        HTTPServer(("127.0.0.1", args.port), handler(store)).serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your ratings are already saved.")


if __name__ == "__main__":
    main()
