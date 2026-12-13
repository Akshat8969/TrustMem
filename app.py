"""TrustMem web UI. Run:  python app.py   then open http://127.0.0.1:8000

Uses only the standard library on top of trustmem_v3.py. It stores memories under
its own user id, which is emptied every time the app starts.
"""

from __future__ import annotations

import csv
import json
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", 8000
USER_ID = "trustmem_ui"
LOCK = threading.Lock()  # one model/database request at a time

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TrustMem</title>
<style>
:root{--bg:#f3f5f9;--card:#fff;--ink:#17233c;--mute:#59657a;--line:#d7deea;--accent:#2a4fd0;--yes:#0d6e4e;--yesbg:#e6f5ee;--no:#8f4b00;--nobg:#fff2df;--mark:#ffe58a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Segoe UI",system-ui,sans-serif}
header{background:var(--ink);color:#fff;padding:26px 20px}
header div,main{max-width:1120px;margin:auto}
h1{margin:0;font:700 2.1rem/1.1 Georgia,serif}
header p{margin:6px 0 0;color:#c7d0e4}
main{padding:22px 20px 40px;display:grid;grid-template-columns:minmax(0,2fr) minmax(0,3fr);gap:20px;align-items:start}
.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px}
.wide{grid-column:1/-1}
h2{font-size:1.1rem;margin:0 0 10px}
ol{margin:0;padding-left:20px}
.hint{color:var(--mute);font-size:.9rem;margin:8px 0 0}
textarea,input{width:100%;font:inherit;color:inherit;border:1px solid var(--line);border-radius:8px;padding:10px 12px;background:#fff}
textarea{min-height:280px;resize:vertical}
button{font:inherit;font-weight:600;border:1px solid var(--accent);background:var(--accent);color:#fff;border-radius:8px;padding:8px 16px;cursor:pointer}
button.plain{background:#fff;color:var(--accent)}
button.chip{background:#fff;color:var(--ink);border-color:var(--line);font-weight:400;font-size:.88rem;border-radius:20px;padding:4px 12px;text-align:left}
button:disabled{opacity:.5;cursor:wait}
:focus-visible{outline:3px solid #f2a100;outline-offset:2px}
.row{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.row input{flex:1;width:auto;min-width:180px}
#result:not(:empty){margin-top:18px}
.verdict{background:var(--yesbg);border-radius:10px;padding:16px 18px}
.verdict.no{background:var(--nobg)}
.verdict b{color:var(--yes)}.verdict.no b{color:var(--no)}
.answer{font:1.45rem/1.4 Georgia,serif;margin:6px 0}
.source{border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin-top:8px}
.source small{color:var(--mute)}
mark{background:var(--mark);color:inherit}
details{margin-top:8px}summary{cursor:pointer;color:var(--mute)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%}
th,td{border-top:1px solid var(--line);padding:8px 10px;text-align:left}
@media(max-width:760px){main{grid-template-columns:minmax(0,1fr)}}
</style></head><body>
<header><div><h1>TrustMem</h1><p>A memory assistant that shows its evidence and can say it does not know.</p></div></header>
<main>
<section class="panel wide">
  <h2>How to use</h2>
  <ol>
    <li>Add facts, one per line, or press <strong>Use sample facts</strong>.</li>
    <li>Press <strong>Load memories</strong>. This replaces the memories loaded before.</li>
    <li>Type a question and press <strong>Ask</strong>. Read the answer and check its sources.</li>
  </ol>
</section>
<section class="panel">
  <h2>Memories</h2>
  <textarea id="facts" aria-label="Memories, one per line" placeholder="Priya joined the robotics club in June 2025."></textarea>
  <div class="row"><button id="load">Load memories</button><button id="sample" class="plain">Use sample facts</button></div>
  <p class="hint" id="loaded" role="status">No memories loaded yet.</p>
</section>
<section class="panel">
  <h2>Ask a question</h2>
  <div class="row"><input id="q" aria-label="Question" placeholder="Ask about your memories"><button id="ask">Ask</button></div>
  <p class="hint">Examples for the sample facts:</p>
  <div class="row" id="examples"></div>
  <div id="result" aria-live="polite"></div>
</section>
<section class="panel wide">
  <h2>How well it performs</h2>
  <div id="bench" class="scroll"></div>
</section>
</main>
<script>
const $ = id => document.getElementById(id);
const el = (tag, text, cls) => { const n = document.createElement(tag); if (text) n.textContent = text; if (cls) n.className = cls; return n; };
const STOP = new Set("the and for are was were has have had his her their with that this from did does not she him they what when".split(" "));
const words = t => t.toLowerCase().match(/[a-z0-9]+/g) || [];

async function call(path, body) {
  const res = await fetch(path, body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {});
  const data = await res.json();
  if (!res.ok) throw new Error(data.error);
  return data;
}
async function busy(fn, out) {
  const buttons = document.querySelectorAll("button");
  buttons.forEach(b => b.disabled = true);
  out.textContent = "Working...";
  try { await fn(); } catch (e) { out.textContent = "Could not finish: " + e.message; }
  buttons.forEach(b => b.disabled = false);
}
function marked(text, answer) {
  const hits = new Set(words(answer).filter(w => (w.length > 2 || /^\\d+$/.test(w)) && !STOP.has(w)));
  const p = el("div");
  text.split(/([A-Za-z0-9]+)/).forEach(part => p.append(hits.has(part.toLowerCase()) ? el("mark", part) : part));
  return p;
}
function show(r) {
  const card = el("div", "", "verdict" + (r.abstained ? " no" : ""));
  card.append(el("b", r.abstained ? "Declined to answer" : "Answered"), el("div", r.answer, "answer"),
    el("div", r.reason + (r.rescued ? " (found on a second try)" : "") + ". Took " + (r.latency_ms / 1000).toFixed(2) + " s."));
  const scores = Object.entries(r.signals).map(([k, v]) => k.replace("_", " ") + ": " + v.toFixed(2)).join(", ");
  if (scores) { const d = el("details"); d.append(el("summary", "Technical scores"), el("div", scores)); card.append(d); }
  $("result").replaceChildren(card);
  if (r.abstained || !r.sources.length) return;
  $("result").append(el("p", "Sources, best first. Highlighted words also appear in the answer.", "hint"));
  r.sources.forEach(s => {
    const item = el("div", "", "source");
    item.append(marked(s.text, r.answer), el("small", "Relevance " + s.rerank_score.toFixed(2) + ", overlap " + Math.round(s.overlap * 100) + "%"));
    $("result").append(item);
  });
}
$("load").onclick = () => busy(async () => {
  const r = await call("/load", {facts: $("facts").value});
  $("loaded").textContent = r.count + " memories loaded. Now ask a question.";
  $("result").replaceChildren();
}, $("loaded"));
const ask = () => { if (!$("ask").disabled && $("q").value.trim()) busy(async () => show(await call("/ask", {question: $("q").value})), $("result")); };
$("ask").onclick = ask;
$("q").onkeydown = e => { if (e.key === "Enter") ask(); };
$("sample").onclick = () => busy(async () => {
  $("facts").value = (await call("/sample")).facts;
  $("loaded").textContent = "Sample facts added. Press Load memories.";
}, $("loaded"));
["When did Caroline go to the LGBTQ support group?", "Why is Martin Mark considering a career change?", "What is Martin's blood type?"].forEach(text => {
  const b = el("button", text, "chip");
  b.onclick = () => { $("q").value = text; ask(); };
  $("examples").append(b);
});
call("/benchmark").then(b => {
  const values = Object.fromEntries(b.rows.map(r => [r[0], r[1]]));
  const names = ["Raw", "Retrieval only", "TrustMem"].filter(n => n + " accuracy" in values);
  if (!names.length) { $("bench").textContent = b.source; return; }
  const table = el("table"), head = el("tr");
  ["Measure", ...names.map(n => n === "Raw" ? "Baseline" : n)].forEach(t => head.append(el("th", t)));
  table.append(head);
  [["hallucination rate", "Wrong answers (lower is better)"], ["accuracy", "Accuracy"], ["coverage", "Questions answered"], ["selective accuracy", "Correct when it answers"]].forEach(([key, label]) => {
    const tr = el("tr");
    tr.append(el("td", label));
    names.forEach(n => { const v = parseFloat(values[n + " " + key]); tr.append(el("td", Number.isFinite(v) ? Math.round(v * 100) + "%" : "n/a")); });
    table.append(tr);
  });
  $("bench").append(table, el("p", b.source + ". TrustMem gives fewer wrong answers partly by declining more questions.", "hint"));
});
</script></body></html>"""


def benchmark() -> dict:
    """Show the newest benchmark file that exists; numbers are never typed in by hand."""
    for name in ("results/v3/summary_v3.csv", "results/v2/benchmark_summary_v2.csv"):
        path = ROOT / name
        if path.exists():
            with open(path, newline="", encoding="utf-8-sig") as handle:
                return {"source": f"From {name}", "rows": list(csv.reader(handle))}
    return {"source": "No benchmark file found. Run evaluate_v3.py first.", "rows": []}


def make_handler(tm):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: dict, status: int = 200) -> None:
            self._send(status, json.dumps(data).encode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, PAGE.encode("utf-8"), "text/html")
            elif self.path == "/sample":
                from main import SAMPLE_FACTS

                self._json({"facts": "\n".join(f["text"] for f in SAMPLE_FACTS)})
            elif self.path == "/benchmark":
                self._json(benchmark())
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            # JSON only, so other websites cannot post to this local server
            if self.headers.get("Content-Type") != "application/json":
                return self._json({"error": "JSON required"}, 415)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                with LOCK:
                    if self.path == "/load":
                        facts = [line.strip() for line in body["facts"].splitlines() if line.strip()]
                        if not facts:
                            raise ValueError("write at least one fact first")
                        tm.clear()
                        for fact in facts:
                            tm.add(fact)
                        self._json({"count": len(facts)})
                    elif self.path == "/ask":
                        self._json(asdict(tm.ask(body["question"])))
                    else:
                        self._json({"error": "not found"}, 404)
            except Exception as exc:  # show provider/model errors in the page
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    return Handler


def main() -> None:
    from trustmem_v3 import TrustMemV3

    print("Loading models...")
    tm = TrustMemV3(user_id=USER_ID)
    server = ThreadingHTTPServer((HOST, PORT), make_handler(tm))
    tm.clear()
    print(f"Open http://{HOST}:{PORT}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()