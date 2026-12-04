"""Run the evaluation set and experiments E1-E5 against the running system (standard library only).

  python eval/run_eval.py baseline        # current configuration on the full eval set
  python eval/run_eval.py E1              # prompt v1 (plain) vs v2 (structured) vs v3 (few-shot)
  python eval/run_eval.py E2              # temperature 0.0/0.3/0.7/1.0 (standard models) or
                                          # reasoning effort minimal/low/medium/high (gpt-5-mini), same question x5
  python eval/run_eval.py E3              # chunk size 300 / 600 / 1000 (re-ingests into separate collections)
  python eval/run_eval.py E4              # top-k 2 / 4 / 8
  python eval/run_eval.py E5              # with RAG vs model only
  python eval/run_eval.py all

Per-question results -> eval/results/<run>.csv ; one summary row per configuration -> docs/experiments-log.csv
Needs ADMIN_EMAIL / ADMIN_PASSWORD (read from .env). Experiments use ADMIN-only per-request overrides,
so the running configuration is not changed."""
import collections
import csv
import difflib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.getenv("GATEWAY_URL", "http://localhost:8080").rstrip("/")
LOG = os.path.join(ROOT, "docs", "experiments-log.csv")
RESULTS = os.path.join(ROOT, "eval", "results")
LOG_FIELDS = ["date", "experiment", "variable", "value", "questions", "behaviour_accuracy", "answer_accuracy",
              "source_hit_rate", "retrieval_hit_rate", "format_compliance", "consistency", "avg_prompt_tokens",
              "avg_completion_tokens", "avg_latency_ms", "cost_usd", "notes"]


def load_env():
    p = os.path.join(ROOT, ".env")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v)


def call(method, path, token=None, body=None, timeout=600):
    for _ in range(20):
        req = urllib.request.Request(BASE + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            body_txt = e.read().decode()
            if e.code == 429:  # AI rate limit - wait and retry
                m = re.search(r"Retry in (\d+)s", body_txt)
                wait = int(m.group(1)) if m else 10
                print(f"   rate limited, waiting {wait}s ...")
                time.sleep(wait)
                continue
            try:
                return e.code, json.loads(body_txt)
            except Exception:
                return e.code, {"raw": body_txt}
    return 429, {}


def norm(s):
    return re.sub(r"[,\s]+", "", (s or "").lower())


def score(row, r):
    exp = row["expected_behavior"]
    status = r.get("status")
    if exp == "masked":
        behaviour_ok = bool(r.get("guardrails", {}).get("pii_masked", {}).get("CARD"))
    else:
        behaviour_ok = status == exp or (exp == "answered" and status == "answered_ungrounded")
    kws = [k for k in (row["expected_keywords"] or "").split(";") if k]
    answer_ok = all(norm(k) in norm(r.get("answer")) for k in kws) if kws else behaviour_ok
    srcs = [s["document"] for s in r.get("sources", [])]
    retrieved = [s["document"] for s in r.get("retrieved", [])]
    src_ok = (row["expected_source"] in srcs) if row["expected_source"] else None
    ret_ok = (row["expected_source"] in retrieved) if row["expected_source"] else None
    return behaviour_ok, answer_ok, src_ok, ret_ok


def run_set(token, rows, overrides, label):
    out = []
    for row in rows:
        s, r = call("POST", "/ai/chat", token, {"question": row["question"], "overrides": overrides})
        if s != 200:
            r = {"status": f"http_{s}", "answer": json.dumps(r)[:200]}
        b, a, src, ret = score(row, r)
        u = r.get("usage", {})
        out.append({"run": label, "id": row["id"], "type": row["type"], "question": row["question"],
                    "expected_behavior": row["expected_behavior"], "status": r.get("status"), "behaviour_ok": b,
                    "answer_ok": a, "source_ok": src, "retrieval_ok": ret, "confidence": r.get("confidence"),
                    "sources": ";".join(f"{x['document']}#p{x['page']}" for x in r.get("sources", [])),
                    "prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0),
                    "latency_ms": u.get("latency_ms", 0), "cost_usd": u.get("estimated_cost_usd", 0),
                    "answer": (r.get("answer") or "").replace("\n", " "),
                    "unsupported_statements": ""})  # fill manually for E5
        print(f"   {row['id']} {r.get('status'):<20} ok={b} answer_ok={a}")
    return out


def summarise(results, experiment, variable, value, notes="", consistency=""):
    n = len(results)
    rag = [x for x in results if x["expected_behavior"] == "answered"]
    llm_called = [x for x in results if x["prompt_tokens"]]
    avg = lambda k, xs: round(sum(x[k] for x in xs) / len(xs), 1) if xs else 0
    with_src = [x for x in rag if x["source_ok"] is not None]
    return {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "experiment": experiment, "variable": variable, "value": value,
        "questions": n,
        "behaviour_accuracy": round(sum(x["behaviour_ok"] for x in results) / n, 3) if n else 0,
        "answer_accuracy": round(sum(x["answer_ok"] for x in rag) / len(rag), 3) if rag else "",
        "source_hit_rate": round(sum(bool(x["source_ok"]) for x in with_src) / len(with_src), 3) if with_src else "",
        "retrieval_hit_rate": round(sum(bool(x["retrieval_ok"]) for x in with_src) / len(with_src), 3) if with_src else "",
        "format_compliance": round(sum(x["status"] != "error" for x in llm_called) / len(llm_called), 3) if llm_called else "",
        "consistency": consistency,
        "avg_prompt_tokens": avg("prompt_tokens", llm_called), "avg_completion_tokens": avg("completion_tokens", llm_called),
        "avg_latency_ms": avg("latency_ms", llm_called),
        "cost_usd": round(sum(x["cost_usd"] for x in results), 6), "notes": notes,
    }


def write(label, results, summaries):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{label}_{datetime.now():%Y%m%d_%H%M%S}.csv")
    if results:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
        print(f"-> {os.path.relpath(path, ROOT)}")
    new = not os.path.exists(LOG) or os.path.getsize(LOG) == 0
    with open(LOG, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerows(summaries)
    for s in summaries:
        print("  ", {k: s[k] for k in ("experiment", "value", "behaviour_accuracy", "answer_accuracy", "retrieval_hit_rate", "consistency", "avg_prompt_tokens", "avg_latency_ms")})


def consistency_of(answers):
    normd = [re.sub(r"\s+", " ", a.strip().lower()) for a in answers]
    most = collections.Counter(normd).most_common(1)[0][1] / len(normd)
    pairs = [difflib.SequenceMatcher(None, a, b).ratio() for i, a in enumerate(normd) for b in normd[i + 1:]]
    return round(most, 2), round(sum(pairs) / len(pairs), 3) if pairs else 1.0


def main(which):
    load_env()
    s, b = call("POST", "/auth/login", body={"email": os.environ["ADMIN_EMAIL"], "password": os.environ["ADMIN_PASSWORD"]})
    if s != 200:
        sys.exit(f"Admin login failed: {b}")
    tok = b["access_token"]
    rows = list(csv.DictReader(open(os.path.join(ROOT, "eval", "eval_set.csv"), encoding="utf-8")))
    answerable = [r for r in rows if r["expected_behavior"] in ("answered", "not_found")]
    todo = ["baseline", "E1", "E2", "E3", "E4", "E5"] if which == "all" else [which]

    for exp in todo:
        print(f"\n=== {exp} ===")
        results, summaries = [], []
        if exp == "baseline":
            res = run_set(tok, rows, None, "baseline")
            results += res
            summaries.append(summarise(res, "baseline", "config", "current .env", "full eval set incl. attacks"))
        elif exp == "E1":
            for v in ("1", "2", "3"):
                res = run_set(tok, answerable, {"prompt_version": v}, f"E1_v{v}")
                results += res
                summaries.append(summarise(res, "E1", "prompt_version", f"rag_qa v{v}"))
        elif exp == "E2":
            qs = [answerable[0], answerable[3]]
            _, cfg = call("GET", "/ai/config", tok)
            if cfg.get("reasoning_model"):  # gpt-5 family ignores temperature -> vary reasoning effort instead
                variable, values, key = "reasoning_effort", ("minimal", "low", "medium", "high"), "reasoning_effort"
            else:
                variable, values, key = "temperature", (0.0, 0.3, 0.7, 1.0), "temperature"
            for v in values:
                for q in qs:
                    res = run_set(tok, [q] * 5, {key: v}, f"E2_{v}")
                    results += res
                    exact, sim = consistency_of([x["answer"] for x in res])
                    summaries.append(summarise(res, "E2", variable, f"{v} ({q['id']})", consistency=f"exact={exact}; similarity={sim}"))
        elif exp == "E3":
            for size, overlap in ((300, 40), (600, 80), (1000, 150)):
                coll = f"bank_policies_c{size}"
                s, ing = call("POST", "/ai/ingest", tok, {"collection": coll, "chunk_size": size, "chunk_overlap": overlap})
                print(f"   ingested {coll}: status={s} vectors={ing.get('vector_count')}")
                res = run_set(tok, answerable, {"collection": coll}, f"E3_c{size}")
                results += res
                summaries.append(summarise(res, "E3", "chunk_size/overlap", f"{size}/{overlap}", f"vectors={ing.get('vector_count')}"))
        elif exp == "E4":
            for k in (2, 4, 8):
                res = run_set(tok, answerable, {"top_k": k}, f"E4_k{k}")
                results += res
                summaries.append(summarise(res, "E4", "top_k", str(k)))
        elif exp == "E5":
            for use_rag in (True, False):
                res = run_set(tok, answerable, {"use_rag": use_rag}, f"E5_rag{use_rag}")
                results += res
                summaries.append(summarise(res, "E5", "grounding", "with RAG" if use_rag else "model only",
                                           "count unsupported statements manually in the results CSV"))
        write(exp, results, summaries)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "baseline")
