"""
Run the governance-regime benchmark and write one JSON line per run.

    export OPENAI_API_KEY=sk-...
    python experiments/run_experiments.py --reps 5 --judge-model gpt-4.1

The script is resumable: runs already in the output file are skipped.
`--mock` swaps in a fake LLM so the pipeline can be tested for free; mock
results are written to a separate file and must never be reported.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regimes import DEFAULT_MODEL, LLM, REGIMES, WORKERS, generate_metadata, safe_run_once  # noqa: E402
from tasks import DATASET_INFO, FAULTS, TASKS, load_datasets, make_fault_case  # noqa: E402
from judge import judge  # noqa: E402
import compat  # noqa: E402


# --------------------------------------------------------------------------
# Mock client (pipeline testing only)
# --------------------------------------------------------------------------
class _MockCompletions:
    def create(self, model, messages, **kw):
        sys_msg = messages[0]["content"]
        rnd = random.Random(hash(messages[-1]["content"]) ^ random.getrandbits(16))
        if "strict, impartial reviewer" in sys_msg:
            c = {"correctness": rnd.randint(2, 5), "completeness": rnd.randint(2, 5),
                 "clarity": rnd.randint(2, 5),
                 "insights": {k: rnd.randint(0, 3) for k in
                              ["descriptive", "distributional", "relational", "outlier", "visual"]},
                 "rationale": "mock"}
            text = json.dumps(c)
        elif "Python data scientist" in sys_msg:
            text = "```python\nresult_df = df.head(5)\n```"
        elif "visualization expert" in sys_msg:
            text = "```python\nfig = px.histogram(df, x=df.columns[0])\n```"
        elif "expert data analyst" in sys_msg:
            text = "The data shows a clear pattern."
        elif "planning assistant" in sys_msg:
            seq = rnd.sample(WORKERS, rnd.randint(1, 3))
            text = json.dumps({"worker_sequence": seq, "parameters": {
                w: {"df_source": "original" if i == 0 else seq[0]} for i, w in enumerate(seq)}})
        elif "expert scores" in sys_msg:
            text = json.dumps({"scores": {w: round(rnd.random(), 2) for w in WORKERS},
                               "co_workers": {w: rnd.sample([x for x in WORKERS if x != w], rnd.randint(0, 2))
                                              for w in WORKERS}})
        elif "meaningfully contribute" in sys_msg:
            text = rnd.choice(["yes", "no", "yes"])
        else:
            text = json.dumps({"columns": {}, "description": "mock"})
        usage = SimpleNamespace(prompt_tokens=rnd.randint(200, 1500), completion_tokens=rnd.randint(10, 400))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=usage)


class MockClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=_MockCompletions())


# --------------------------------------------------------------------------
def build_jobs(datasets, reps, include_faults):
    jobs = []
    for t in TASKS:
        for regime in REGIMES:
            for r in range(reps):
                jobs.append({"kind": "clean", "dataset": t.dataset, "task_id": t.task_id,
                             "tier": t.tier, "fault": "none", "regime": regime, "rep": r})
    if include_faults:
        for ds in datasets:
            for f in FAULTS:
                for regime in REGIMES:
                    for r in range(reps):
                        jobs.append({"kind": "fault", "dataset": ds, "task_id": f"{ds}-{f.fault_id}",
                                     "tier": "fault", "fault": f.fault_id, "regime": regime, "rep": r})
    return jobs


def key(j):
    return f"{j['task_id']}|{j['regime']}|{j['rep']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=list(compat.PROVIDERS), default="openai",
                    help="openai | gemini (free tier) | ollama (local, free)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--model", default=None, help="agent model (default depends on provider; the app uses gpt-4o)")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--rpm", type=float, default=0, help="max requests per minute (e.g. 8 for a free tier)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="agent temperature; default None = API default, as in the app")
    ap.add_argument("--no-faults", action="store_true")
    ap.add_argument("--workers", type=int, default=4, help="parallel runs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only the first N jobs (smoke test)")
    a = ap.parse_args()

    here = Path(__file__).resolve().parent
    out = Path(a.out) if a.out else here / "results" / ("runs_MOCK.jsonl" if a.mock else "runs.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    prov = compat.PROVIDERS[a.provider]
    a.model_given, a.judge_given = a.model is not None, a.judge_model is not None
    a.model = a.model or prov["model"]
    a.judge_model = a.judge_model or prov["judge"]
    if a.rpm:
        compat.MIN_INTERVAL[0] = 60.0 / a.rpm
    if a.mock:
        make_client = MockClient
    else:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(here.parent / ".env")
        api_key = os.getenv(prov["key_env"]) if prov["key_env"] else "ollama"
        if not api_key:
            sys.exit(f"Set {prov['key_env']} (or put it in .env at the repository root).")
        make_client = lambda: OpenAI(api_key=api_key, base_url=prov["base_url"], timeout=120)  # noqa: E731
        if a.provider == "gemini" and not a.model_given:
            a.model = compat.pick_gemini_model(make_client())
            if not a.judge_given:
                a.judge_model = a.model

    data = load_datasets()
    tasks = {t.task_id: t for t in TASKS}
    jobs = build_jobs(list(data), a.reps, not a.no_faults)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                done.add(key(json.loads(line)))
            except Exception:
                pass
    jobs = [j for j in jobs if key(j) not in done][: a.limit]
    print(f"{len(done)} runs already recorded; {len(jobs)} to go -> {out}")

    # Metadata is generated once per (clean or corrupted) table, as the app does
    # once per upload, and shared by all regimes; it is excluded from run overhead.
    meta_cache, meta_lock = {}, threading.Lock()

    def case(j):
        df = data[j["dataset"]]
        if j["kind"] == "clean":
            t = tasks[j["task_id"]]
            return t.question, df, (t.reference(df) if t.reference else None)
        return make_fault_case(j["dataset"], df, j["fault"])

    def metadata_for(j, df):
        mk = (j["dataset"], j["fault"])
        with meta_lock:
            if mk not in meta_cache:
                meta_cache[mk] = generate_metadata(LLM(make_client(), a.model, a.temperature), df)
            return meta_cache[mk]

    write_lock = threading.Lock()

    def do(j):
        question, df, ref = case(j)
        md = metadata_for(j, df)
        llm = LLM(make_client(), a.model, a.temperature)
        res = safe_run_once(llm, j["regime"], question, df, md)
        if llm.provider_error:  # API failed mid-run: don't record, redo on resume
            raise llm.provider_error
        rec = {**j, "question": question, "model": a.model, "judge_model": a.judge_model, **res}
        if "fatal_error" not in res:
            rec["judge"] = judge(make_client(), a.judge_model, DATASET_INFO[j["dataset"]],
                                 df.columns, question, ref, res["output_text"])
            if "judge_error" in rec["judge"]:  # unparseable verdict: redo the run later
                raise RuntimeError(f"judge reply not parseable: {rec['judge']['judge_error'][:200]}")
        with write_lock, out.open("a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        return rec

    provider_down, n_errors = None, 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(do, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
                status = r.get("fatal_error") or f"{len(r['workers_invoked'])} workers"
            except compat.ProviderError as e:  # quota/network: stop, resume later
                provider_down = e
                ex.shutdown(wait=False, cancel_futures=True)
                print(f"[{i}/{len(jobs)}] NOT RECORDED (provider unavailable, {e.kind}): {str(e)[:300]}", flush=True)
                break
            except Exception as e:  # never stop the batch for other errors
                n_errors += 1
                status = f"ERROR (not recorded, redone next start) {type(e).__name__}: {str(e)[:300]}"
            print(f"[{i}/{len(jobs)}] {status}", flush=True)
    if provider_down:
        print("Stopped: the API is unavailable (daily quota or network). Unfinished runs "
              "were not recorded and will be redone on the next start.", flush=True)
        # 75: wait and retry; 76: daily quota used up; 77: key/model problem (needs the user)
        sys.exit({"daily_quota": 76, "auth": 77}.get(provider_down.kind, 75))
    if n_errors:
        print(f"{n_errors} run(s) failed and were not recorded; re-run to redo them.", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
