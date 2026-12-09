"""
Instrumented re-implementation of the Power System of Agents (main.py).

Every prompt, worker and regime below is copied from main.py so that the
experiments measure the system described in the paper. The only additions are:
  * an LLM wrapper that records calls, tokens and latency for each run;
  * a fail-soft execution engine (a worker exception is logged and the run
    continues), applied identically to every regime;
  * a "Fixed pipeline" baseline (the app's fallback branch: all workers, in
    canonical order, on the original data), i.e. coordination without governance.
"""
from __future__ import annotations

import json
import re
import time
import traceback
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
from plotly.graph_objs import Figure

DEFAULT_MODEL = "gpt-4o"
REGIMES = ["Dictatorship", "Democracy", "Technocracy", "Fixed"]

# --------------------------------------------------------------------------
# Worker catalogue (verbatim from main.py)
# --------------------------------------------------------------------------
WORKER_SPECS: Dict[str, Dict[str, Any]] = {
    "Python Worker": {
        "description": "Loads a CSV into a pandas DataFrame using LLM generated pandas code.",
        "inputs": ["question (string)", "CSV (DataFrame)", "metadata (object, optional)"],
        "outputs": ["df (DataFrame)"],
    },
    "Visualizer Worker": {
        "description": "Generates a Plotly Express figure from a DataFrame and a question.",
        "inputs": ["question (string)", "df (DataFrame)", "metadata (object, optional)"],
        "outputs": ["fig (Figure)"],
    },
    "Explanation Worker": {
        "description": "Provides plain language explanations of a pandas DataFrame in relation to a question.",
        "inputs": ["question (string)", "df (DataFrame)", "metadata (object, optional)"],
        "outputs": ["explanation (string)"],
    },
}
WORKERS = list(WORKER_SPECS.keys())


# --------------------------------------------------------------------------
# Instrumented LLM wrapper
# --------------------------------------------------------------------------
class LLM:
    """Thin wrapper over an OpenAI-compatible client that logs every call."""

    def __init__(self, client, model: str = DEFAULT_MODEL,
                 temperature: float | None = None, seed: int | None = None):
        self.client, self.model = client, model
        self.temperature, self.seed = temperature, seed
        self.calls: List[Dict[str, Any]] = []
        # Set when the API itself failed (quota, network). Planners and the
        # fail-soft engine catch exceptions, so the harness checks this flag
        # to avoid recording a run that was damaged by the provider.
        self.provider_error: Exception | None = None

    def chat(self, role: str, system: str, user: str) -> str:
        kwargs: Dict[str, Any] = {}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.seed is not None:
            kwargs["seed"] = self.seed
        t0 = time.perf_counter()
        from compat import ProviderError, create
        try:
            resp = create(self.client, model=self.model,
                          messages=[{"role": "system", "content": system},
                                    {"role": "user", "content": user}],
                          **kwargs)
        except ProviderError as e:
            self.provider_error = e
            raise
        usage = getattr(resp, "usage", None)
        self.calls.append({
            "role": role,
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "latency_s": time.perf_counter() - t0,
        })
        return resp.choices[0].message.content or ""


def _extract_code(snippet: str) -> str:
    m = re.search(r"```python(.*?)```", snippet, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else snippet.strip()


def _extract_json(content: str) -> Any:
    start, end = content.find("{"), content.rfind("}") + 1
    return json.loads(content[start:end])


# --------------------------------------------------------------------------
# Dataset metadata (the app generates this once per uploaded CSV)
# --------------------------------------------------------------------------
def generate_metadata(llm: LLM, df: pd.DataFrame) -> Dict[str, Any]:
    from io import StringIO
    buf = StringIO()
    df.info(buf=buf)
    system_msg = (
        "You are a helpful assistant tasked with generating metadata for a dataset "
        "based on its structure, sample rows, and statistics. Analyze the provided "
        "DataFrame information (columns, types, non-null counts), sample rows, and "
        "descriptive statistics. Generate a JSON object with two keys: 'columns' and "
        "'description'. "
        "- The 'columns' key should contain a dictionary where keys are column names "
        "and values are concise, one-sentence descriptions of the column's content and "
        "any notable characteristics. "
        "- The 'description' key should contain a brief, overall description of the dataset. "
        "Infer descriptions based on column names, data types, sample values, and counts. "
        "Return *only* the JSON object."
    )
    user_msg = (f"DataFrame Structure and Types:\n{buf.getvalue()}\n\n"
                f"DataFrame Head (Sample Rows):\n{df.head().to_markdown()}\n\n")
    snippet = llm.chat("metadata", system_msg, user_msg)
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        try:
            return _extract_json(snippet)
        except Exception:
            return {"columns": {}, "description": "Parsing error"}


# --------------------------------------------------------------------------
# Workers (prompts verbatim from main.py)
# --------------------------------------------------------------------------
def python_worker(llm: LLM, question: str, df: pd.DataFrame, metadata: Dict) -> pd.DataFrame:
    system_msg = (
        "You are a Python data scientist. Given a pandas DataFrame `df`, "
        "write Python code to answer the user's question. "
        "The final result must be in a DataFrame named `result_df`. "
        "Assume `pd` is already imported. Return only the code block (no explanation)."
    )
    user_msg = f"Columns: {list(df.columns)}\nQuestion: {question}\n"
    if metadata:
        user_msg += f"Metadata: {json.dumps(metadata, indent=2)}\n"
    code = _extract_code(llm.chat("Python Worker", system_msg, user_msg))
    ns: Dict[str, Any] = {"df": df.copy(), "pd": pd}
    exec(code, {}, ns)  # noqa: S102 - same execution model as the app
    result_df = ns.get("result_df")
    if not isinstance(result_df, pd.DataFrame):
        raise ValueError("Python Worker did not produce a DataFrame named `result_df`.")
    return result_df


def visualizer_worker(llm: LLM, question: str, df: pd.DataFrame, metadata: Dict) -> Figure:
    system_msg = (
        "You are a data visualization expert. Given a DataFrame `df` and a question, "
        "generate Plotly Express code that assigns the figure to a variable named `fig`. "
        "Assume `pd` and `px` are already imported. Return only the code block."
    )
    user_msg = f"Columns: {list(df.columns)}\nQuestion: {question}\n"
    if metadata:
        user_msg += f"Metadata: {json.dumps(metadata, indent=2)}\n"
    code = _extract_code(llm.chat("Visualizer Worker", system_msg, user_msg))
    ns: Dict[str, Any] = {"df": df.copy(), "pd": pd, "px": px}
    exec(code, {}, ns)  # noqa: S102
    fig = ns.get("fig")
    if not isinstance(fig, Figure):
        raise ValueError("Visualizer Worker did not produce a Plotly Figure named `fig`.")
    return fig


def explanation_worker(llm: LLM, question: str, df: pd.DataFrame, metadata: Dict) -> str:
    system_msg = (
        "You are an expert data analyst. "
        "Given a DataFrame preview and a question, write a brief explanation "
        "that directly answers the question using the data."
    )
    user_msg = (f"DataFrame preview (first 10 rows):\n{df.head(10).to_markdown()}\n\n"
                f"Question: {question}\n")
    if metadata:
        user_msg += f"Metadata: {json.dumps(metadata, indent=2)}\n"
    return llm.chat("Explanation Worker", system_msg, user_msg).strip()


WORKER_FNS = {"Python Worker": python_worker,
              "Visualizer Worker": visualizer_worker,
              "Explanation Worker": explanation_worker}


def _catalog() -> str:
    lines = []
    for name, spec in WORKER_SPECS.items():
        lines.append(f"- **{name}**\n    - backstory: {spec['description']}\n"
                     f"    - inputs: [{', '.join(spec['inputs'])}]\n"
                     f"    - outputs: [{', '.join(spec['outputs'])}]\n")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Governance regimes: each maps (question, catalogue) -> constitution
# --------------------------------------------------------------------------
def plan_by_dictatorship(llm: LLM, question: str) -> Dict[str, Any]:
    system_prompt = (
        "You are a planning assistant. Given a question and a list of available workers "
        "(each with backstory, inputs, and outputs), decide:\n"
        "  1) Which workers to run (a subset or all), in execution order.\n"
        "  2) For each worker, whether it should receive the original CSV DataFrame or the "
        "output DataFrame produced by a previous worker.\n"
        "Return *only* a JSON object with two keys:\n"
        "  \"worker_sequence\": [<worker_name>, <worker_name>, …],\n"
        "  \"parameters\": { <worker_name>: {\"df_source\": <\"original\" or prior_worker_name>}, … }\n"
    )
    user_prompt = (
        f"We have these workers:\n{_catalog()}\n\n"
        f"Question: \"{question}\"\n\n"
        "Return a JSON object exactly like this example:\n"
        "{\n"
        "  \"worker_sequence\": [\"Python Worker\", \"Visualizer Worker\", \"Explanation Worker\"],\n"
        "  \"parameters\": {\n"
        "    \"Python Worker\": {\"df_source\": \"original\"},\n"
        "    \"Visualizer Worker\": {\"df_source\": \"Python Worker\"},\n"
        "    \"Explanation Worker\": {\"df_source\": \"Python Worker\"}\n"
        "  }\n"
        "}\n"
        "Do not wrap the JSON in markdown fences or extra text—return *only* the JSON object.\n"
    )
    content = llm.chat("governance", system_prompt, user_prompt)
    try:
        c = _extract_json(content)
        seq = [w for w in c.get("worker_sequence", []) if w in WORKER_SPECS]
        seq = list(dict.fromkeys(seq))  # drop duplicates, keep order (app ignores unknown names)
        params = {w: {"df_source": c.get("parameters", {}).get(w, {}).get("df_source", "original")}
                  for w in seq}
        return {"worker_sequence": seq, "parameters": params, "fallback": False}
    except Exception:
        return {"worker_sequence": list(WORKERS),
                "parameters": {w: {"df_source": "original"} for w in WORKERS},
                "fallback": True}


def plan_by_democracy(llm: LLM, question: str) -> Dict[str, Any]:
    votes: Dict[str, bool] = {}
    for name, spec in WORKER_SPECS.items():
        system_msg = (
            f"You are **{name}**.\n\n"
            f"Backstory: {spec['description']}\n\n"
            "Given the user’s question, you must answer with exactly “yes” or “no” "
            "to indicate whether you can meaningfully contribute. "
            "Do NOT provide any extra text—only “yes” or “no.”"
        )
        try:
            raw = llm.chat("governance", system_msg, f"Question: \"{question}\"").strip().lower()
            votes[name] = raw.startswith("yes")
        except Exception:
            votes[name] = False
    selected = [w for w in WORKERS if votes.get(w)]
    fallback = not selected
    if fallback:
        selected = list(WORKERS)
    return {"worker_sequence": selected,
            "parameters": {w: {"df_source": "original"} for w in selected},
            "votes": votes, "fallback": fallback}


def plan_by_technocracy(llm: LLM, question: str) -> Dict[str, Any]:
    system_prompt = (
        "You are an expert at assigning expert scores to data-processing workers. "
        "Given a question and a list of available workers (with backstory, inputs, outputs), "
        "for each worker:\n"
        "  1) Assign an expertise score in [0.0,1.0] indicating how well it can handle the question.\n"
        "  2) If this worker cannot function alone, specify which other worker(s) it requires as co-workers.\n"
        "Return *only* a JSON object with two keys:\n"
        "  \"scores\": { <worker_name>: <float_score>, … },\n"
        "  \"co_workers\": { <worker_name>: [<co_worker_name>, …], … }\n"
    )
    user_prompt = (
        f"We have these workers:\n{_catalog()}\n\n"
        f"Question: \"{question}\"\n\n"
        "Return a JSON exactly like this example:\n"
        "{\n"
        "  \"scores\": {\n"
        "    \"Python Worker\": 0.9,\n"
        "    \"Visualizer Worker\": 0.7,\n"
        "    \"Explanation Worker\": 0.5\n"
        "  },\n"
        "  \"co_workers\": {\n"
        "    \"Python Worker\": [],\n"
        "    \"Visualizer Worker\": [\"Explanation Worker\"],\n"
        "    \"Explanation Worker\": []\n"
        "  }\n"
        "}\n"
        "Do not wrap in markdown fences or extra text—return *only* the JSON object.\n"
    )
    content = llm.chat("governance", system_prompt, user_prompt)
    fallback = False
    try:
        r = _extract_json(content)
        scores, cow = r.get("scores", {}), r.get("co_workers", {})
        ok = (isinstance(scores, dict) and isinstance(cow, dict)
              and all(isinstance(v, (int, float)) for v in scores.values())
              and all(isinstance(v, list) for v in cow.values()))
        scores = {k: float(v) for k, v in scores.items() if k in WORKER_SPECS}
        if not ok or not scores:
            raise ValueError("invalid structure")
    except Exception:
        scores, cow, fallback = {w: 1.0 for w in WORKERS}, {w: [] for w in WORKERS}, True
    # Winner = highest score (ties broken by canonical order, as sorted() is stable)
    winner = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[0][0]
    seq = [winner] + [c for c in dict.fromkeys(cow.get(winner, []))
                      if c in WORKER_SPECS and c != winner]
    params = {w: {"df_source": "original" if w == winner else winner} for w in seq}
    return {"worker_sequence": seq, "parameters": params, "scores": scores,
            "co_workers": cow, "winner": winner, "fallback": fallback}


def plan_fixed(llm: LLM, question: str) -> Dict[str, Any]:
    return {"worker_sequence": list(WORKERS),
            "parameters": {w: {"df_source": "original"} for w in WORKERS},
            "fallback": False}


PLANNERS = {"Dictatorship": plan_by_dictatorship, "Democracy": plan_by_democracy,
            "Technocracy": plan_by_technocracy, "Fixed": plan_fixed}


# --------------------------------------------------------------------------
# Execution engine + message accounting
# --------------------------------------------------------------------------
def count_messages(regime: str, constitution: Dict[str, Any], handoffs: int) -> int:
    """Directed inter-agent messages (definition in Section 5 of the paper).

    governance: Dictatorship/Technocracy 2 (task -> planner, constitution back);
                Democracy 2k (ballot request + vote per worker); Fixed 0.
    execution:  2 per invoked worker (dispatch + return) + 1 per data hand-off
                between workers.
    """
    k = len(WORKERS)
    gov = {"Dictatorship": 2, "Technocracy": 2, "Democracy": 2 * k, "Fixed": 0}[regime]
    return gov + 2 * len(constitution["worker_sequence"]) + handoffs


def summarize_output(name: str, out: Any, max_rows: int = 15) -> str:
    if isinstance(out, pd.DataFrame):
        md = out.head(max_rows).to_markdown()
        return f"[{name}] DataFrame with shape {out.shape}:\n{md[:4000]}"
    if isinstance(out, Figure):
        d = out.to_plotly_json()
        layout = d.get("layout", {})
        title = (layout.get("title") or {}).get("text") if isinstance(layout.get("title"), dict) else layout.get("title")
        xa = ((layout.get("xaxis") or {}).get("title") or {}).get("text")
        ya = ((layout.get("yaxis") or {}).get("title") or {}).get("text")
        def _n(tr):  # plotly>=6 stores arrays as typed buffers in to_plotly_json
            for attr in ("x", "y", "values", "z"):
                v = getattr(tr, attr, None)
                if v is not None:
                    try:
                        return len(v)
                    except TypeError:
                        pass
            return 0
        traces = [f"{tr.type or 'scatter'}(name={tr.name!r}, n={_n(tr)})" for tr in out.data][:12]
        return (f"[{name}] Plotly figure: title={title!r}, x-axis={xa!r}, y-axis={ya!r}, "
                f"{len(d.get('data', []))} trace(s): {'; '.join(traces)}")
    return f"[{name}] Text:\n{str(out)[:4000]}"


def run_once(llm: LLM, regime: str, question: str, df: pd.DataFrame,
             metadata: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    constitution = PLANNERS[regime](llm, question)
    gov_calls = len(llm.calls)
    outputs: Dict[str, Any] = {}
    intermediate: Dict[str, pd.DataFrame] = {}
    errors: Dict[str, str] = {}
    handoffs = 0
    for w in constitution["worker_sequence"]:
        src = constitution["parameters"].get(w, {}).get("df_source", "original")
        if src != "original" and src in intermediate:
            df_in, handoffs = intermediate[src], handoffs + 1
        else:
            df_in = df
        try:
            out = WORKER_FNS[w](llm, question, df_in, metadata)
            outputs[w] = out
            if isinstance(out, pd.DataFrame):
                intermediate[w] = out
        except Exception as e:  # fail-soft: log and continue
            errors[w] = f"{type(e).__name__}: {e}"[:500]
    wall = time.perf_counter() - t0
    calls = llm.calls
    return {
        "constitution": {k: v for k, v in constitution.items()},
        "workers_invoked": constitution["worker_sequence"],
        "workers_succeeded": list(outputs.keys()),
        "worker_errors": errors,
        "handoffs": handoffs,
        "messages": count_messages(regime, constitution, handoffs),
        "llm_calls": len(calls),
        "llm_calls_governance": gov_calls,
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "governance_tokens": sum(c["prompt_tokens"] + c["completion_tokens"] for c in calls[:gov_calls]),
        "wall_time_s": wall,
        "output_text": "\n\n".join(summarize_output(w, o) for w, o in outputs.items())
                       or "[no output: every invoked worker failed]",
    }


def safe_run_once(*args, **kwargs) -> Dict[str, Any]:
    try:
        return run_once(*args, **kwargs)
    except Exception as e:  # planner/API failure
        return {"fatal_error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]}
