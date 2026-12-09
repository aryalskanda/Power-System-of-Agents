"""Blind LLM-as-judge for quality (M2) and comprehensiveness (M5).

The judge never sees which regime produced an output. It is run at temperature 0
with a fixed seed; use a model different from the agents' backbone where possible
(--judge-model) to limit self-preference bias.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

INSIGHT_CATEGORIES = ["descriptive", "distributional", "relational", "outlier", "visual"]

JUDGE_SYSTEM = """You are a strict, impartial reviewer of data-analysis answers.
You receive a dataset description, a user question, optionally a reference answer
computed directly with pandas, and the final output of an automated analysis system
(tables, chart descriptions and/or text). Evaluate ONLY what the output contains.

Score each criterion on an integer 1-5 scale:
- correctness: 5 = every factual/numerical claim is right (agrees with the reference
  when given); 3 = mostly right with a minor error or omission; 1 = wrong, irrelevant,
  or no usable output.
- completeness: 5 = addresses every part of the question; 3 = addresses the main part
  only; 1 = does not address the question.
- clarity: 5 = well organised, directly answers, easy to act on; 3 = understandable
  but cluttered or indirect; 1 = confusing or raw/unexplained output.

Then count DISTINCT analytical insights in the output, by category:
- descriptive: summary statistics, rankings, specific values
- distributional: spread, skew, shape, ranges, concentration
- relational: correlations, group comparisons, trends, drivers
- outlier: anomalies, unusual records, data-quality issues
- visual: charts that encode a relevant finding (count each relevant chart once)

Return ONLY a JSON object:
{"correctness": int, "completeness": int, "clarity": int,
 "insights": {"descriptive": int, "distributional": int, "relational": int,
              "outlier": int, "visual": int},
 "rationale": "<one sentence>"}"""


def build_judge_prompt(dataset_desc: str, columns, question: str,
                       reference: Optional[str], output_text: str) -> str:
    ref = reference if reference else "(none — judge on the data description and question)"
    return (f"Dataset: {dataset_desc}\nColumns: {list(columns)}\n\n"
            f"Question: {question}\n\nReference answer:\n{ref}\n\n"
            f"System output:\n{output_text}\n")


def judge(client, model: str, dataset_desc: str, columns, question: str,
          reference: Optional[str], output_text: str, seed: int = 1234) -> Dict[str, Any]:
    from compat import create
    resp = create(
        client, model=model, temperature=0, seed=seed,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": JUDGE_SYSTEM},
                  {"role": "user", "content": build_judge_prompt(
                      dataset_desc, columns, question, reference, output_text)}],
    )
    raw = resp.choices[0].message.content or ""
    # some models prepend visible reasoning (e.g. <thought>...</thought>); grade only the answer
    raw = re.sub(r"<(thought|think)>.*?</\1>", "", raw, flags=re.DOTALL)
    try:
        j = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        out = {k: int(j[k]) for k in ("correctness", "completeness", "clarity")}
        ins = j.get("insights", {}) or {}
        out["insights"] = {c: int(ins.get(c, 0) or 0) for c in INSIGHT_CATEGORIES}
        out["rationale"] = str(j.get("rationale", ""))[:400]
        return out
    except Exception:
        return {"judge_error": raw[:400]}
