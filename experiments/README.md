# Experiments: Power System of Agents

Runs the benchmark reported in the paper and produces every results table and
figure. The regimes, workers and prompts are copied verbatim from `main.py`;
see the docstring of `regimes.py` for the three small additions (instrumentation,
fail-soft execution, fixed-pipeline baseline).

## Run used for the paper

The results in the paper (`experiments/results/runs.jsonl`, 288 runs) were produced on the
Google Gemini free tier with:

* agents `gemini-3.5-flash-lite`, judge `gemini-3.1-flash-lite` (a different model, same family);
* 3 repetitions: 12 tasks x 4 regimes x 3 = 144 clean runs, plus 3 datasets x 4 faults x 4 regimes x 3
  = 144 fault-injection runs; `--workers 1 --rpm 8`;
* `experiments/autorun.sh` (one resumable cycle) driven by `experiments/autorun_loop.sh`, which waits
  out network errors, overloads and the free daily quota. A run damaged by an API failure (quota,
  network, bad key) is never recorded; it is redone on the next start.

`experiments/results/runs_old_*.jsonl` are earlier partial runs (other judge, or the agent model judging
itself) that were set aside and are not used in the paper.

## 1. Install

```bash
pip install -r requirements.txt      # from the repository root (needs scipy and tabulate)
export OPENAI_API_KEY=sk-...         # or put it in .env at the repository root
```

## Free option: Google Gemini (no payment)

1. Create a free API key at https://aistudio.google.com/apikey (Google account only).
2. `export GEMINI_API_KEY=...` (Windows PowerShell: `$env:GEMINI_API_KEY="..."`)
3. `bash experiments/run_free.sh`

It runs 3 repetitions at about 8 requests per minute to stay inside the free
tier, waits and retries when it is rate-limited, and can be stopped and resumed
at any time. Roughly 1,300 calls in total, so expect several hours, possibly
spread over two days if the daily free quota runs out. Free-tier limits change;
`--model gemini-2.5-flash-lite` usually allows more requests per day.
Local and fully offline instead: install Ollama, `ollama pull qwen2.5:7b`, and use
`--provider ollama`.

## 2. Test the pipeline for free (fake LLM)

```bash
python experiments/run_experiments.py --mock --reps 2
python experiments/analyze.py --runs experiments/results/runs_MOCK.jsonl
```

Mock outputs say **MOCK DATA** on every figure and in the paper. Never report them.

## 3. Real run

```bash
# smoke test: 10 real runs (~$0.10)
python experiments/run_experiments.py --reps 5 --limit 10
# full benchmark: 12 tasks x 4 regimes x 5 reps = 240 clean runs
#                 + 3 datasets x 4 faults x 4 regimes x 5 reps = 240 fault runs
python experiments/run_experiments.py --reps 5 --judge-model gpt-4.1
python experiments/analyze.py
```

* Resumable: interrupt and re-run the same command; finished runs are skipped.
* Agents use `gpt-4o` with default sampling, as in the app (`--model`, `--temperature` to change).
* The judge should be a different model from the agents (`--judge-model`, default `gpt-4.1`).
* Rough cost: about 2,500 LLM calls in total; expect roughly US$15–30 at current
  OpenAI prices (check before running; the smoke test prints real token counts).

## 4. Put results in the paper

`analyze.py` writes `experiments/results/latex/`:

| File | Paper element |
|---|---|
| `macros.tex` | numbers used in the text (`\res{...}`) |
| `tab_overhead.tex` | Table: coordination overhead (M1) |
| `tab_quality.tex`, `tab_pairwise.tex`, `tab_breakdown.tex` | quality (M2) |
| `tab_participation.tex` | fairness (M3) |
| `tab_recovery.tex` | error recovery (M4) |
| `fig_pareto.pdf`, `fig_insights.pdf` | cost–quality figure, comprehensiveness (M5) |
| `tab_case.tex` | example trace |

Upload all of these into a folder named `results` next to the paper's `.tex`
file on Overleaf. The red "Pending" boxes are replaced automatically. Then write
the interpretation paragraphs marked in red in the paper.

Keep `results/runs.jsonl`: it is the raw log the paper promises to release.
