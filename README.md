# Power System of Agents

**Governance regimes as a design parameter for multi-agent LLM systems.**

Most multi-agent LLM systems hard-wire the rule that decides *which* agents act, *in what order*, and
*on whose output*. This project treats that rule as a swappable **governance regime**. A team of
specialised agents answers questions about a CSV file, and the regime that coordinates them can be
switched between three models taken from political theory:

| Regime | Who decides | How |
|---|---|---|
| **Dictatorship** | a single planner agent | chooses which workers run, their order, and which worker's output each one reads |
| **Democracy** | every worker, about itself | each worker votes on whether it can contribute; the "yes" voters run on the original data |
| **Technocracy** | an assessor agent | scores each worker's expertise; the top-scoring worker leads and recruits the co-workers it needs |

All three regimes coordinate the same three workers:

- **Python worker**: writes and runs pandas code that returns a table.
- **Visualizer worker**: writes and runs Plotly Express code that returns a chart.
- **Explanation worker**: answers the question in plain language.

The repository contains the interactive app and a controlled benchmark that compares the regimes.

## The app

A Streamlit app: upload a CSV, let the app profile it, ask a question in plain English, and choose a
governance regime. The app shows which workers participated and returns their tables, charts and
explanations.

### Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your OpenAI API key in .env
streamlit run main.py
```

### Run with Docker

```bash
docker build -t power-system-of-agents .
docker run -p 8501:8501 --env-file .env power-system-of-agents
```

Then open http://localhost:8501. The app uses `gpt-4o` through the OpenAI API.

## The benchmark

[`experiments/`](experiments/) holds a benchmark that keeps the workers, prompts and model fixed and
changes only the governance regime, with an ungoverned fixed pipeline (all three workers, every time)
as a baseline.

- **12 tasks** over three public datasets (San Francisco salaries, restaurant tips, Gapminder), in four
  tiers: lookup, relational, visual and open-ended.
- **4 injected faults**: a misspelled column, missing values, numbers stored as text, and an
  ambiguous question.
- **5 metrics**: coordination overhead, answer quality (scored by a blinded LLM judge), workload
  fairness, error recovery and comprehensiveness, compared with non-parametric tests.

### Results

288 runs (144 clean, 144 with injected faults; 3 repetitions per condition), using
`gemini-3.5-flash-lite` as the agents' model and `gemini-3.1-flash-lite` as the judge:

| | Dictatorship | Democracy | Technocracy | Fixed pipeline |
|---|---|---|---|---|
| Overall quality (1–5) | **4.68** | 4.46 | 3.99 | 4.47 |
| Success rate (correctness ≥ 4) | **83%** | 69% | 67% | 69% |
| Recovery from injected faults | **89%** | 83% | 75% | 78% |
| Tokens per run | 1.8k | 1.8k | **0.9k** | 1.7k |
| Time per run | 27.7 s | 43.2 s | **13.8 s** | 21.6 s |

- **Dictatorship** gave the best answers at about the cost of the fixed pipeline.
- **Technocracy** was the cheapest but scored lowest: in every run its assessor handed the task to the
  Python worker alone, so it never produced a chart.
- **Democracy** was the slowest and no better than the fixed pipeline.

The raw log of every run is in [`experiments/results/runs.jsonl`](experiments/results/runs.jsonl), and the
generated tables and figures are in [`experiments/results/latex/`](experiments/results/latex/).
[`experiments/README.md`](experiments/README.md) explains how to reproduce the benchmark, including a free
option on the Google Gemini free tier and an offline option with Ollama.

## Repository layout

```
main.py                 Streamlit app (workers, regimes, UI)
*.svg                   worker icons used by the app
data.csv                sample dataset (San Francisco salaries)
Dockerfile              container for the app
experiments/
  regimes.py            the three regimes and the fixed pipeline, with prompts from main.py
  tasks.py              datasets, tasks and fault injection
  judge.py              blinded LLM judge
  run_experiments.py    resumable benchmark runner
  analyze.py            statistics, tables and figures
  compat.py             OpenAI / Gemini / Ollama support with retries
  run_free.sh           one-command run on the Gemini free tier
  autorun.sh            unattended runner that waits out network errors and quota limits
  results/              raw runs and generated tables and figures
```
