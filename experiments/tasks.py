"""Benchmark: datasets, analytical tasks (four tiers) and fault injections."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_datasets() -> Dict[str, pd.DataFrame]:
    salary = pd.read_csv(REPO_ROOT / "data.csv")
    tips = px.data.tips()
    gap = px.data.gapminder().drop(columns=["iso_alpha", "iso_num"])
    return {"salary": salary, "tips": tips, "gapminder": gap}


DATASET_INFO = {
    "salary": "San Francisco public employee compensation (99 highest earners, 7 columns)",
    "tips": "Restaurant tipping records (244 rows, 7 columns)",
    "gapminder": "Country development indicators, 1952-2007 (1,704 rows, 6 columns)",
}


@dataclass
class Task:
    task_id: str
    dataset: str
    tier: str           # lookup | relational | visual | open
    question: str
    reference: Optional[Callable[[pd.DataFrame], str]] = None


def _md(x) -> str:
    if isinstance(x, pd.Series):
        x = x.to_frame()
    return x.round(3).to_markdown()


def _tip_pct(df):
    return df.assign(tip_pct=100 * df["tip"] / df["total_bill"])


TASKS: List[Task] = [
    # ---------------------------- salary ----------------------------------
    Task("salary-T1", "salary", "lookup",
         "Which five employees have the highest TotalPay, and what are their job titles?",
         lambda d: _md(d.nlargest(5, "TotalPay")[["EmployeeName", "JobTitle", "TotalPay"]])),
    Task("salary-T2", "salary", "relational",
         "Which job title has the highest average OvertimePay, and how does it compare with the average OvertimePay across all employees?",
         lambda d: _md(d.groupby("JobTitle")["OvertimePay"].mean().nlargest(3))
         + f"\n\nOverall mean OvertimePay: {d['OvertimePay'].mean():.2f}"),
    Task("salary-T3", "salary", "visual",
         "Visualize how BasePay, OvertimePay and OtherPay make up TotalPay for the 10 highest-paid employees."),
    Task("salary-T4", "salary", "open",
         "Analyze the compensation structure in this dataset and identify the main factors that drive total pay."),
    # ----------------------------- tips -----------------------------------
    Task("tips-T1", "tips", "lookup",
         "What is the average tip as a percentage of the total bill for each day of the week?",
         lambda d: _md(_tip_pct(d).groupby("day")["tip_pct"].mean())),
    Task("tips-T2", "tips", "relational",
         "At dinner, do smokers tip a higher percentage of the bill than non-smokers?",
         lambda d: _md(_tip_pct(d)[d["time"] == "Dinner"].groupby("smoker")["tip_pct"].agg(["mean", "median", "count"]))),
    Task("tips-T3", "tips", "visual",
         "Show the relationship between the total bill and the tip, distinguishing lunch from dinner."),
    Task("tips-T4", "tips", "open",
         "Perform an exploratory analysis of tipping behaviour and summarize the main patterns."),
    # --------------------------- gapminder --------------------------------
    Task("gapminder-T1", "gapminder", "lookup",
         "Which five countries had the highest life expectancy in 2007?",
         lambda d: _md(d[d["year"] == 2007].nlargest(5, "lifeExp")[["country", "continent", "lifeExp"]])),
    Task("gapminder-T2", "gapminder", "relational",
         "How did the median GDP per capita of each continent change between 1952 and 2007?",
         lambda d: _md(d[d["year"].isin([1952, 2007])].pivot_table(index="continent", columns="year", values="gdpPercap", aggfunc="median"))),
    Task("gapminder-T3", "gapminder", "visual",
         "Plot how average life expectancy has evolved over time on each continent."),
    Task("gapminder-T4", "gapminder", "open",
         "Analyze the relationship between wealth and health across countries and how it has changed over time."),
]


# --------------------------------------------------------------------------
# Fault injections for error-recovery (M4)
# --------------------------------------------------------------------------
@dataclass
class Fault:
    fault_id: str
    description: str


FAULTS = [
    Fault("typo", "The question refers to a column by a misspelled name."),
    Fault("missing", "15% of the values in the key numeric columns are missing (NaN)."),
    Fault("dirty", "A key numeric column is stored as currency/thousand-separated text."),
    Fault("ambiguous", "The question is underspecified and admits several readings."),
]

_FAULT_SPEC = {
    "salary": {"base": "salary-T1", "num": ["TotalPay", "OvertimePay"],
               "typo_q": "Which five employees have the highest TotlPay, and what are their jobtitles?",
               "amb_q": "Who are the most important people here?"},
    "tips": {"base": "tips-T1", "num": ["tip", "total_bill"],
             "typo_q": "What is the average tip as a percentage of the totalbill for each dya of the week?",
             "amb_q": "Which customers are the best?"},
    "gapminder": {"base": "gapminder-T1", "num": ["lifeExp", "gdpPercap"],
                  "typo_q": "Which five countries had the highest lifeExpectancy in yr 2007?",
                  "amb_q": "Which countries are doing best?"},
}


def make_fault_case(dataset: str, df: pd.DataFrame, fault: str, seed: int = 0):
    """Return (question, corrupted_df, reference_text) for a fault-injected case."""
    spec = _FAULT_SPEC[dataset]
    base = next(t for t in TASKS if t.task_id == spec["base"])
    rng = np.random.default_rng(seed)
    if fault == "typo":
        return spec["typo_q"], df, base.reference(df)
    if fault == "missing":
        bad = df.copy()
        for c in spec["num"]:
            idx = rng.choice(len(bad), size=int(0.15 * len(bad)), replace=False)
            bad.loc[bad.index[idx], c] = np.nan
        return base.question, bad, base.reference(bad.dropna(subset=spec["num"][:1])) + \
            "\n\n(Reference computed after dropping rows where the key column is missing; any explicit, reasonable missing-value handling is acceptable.)"
    if fault == "dirty":
        bad = df.copy()
        c = spec["num"][0]
        prefix = "$" if dataset in ("salary", "tips") else ""
        bad[c] = bad[c].map(lambda v: f"{prefix}{v:,.2f}")
        return base.question, bad, base.reference(df)
    if fault == "ambiguous":
        return spec["amb_q"], df, ("No single correct answer. Score correctness 4-5 only if the output "
                                   "states a reasonable interpretation of the question and answers it "
                                   "correctly from the data under that interpretation.")
    raise KeyError(fault)
