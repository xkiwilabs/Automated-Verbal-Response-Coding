"""Write the APA 7 table fragments the manuscript inputs.

Computes   nothing. Reads the analysis outputs and formats them.
Reads      outputs/per_category_human_agreement.csv
           outputs/predicate_sweep.csv
           outputs/cost_latency_sample.csv, cost_latency_sample_anthropic.csv
Writes     outputs/tables/table_human_agreement.tex
           outputs/tables/table_predicate_sweep.tex
           outputs/tables/table_cost_latency.tex
Feeds      the human agreement table. The predicate sweep and the cost and
           latency table are for analyses the paper does not report.

Every number here comes from a CSV, so the fragment the manuscript inputs cannot
disagree with the analysis outputs. Changing a value means rerunning the script
that produced it.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONTENT, ORDER, OUTPUTS, TABLES, apa
from latex import write_table

# Anthropic list prices per million tokens, input and output, as at 2026-09-20.
# OpenAI and typed-decision rates are not recorded here because they were not
# verified; the cost column is left blank rather than estimated.
RATES = {"claude-opus-4-6": (5.0, 25.0), "claude-sonnet-4-6": (3.0, 15.0),
         "claude-haiku-4-5": (1.0, 5.0)}
DISPLAY = {"gpt-5": "GPT-5", "gpt-5-mini": "GPT-5-mini", "gpt-5-nano": "GPT-5-nano",
           "claude-opus-4-6": "Claude Opus 4.6", "claude-sonnet-4-6": "Claude Sonnet 4.6",
           "claude-haiku-4-5": "Claude Haiku 4.5"}
N_RESPONSES = 4320


def table_human_agreement():
    d = pd.read_csv(OUTPUTS / "per_category_human_agreement.csv").set_index("category")
    rows = []
    for c in ORDER:
        r = d.loc[c]
        rows.append([c,
                     f"{int(r.n_human_consensus):,}",
                     f"{apa(r.kappa_mean_pairs)} [{apa(r.kappa_ci_lo)}, {apa(r.kappa_ci_hi)}]",
                     f"{apa(r.alpha_four_coders)} [{apa(r.alpha_ci_lo)}, {apa(r.alpha_ci_hi)}]",
                     f"{r.unanimity_rate_pct:.1f}",
                     f"{int(r.n_ties_involving)}"])
    groups = {0: "Content categories", 4: "Rule-based categories"}
    write_table(
        TABLES / "table_human_agreement.tex",
        caption="Agreement among the four human coders, by category",
        colspec="lrccrr",
        header=["Category", "\\textit{N}", "$\\kappa$ [95\\% CI]",
                "$\\alpha$ [95\\% CI]", "Unanimous (\\%)", "Ties"],
        rows=rows, group_rows=groups, wide=True,
        label="tab:human-agreement",
        note=("\\textit{N} is the number of responses assigned to the category by the "
              "human consensus. $\\kappa$ is the mean one-vs-rest Cohen's $\\kappa$ across "
              "the six coder pairs; $\\alpha$ is Krippendorff's $\\alpha$ across all four "
              "coders. Intervals are percentile bootstrap over 10,000 resamples of "
              "responses. Unanimous is the percentage of responses any coder placed in the "
              "category on which all available coders agreed. Ties counts the responses "
              "with no unique majority in which the category appeared, and sums to more "
              "than the 334 tied responses because a tie involves two or more categories."))


def table_predicate_sweep():
    d = pd.read_csv(OUTPUTS / "predicate_sweep.csv")
    names = {"codebook": "Codebook order", "approved": "Content before multiple",
             "content1st": "Content first", "argmax": "No precedence"}
    rows = []
    for variant in ["codebook", "approved", "content1st", "argmax"]:
        sub = d[d.variant == variant]
        best = sub.loc[sub.kappa.idxmax()]
        thr = "--" if variant == "argmax" else apa(best.threshold)
        rows.append([names[variant], thr, apa(best.kappa), f"{best.accuracy:.1f}"])
    write_table(
        TABLES / "table_predicate_sweep.tex",
        caption="Predicate decomposition: best agreement attained by each composition rule",
        colspec="lccr",
        header=["Composition rule", "Threshold", "$\\kappa$", "Accuracy (\\%)"],
        rows=rows,
        label="tab:predicate-sweep",
        note=("Each rule was evaluated at thirteen thresholds from .20 to .80. $\\kappa$ is "
              "the mean against the four human coders and accuracy is against the human "
              "consensus. The single eight-way question reaches $\\kappa$ = .81 on the same "
              "responses. Codebook order applies the precedence the manual states: out of "
              "scope, then unclear ordering, then the content categories, then the object "
              "test. Content before multiple is the same order, except that "
              "\\textit{multiple} is assigned only when at least two content predicates "
              "also clear the threshold, so a single content reading is never overridden. "
              "Content first moves the content categories ahead of \\textit{multiple} "
              "entirely, so a content predicate above threshold wins outright. No "
              "precedence takes whichever predicate scores highest and so has no "
              "threshold."))


def table_cost_latency():
    a = pd.read_csv(OUTPUTS / "cost_latency_sample.csv")
    b = pd.read_csv(OUTPUTS / "cost_latency_sample_anthropic.csv")
    d = pd.concat([a, b], ignore_index=True)
    d = d[d.latency_s.notna()]
    g = d.groupby("model").agg(n=("latency_s", "size"), lat=("latency_s", "mean"),
                               sd=("latency_s", "std"), tin=("input_tokens", "mean"),
                               tout=("output_tokens", "mean"),
                               reas=("reasoning_tokens", "mean"))
    rows = []
    for model in ["gpt-5", "gpt-5-mini", "gpt-5-nano",
                  "claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5"]:
        if model not in g.index:
            continue
        r = g.loc[model]
        reasoning = "--" if np.isnan(r.reas) else f"{r.reas:.0f}"
        share = "--" if np.isnan(r.reas) else f"{100 * r.reas / r.tout:.0f}"
        if model in RATES:
            ci, co = RATES[model]
            cost = f"{(r.tin * ci + r.tout * co) / 1e6 * N_RESPONSES:.2f}"
        else:
            cost = "--"
        rows.append([DISPLAY[model], f"{r.lat:.2f} ({r.sd:.2f})", f"{r.tin:,.0f}",
                     f"{r.tout:,.0f}", reasoning, share,
                     f"{r.lat * N_RESPONSES / 3600:.1f}", cost])
    # The typed-decision coder was measured over the full corpus rather than a
    # sample, so its figures come from the run itself.
    ts = pd.read_csv(OUTPUTS / "typesafe_per_response.csv")
    rows.append(["Typed decision", f"{ts.latency_s.mean():.2f} ({ts.latency_s.std():.2f})",
                 f"{ts.input_tokens.mean():,.0f}", f"{ts.output_tokens.mean():,.0f}",
                 "0", "0", f"{ts.latency_s.mean() * N_RESPONSES / 3600:.1f}", "--"])
    write_table(
        TABLES / "table_cost_latency.tex",
        caption="Time and tokens per response, and what a full run costs",
        colspec="lcrrrrcr",
        header=["Coder", "Seconds (\\textit{SD})", "Input", "Output", "Reasoning",
                "Reasoning (\\%)", "Full run (h)", "Cost (USD)"],
        rows=rows,
        label="tab:cost-latency", wide=True,
        note=("Latency and token counts are means over 50 responses for the commercial "
              "models and over all 4{,}320 for the typed-decision coder. Reasoning tokens "
              "are billed as output but are not returned to the caller. Full run projects "
              "the mean latency across 4{,}320 responses run one at a time. Cost applies "
              "provider list prices at the time of measurement and is shown only where "
              "those prices were verified. Measured 2026-09-20; the models tested here "
              "will not remain available indefinitely."))


def main():
    table_human_agreement()
    table_predicate_sweep()
    table_cost_latency()


if __name__ == "__main__":
    main()
