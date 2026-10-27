"""Reproduce every table and figure in the paper.

Runs the analysis steps in order and reports what each one wrote. Needs no API
keys and costs nothing: everything is computed from the files already in data/
and outputs/.

    pip install -r requirements.txt
    python analysis/run_all.py

The first run downloads a sentence-transformer model, about 90 MB, for the
supervised embedding classifier that acts as the control in the calibration
analysis. After that nothing here reaches the network. That step compares its
output against the committed file rather than overwriting it, so a different
PyTorch build cannot quietly replace a deposited input.

Python rather than a shell script so it runs the same way on Windows, macOS and
Linux. Each step runs in its own process, so a failure stops the run with the
traceback from the step that failed rather than leaving a partial set of
outputs behind with no indication which are stale.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Order matters: the earlier steps write files the later ones read.
STEPS = [
    ("check_coders_construct", "every coder in models.py still builds"),
    ("check_human_labels", "matrix agrees with the human coders' files"),
    ("expand_typed_responses", "per-response detail from the typed-decision coder"),
    ("run_embed_logreg_proba", "the supervised embedding classifier's probabilities"),
    ("run_bootstrap", "kappa, differences and per-category recall with CIs"),
    ("run_typesafe_bootstrap", "the typed coder against the humans, paired CIs"),
    ("run_per_category_human", "agreement among the four humans, by category"),
    ("run_calibration", "confidence against human disagreement, three signals"),
    ("run_predicate_sweep", "predicate decomposition, thresholds and precedence"),
    ("run_stability_analysis", "whether each coder reproduces its own labels"),
    ("run_predicate_calibration", "why the decomposed condition's confidence stops working"),
    ("run_review_fraction", "whether a sample can set the review fraction"),
    ("run_encoder_robustness", "the embedding baseline under a second encoder"),
    ("make_tables", "the LaTeX table fragments"),
    ("make_fig_agreement", "fig2_agreement, how the coders cluster"),
    ("make_fig_recall", "fig3_recall, recall by category"),
    ("make_fig_radar", "fig4_radar, recall against each human coder"),
    ("make_fig_calibration", "fig5_calibration, confidence against disagreement"),
    ("make_fig_triage", "fig6_triage, confidence-guided triage"),
    ("make_fig_condition", "fig7_condition, condition and the time-point check"),
    ("make_fig_clustering", "figS2_clustering, whether the unreproducible responses cluster"),
]


def write_environment():
    """Record what actually ran, beside what it produced.

    requirements.txt is a statement of intent and drifts from the environment
    that really built the outputs. Ours did, twice: one copy pinned a pandas
    version nobody had installed, and neither copy listed matplotlib, without
    which not one figure can be drawn. Both were written by hand from memory of
    a `pip list`.

    So this asks the interpreter at the end of a successful run and writes the
    answer down. It is evidence, not configuration: nothing reads it back, and
    if it disagrees with requirements.txt then requirements.txt is wrong.
    """
    import importlib.metadata as md
    import platform
    lines = [
        "# Written by analysis/run_all.py at the end of a successful run.",
        "# The environment that produced the files in outputs/ and figures/.",
        "# Not installed from; see requirements.txt. If the two disagree, this",
        "# one is the measurement.",
        "",
        f"python {platform.python_version()} on {platform.system()} {platform.machine()}",
        "",
    ]
    for pkg in ("pandas", "numpy", "matplotlib", "scipy", "scikit-learn",
                "sentence-transformers"):
        try:
            lines.append(f"{pkg}=={md.version(pkg)}")
        except md.PackageNotFoundError:
            lines.append(f"# {pkg} not installed")
    path = HERE.parent / "outputs" / "environment.txt"
    path.write_text("\n".join(lines) + "\n")
    print(f"\nrecorded the environment in {path.relative_to(HERE.parent)}")


def main():
    width = max(len(n) for n, _ in STEPS)
    for i, (module, what) in enumerate(STEPS, 1):
        print(f"\n[{i}/{len(STEPS)}] {module:<{width}}  {what}")
        result = subprocess.run([sys.executable, str(HERE / f"{module}.py")],
                                cwd=HERE.parent)
        if result.returncode != 0:
            print(f"\nFAILED at step {i}, {module}. Nothing after it has run.")
            return result.returncode
    write_environment()
    print(f"\nAll {len(STEPS)} steps completed. Tables are in outputs/tables/, "
          "figures in figures/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
