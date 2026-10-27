"""Write APA 7 table fragments for the manuscript to \\input.

A table script emits a fragment here and the manuscript includes it, so a value
cannot drift from the CSV it came from without the fragment changing too. Only
the human agreement table reaches the manuscript this way; the agreement summary
and per-category recall tables are typed into it from their CSVs.

APA 7 style, as Behavior Research Methods expects it: horizontal rules only, no
vertical rules, no colour, no row striping. Leading zeros are dropped on
anything bounded by plus or minus one. Test statistics carry two decimals and p
three. The note sits below the table.
"""
from pathlib import Path


def esc(text):
    """Escape the LaTeX specials that appear in category names and model labels."""
    out = str(text)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}")):
        out = out.replace(a, b)
    return out


def write_table(path: Path, caption: str, colspec: str, header, rows, note=None,
                label=None, group_rows=None, wide=False, tabcolsep="4pt"):
    """Write one APA 7 table.

    header      list of column headings, already formatted for LaTeX
    rows        list of lists; cells are used verbatim, so escape before calling
    group_rows  optional {row index: heading} inserting an italic spanning row
                before that row, for grouping categories or coder classes
    wide        True emits table* to span both columns. A table wider than about
                six columns will run past a single column and must set this.

    The manuscript is two-column, which constrains the output in three ways that
    are easy to get wrong. Placement is [t]: [htbp] silently degrades in a
    two-column layout. The note is emitted as plain text, because \\begin{tablenotes}
    needs the threeparttable package and fails as three hard LaTeX errors that
    nonstopmode will swallow, leaving a PDF that looks correct with its notes
    missing. Font and column separation are set here so the manuscript does not
    have to wrap the result in \\resizebox.
    """
    n = len(header)
    env = "table*" if wide else "table"
    out = [f"\\begin{{{env}}}[t]", "\\centering",
           f"\\caption{{{caption}}}"]
    if label:
        out.append(f"\\label{{{label}}}")
    # A two-column float set with plain tabular sits centred at its natural
    # width with white space either side. tabular* with a stretching intercolumn
    # skip fills the text width instead. Single-column fragments stay plain:
    # they are narrow enough that stretching them only spreads the columns out.
    begin = ("\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}" + colspec + "}"
             if wide else "\\begin{tabular}{" + colspec + "}")
    out += ["\\footnotesize",
            f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}",
            begin, "\\toprule",
            " & ".join(header) + " \\\\", "\\midrule"]
    for i, row in enumerate(rows):
        if group_rows and i in group_rows:
            out.append(f"\\multicolumn{{{n}}}{{l}}{{\\textit{{{group_rows[i]}}}}} \\\\")
        if len(row) != n:
            raise ValueError(f"row {i} has {len(row)} cells, header has {n}")
        out.append(" & ".join(str(c) for c in row) + " \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular*}" if wide else "\\end{tabular}")
    if note:
        # The blank line is load-bearing. \vspace straight after \end{tabular}
        # does not end the paragraph, so the tabular box and the note text set as
        # one paragraph: the note prints beside the table and the table drifts
        # left out of its centring. It compiles without a murmur either way.
        out += ["", "\\vspace{2pt}",
                "{\\footnotesize\\raggedright \\textit{Note.} " + note + "\\par}"]
    out.append(f"\\end{{{env}}}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")
    print(f"wrote {path.name}  ({len(rows)} rows)")
