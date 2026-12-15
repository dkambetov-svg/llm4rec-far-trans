"""Convert paper_draft.md to IEEE LaTeX: python -m methods.classical.to_latex

paper_classical.tex holds the sections to \\input into the team paper,
paper_classical_main.tex is a wrapper to preview them alone on Overleaf.
"""
import re
from pathlib import Path

HERE = Path(__file__).parent
KEYS = {"1": "fartrans", "2": "lambdamart", "3": "lightgbm"}
SKIP = ("Results still missing", "Credit", "References")
WIDE = {"1", "3", "3b"}


def inline(s):
    s = re.sub(r"2\^\(−age/30\)", "@POW@", s)
    s = re.sub(r"([\\&%#_$])", r"\\\1", s)
    s = re.sub(r"\[(\d(?:, \d)*)\]", lambda m: "\\cite{%s}" % ",".join(KEYS[k] for k in m[1].split(", ")), s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"\*(.+?)\*", r"$\1$", s)
    s = re.sub(r"−(\d[\d.]*)", r"$-$\1", s)
    s = s.replace("@POW@", r"$2^{-\mathrm{age}/30}$").replace("TBD", r"\textbf{TBD}")
    if not s.isascii():
        raise ValueError(f"unhandled symbol: {sorted(set(c for c in s if ord(c) > 127))}")
    return s


def table(caption, lines):
    number, title = re.match(r"\*\*Table (\w+)\. (.+?)\*\*", caption).groups()
    note = caption.split("**", 2)[2].strip()
    rows = [[c.strip() for c in l.strip("|").split("|")] for l in lines]
    align = "".join("r" if c.endswith(":") else "l" for c in rows[1])
    env = "table*" if number in WIDE else "table"
    out = [f"\\begin{{{env}}}[t]", f"\\caption{{{inline((title + ' ' + note).strip())}}}",
           f"\\label{{tab:classical-{number}}}", "\\centering"]
    body = [f"\\begin{{tabular}}{{{align}}}", "\\hline", " & ".join(map(inline, rows[0])) + r" \\", "\\hline"]
    body += [" & ".join(map(inline, r)) + r" \\" for r in rows[2:]] + ["\\hline", "\\end{tabular}"]
    if env == "table" and len(rows[1]) > 2:
        body = ["\\resizebox{\\columnwidth}{!}{%", *body[:-1], body[-1] + "}"]
    return "\n".join(out + body + [f"\\end{{{env}}}"])


def convert(text):
    out = ["% Generated from paper_draft.md by to_latex.py. Edit the draft, not this file."]
    for section in text.split("\n## ")[1:]:
        title, _, body = section.partition("\n")
        if title.startswith(SKIP):
            continue
        out.append(f"\\section{{{inline(title)}}}")
        blocks, i = [b for b in body.strip().split("\n\n") if b.strip()], 0
        while i < len(blocks):
            b = blocks[i].strip()
            if b.startswith("**Table"):
                i += 1
                out.append(table(b, blocks[i].strip().splitlines()))
            elif b.startswith("- "):
                out.append("\\begin{itemize}\n" + "\n".join("\\item " + inline(l[2:]) for l in b.splitlines()) + "\n\\end{itemize}")
            elif b.startswith("|"):
                raise ValueError("table without a caption")
            else:
                out.append(inline(b))
            i += 1
    return "\n\n".join(out) + "\n"


MAIN = r"""% Preview of the classical sections only. Compile with pdfLaTeX, e.g. on Overleaf.
\documentclass[conference]{IEEEtran}
\usepackage[T1]{fontenc}
\usepackage{graphicx}
\begin{document}
\title{Classical Sections, Preview}
\maketitle
\input{paper_classical}
\begin{thebibliography}{3}
\bibitem{fartrans} J. Sanz-Cruzado et al., ``FAR-Trans: An Investment Dataset for Financial Asset Recommendation,'' arXiv:2407.08692, 2024.
\bibitem{lambdamart} C. J. C. Burges, ``From RankNet to LambdaRank to LambdaMART: An Overview,'' Microsoft Research, Tech. Rep. MSR-TR-2010-82, 2010.
\bibitem{lightgbm} G. Ke et al., ``LightGBM: A Highly Efficient Gradient Boosting Decision Tree,'' in NeurIPS, 2017.
\end{thebibliography}
\end{document}
"""

if __name__ == "__main__":
    tex = convert((HERE / "paper_draft.md").read_text(encoding="utf8"))
    (HERE / "paper_classical.tex").write_text(tex, encoding="utf8", newline="\n")
    (HERE / "paper_classical_main.tex").write_text(MAIN, encoding="utf8", newline="\n")
    print(len(tex.split()), "words,", tex.count("\\begin{tabular}"), "tables,", tex.count("TBD"), "TBD")
