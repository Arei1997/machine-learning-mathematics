# Machine Learning Mathematics

My self-study notes on the mathematics of machine learning.

## Roadmap

| Stage | Topic | Main source | Status |
|---|---|---|---|
| 0 | Foundations: functions, exp/log, Σ/Π, sets, proofs | — | Done |
| 1 | Linear algebra | MML ch. 2–4, 3Blue1Brown, Strang | Done (notes + NumPy exercises) |
| 2 | Calculus & matrix calculus | MML ch. 5, Parr & Howard | |
| 3 | Probability | MML ch. 6, Blitzstein & Hwang, MacKay ch. 2 | |
| 4 | Statistics (MLE, MAP) | MML ch. 8–9, Wasserman, MacKay Part IV | |
| 5 | Optimisation | MML ch. 7, Boyd & Vandenberghe | |
| 6 | Information theory | MacKay ch. 1, 4–6 | |
| 7 | Capstone | MML ch. 10–12, Bishop PRML | |

MML = *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong).

## Structure

Each stage has its own folder with LaTeX source (`.tex`), compiled PDF and, from Stage 1, a NumPy companion script.

Build a PDF locally with:

```bash
pdflatex stage0-foundations.tex
```
