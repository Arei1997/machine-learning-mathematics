# Machine Learning Mathematics

My self-study notes on the mathematics of machine learning.

## Roadmap

| Stage | Topic | Main source | Status |
|---|---|---|---|
| 0 | Foundations: functions, exp/log, Σ/Π, sets, proofs | — | Done |
| 1 | Linear algebra | MML ch. 2–4, 3Blue1Brown, Strang | Done (notes + NumPy exercises) |
| 2 | [Calculus & matrix calculus](stage-2-calculus/stage2-calculus.pdf) | MML ch. 5, Parr & Howard | Done (notes + [NumPy exercises](stage-2-calculus/stage2_numpy.py)) |
| 3 | [Probability](stage-3-probability/stage3-probability.pdf) | MML ch. 6, Blitzstein & Hwang, MacKay ch. 2 | Done (notes + [NumPy exercises](stage-3-probability/stage3_numpy.py)) |
| 4 | [Statistics (MLE, MAP)](stage-4-statistics/stage4-statistics.pdf) | MML ch. 8–9, Wasserman, MacKay Part IV | Done (notes + [NumPy exercises](stage-4-statistics/stage4_numpy.py)) |
| 5 | Optimisation | MML ch. 7, Boyd & Vandenberghe | |
| 6 | Information theory | MacKay ch. 1, 4–6 | |
| 7 | Capstone | MML ch. 10–12, Bishop PRML | |

MML = *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong).

## Structure

Each completed stage has its own folder with LaTeX source (`.tex`), compiled PDF and a NumPy companion script.

From the repo root, run a companion with Python and NumPy installed, or let uv supply NumPy.

```bash
python stage-2-calculus/stage2_numpy.py
# or
uv run --with numpy python stage-2-calculus/stage2_numpy.py
```

To rebuild a PDF, run pdfLaTeX twice from the stage folder to populate the contents page. Tectonic handles the repeat passes automatically.

```bash
cd stage-2-calculus
pdflatex stage2-calculus.tex
pdflatex stage2-calculus.tex
# or
tectonic stage2-calculus.tex
```
