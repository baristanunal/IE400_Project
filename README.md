# Win the Election: integer programming with Gurobi

Mixed-integer programming models, solved with **Gurobi**, for a campaign-planning problem on a 5 × 7 grid of cities:

- **Part A: win the election.** Find the smallest total investment that wins at least 18 of the 35 cities, where winning a city depends on how much is invested in its neighbouring cities (thresholds differ for inner, edge and corner cities).
- **Parts B and C: region partitioning.** With the winning cities fixed from Part A, divide the grid into 7 regions so that as many regions as possible are won.

Term project for **IE 400 Principles of Engineering Management**, Bilkent University, Fall 2022 (team of 3).
📄 [Report with the full models and results](22003747-22003617-21802251_report.pdf)

## Repository

```
src/
├── scratch.py      # the three models (Part A, B, C), solved one after another, plus a heat-map of the investments
├── exps.txt        # expected investment per city (5 × 7)
└── w_values.txt    # winning cities found in Part A, used by Parts B and C
22003747-22003617-21802251_report.pdf
```

## Running

Requires Python 3, a Gurobi licence (the free academic licence works), and `gurobipy`, `numpy`, `matplotlib` and `seaborn`.

```bash
cd src
python scratch.py
```

## Team

Mert Ünlü, Barış Tan Ünal, Umut Ege Özdemir
