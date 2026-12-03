# Marketing Mix Modeling with Google Meridian

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MariuszMikolajewski/meridian-mmm-demo/blob/main/notebooks/01_meridian_mmm.ipynb)

**Question:** *How much revenue does each marketing channel really bring, and how should the budget be split?*

This project fits a Bayesian Marketing Mix Model with [Google Meridian](https://developers.google.com/meridian)
on a **synthetic dataset with a known ground truth**. Because the true ROI of every channel is set in the
simulator, the notebook can check whether the model actually recovers it, which is the first thing worth
knowing before trusting any MMM in production.

## What's inside

| Path | What it does |
|---|---|
| `src/simulate_data.py` | Generates 3 years of weekly data for 20 regions and 4 channels (TV, Search, Social, Display) with adstock (carry-over) and Hill saturation. Writes the data and the ground truth. |
| `data/simulated_mmm.csv` | The generated dataset (3,120 geo-week rows). |
| `data/ground_truth.json` | True ROI and the parameters used to generate the data. |
| `notebooks/01_meridian_mmm.ipynb` | The full workflow: input data → ROI priors → MCMC → diagnostics → estimated vs. true ROI → response curves → budget optimisation. |

## Ground truth

| Channel | True ROI | Carry-over (adstock decay) | Flighting |
|---|---|---|---|
| TV | 1.8 | 0.70 | 6-week bursts |
| Search | 3.5 | 0.10 | always on |
| Social | 1.2 | 0.35 | always on |
| Display | 0.6 | 0.25 | always on |

Media drives about 14% of revenue; the rest is baseline, seasonality, promotions and competitor pressure.

## Method

- **Geo-level hierarchical model:** 20 regions give the model far more variation to learn from than one national series.
- **ROI priors:** Meridian parameterises media effects directly by ROI, so business knowledge (lift tests, earlier studies) can enter the model in a form stakeholders understand.
- **Controls:** promotions and a competitor index are modelled explicitly, so media is not credited for effects it did not cause.
- **Diagnostics first:** R-hat, model fit and Meridian's model review run before any ROI is read.
- **Budget optimisation:** the optimiser reallocates a fixed budget toward channels with higher *marginal* ROI.

## How to run

**Colab (recommended, GPU):** click the badge above and run all cells.

**Locally:**

```bash
git clone https://github.com/MariuszMikolajewski/meridian-mmm-demo.git
cd meridian-mmm-demo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/simulate_data.py          # optional: regenerate the data
jupyter notebook notebooks/01_meridian_mmm.ipynb
```

Meridian requires Python 3.11–3.13. A GPU is recommended for sampling.

## Why synthetic data?

I use Meridian at work, but company data stays at the company. A simulator with a known answer is also a better
teaching tool: it shows when the model is right, when it is uncertain, and why credible intervals matter.

## Author

**Mariusz Mikołajewski**: Senior Analyst / Data Scientist (Marketing Mix Modeling, Machine Learning, GenAI)
[LinkedIn](https://www.linkedin.com/in/mariusz-miko%C5%82ajewski-5416b971)
