# Project 4 — Deep Learning Systems

Image classification on Fashion-MNIST with a PyTorch CNN. A baseline model is
compared against an otherwise-identical model with Dropout (p = 0.3) added.
The single variable changed between the two configurations is regularization.

## Deliverables

- [`deep_learning.ipynb`](deep_learning.ipynb) — notebook (loads dataset, trains
  baseline + experimental, evaluates and compares).
- [`Deep_Learning_Systems_Analysis_Report.pdf`](Deep_Learning_Systems_Analysis_Report.pdf)
  / [`.md`](Deep_Learning_Systems_Analysis_Report.md) — written report (9
  required sections, with figures and references).
- [`requirements.txt`](requirements.txt) — exact environment, generated via
  `pip freeze`.
- `report_figures/` — figures referenced by the PDF report.

## How to run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook deep_learning.ipynb
```

The Fashion-MNIST dataset is auto-downloaded on first run via
`torchvision.datasets.FashionMNIST(..., download=True)`; no manual download is
required.

**Windows note.** PyTorch on Windows requires the Microsoft Visual C++
Redistributable (x64). Some transitive Jupyter packages also need long-path
support enabled.

## Headline results

| Model                          | Test accuracy | Test loss |
| ------------------------------ | ------------- | --------- |
| Baseline (no dropout)          | 90.81 %       | 0.2521    |
| Experimental (dropout p = 0.3) | 90.19 %       | 0.2755    |

The headline numbers are tied; the *behavioral* difference (per-class accuracy
shifts and the train/validation gap) is the substance of the report.
