# Dry-Weather Signal Analysis for a Commercial Microwave Link

This project uses Python to quantify how closely two directions of an E-band commercial microwave link track each other during dry weather. It combines time-series analysis, day-block bootstrapping, and channel diagnostics to examine how atmospheric gas attenuation and baseline changes contribute to measured signal loss. The analysis uses the [dataset archived on Zenodo](https://doi.org/10.5281/zenodo.5013463).

## Contents

- `scripts/analysis.py`: deterministic CPU analysis, figures, correlations, block-bootstrap intervals and diagnostics
- `results/results.json`: generated numerical results
- `results/correlation_table.csv`, `results/weekly_diagnostics.csv`: tabulated results
- `results/figures/`: five figures used by the report
- `report/report.tex`: LaTeX source for the technical report
- [Technical report (PDF)](report/report.pdf)
- `.github/workflows/build-report.yml`: compiles LaTeX and commits a refreshed PDF when the report source changes

## Main results

One bidirectional 4.866 km CML: 73.5 GHz A→B and 83.5 GHz B→A. There are 39,105 complete dry pairs. Pearson r = 0.872, Spearman rho = 0.911; the five-minute first-difference correlation is 0.538. Day-block bootstrap 95% interval for pooled Pearson r: 0.851–0.890.

Theoretical gas attenuation is a strong correlate of the observed loss: fitted regression R² values are 0.607 (73.5 GHz) and 0.811 (83.5 GHz). **These are not equivalent to direct-subtraction variance reduction**, which is 47.4% and 79.5%, respectively. The residual inter-channel correlation after direct subtraction is 0.362.

The 73.5 GHz channel displays an increase in values **rounding to 51.2 dB at 0.1 dB precision** and a reduced apparent response to theoretical gas attenuation after approximately mid-May. This is a diagnostic observation, not proof of a sensor failure or an objectively estimated change point.

## Rebuild the report

The GitHub Actions workflow builds the PDF on changes to the LaTeX source. To rebuild locally, with LaTeX installed:

```bash
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
```

To rerun the analysis, unpack the Zenodo archive preserving its directory structure, then:

```bash
uv run python -I scripts/analysis.py /path/to/unpacked/dataset results
```

The source data are not included in this repository. The analysis is CPU-only and uses a fixed random seed. AI assistance was used in the analysis/report workflow; the author takes responsibility for the conclusions.
