# Collider limits

Reproduces the dijet bounds and HL-LHC estimates used in Figures 4 and 5 of
*Low-scale baryon-portal baryogenesis*.

## Run

Requires Python 3 and NumPy. From the repository root:

```sh
python3 collider/dijet.py
```

Results are saved to `collider/results/limits.json` and `curves.csv`.
Use `--output-dir PATH` to choose another directory.

| Initial state (including charge conjugates) | Current bound [TeV] | HL-LHC estimate [TeV] |
| --- | ---: | ---: |
| ds | 3.6 | 6.2 |
| db | 2.8 | 4.6 |

The `uds` and `dsc` panels use ds production; `udb` uses db. The table gives
the first exclusion boundary; the JSON output includes all excluded intervals.

## Inputs and method

- `data/production_lo.csv`: LO production rates using `NNPDF23_lo_as_0130_qed`,
  member 0, with five quark flavors and mu_F=M. The luminosity fit extends the
  2–4 TeV input grid to higher masses.
- `data/cms_qq_observed.csv`: observed narrow-qq limits digitized from
  [CMS EXO-19-012, Figure 6a](https://cms-results.web.cern.ch/cms-results/public-results/publications/EXO-19-012/CMS-EXO-19-012_Figure_006-a.pdf).

The benchmark uses |lambda|=|kappa_2|=1 and m_2/M -> 0, with Br(phi -> jj)=2/3,
acceptance 0.501, and no QCD K factor. The HL-LHC estimate evaluates the signal
at 14 TeV and rescales the observed limit by sqrt(1.41 × 138/3000)=0.2547
for 3 ab^-1, assuming statistics-dominated sensitivity.

To regenerate the production table, install LHAPDF 6 and the PDF set above, then run:

```sh
python3 collider/dijet.py --regenerate-production --output-dir collider/results-lhapdf
```
