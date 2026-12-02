#!/usr/bin/env python3
"""Reproduce the single-production dijet estimates used in Figures 4 and 5."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
FB_PER_GEV2 = 3.893793721e11
PDF_SET = "NNPDF23_lo_as_0130_qed"
ACCEPTANCE = 0.501
BR_JJ = 2.0 / 3.0
HL_SCALE = np.sqrt(1.41 * 138.0 / 3000.0)


def read_production(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("mass_GeV", "energy_GeV", "sigma_lambda1_fb", "fit_weight"):
            row[key] = float(row[key])
            if not np.isfinite(row[key]) or row[key] <= 0:
                raise ValueError(f"Invalid {key}: {row}")
        if row["channel"] not in ("ds", "db") or row["mass_GeV"] >= row["energy_GeV"]:
            raise ValueError(f"Invalid production input: {row}")
    return rows


def regenerate_production(rows):
    """Regenerate the grid with five-flavor PDFs and mu_F=M (requires LHAPDF)."""
    import lhapdf

    lhapdf.setVerbosity(0)
    pdf = lhapdf.mkPDF(PDF_SET, 0)
    result = []
    for row in rows:
        mass, energy = row["mass_GeV"], row["energy_GeV"]
        y = np.linspace(-np.log(energy / mass), np.log(energy / mass), 501)
        x1 = np.minimum(mass / energy * np.exp(y), 1.0)
        x2 = np.minimum(mass / energy * np.exp(-y), 1.0)
        a, b = (1, 3) if row["channel"] == "ds" else (1, 5)
        fs = {pid: tuple(np.array([pdf.xfxQ(pid, float(x), mass) / x for x in xs])
                         for xs in (x1, x2)) for pid in (a, b, -a, -b)}
        density = (fs[a][0] * fs[b][1] + fs[b][0] * fs[a][1]
                   + fs[-a][0] * fs[-b][1] + fs[-b][0] * fs[-a][1])
        # Trapezoidal quadrature, compatible with NumPy 1.x and 2.x.
        luminosity = np.sum(0.5 * (density[1:] + density[:-1]) * np.diff(y))
        result.append(dict(row, sigma_lambda1_fb=float(
            np.pi / (6 * energy**2) * luminosity * FB_PER_GEV2)))
    return result


def fit_luminosity(rows, channel):
    selected = [row for row in rows if row["channel"] == channel]
    mass, energy, sigma, weight = np.array([
        [r[k] for k in ("mass_GeV", "energy_GeV", "sigma_lambda1_fb", "fit_weight")]
        for r in selected]).T
    tau = (mass / energy)**2
    luminosity = sigma / FB_PER_GEV2 * 6 * energy**2 / np.pi
    design = np.column_stack((np.ones_like(tau), -np.log(tau), np.log1p(-np.sqrt(tau))))
    coefficients = np.linalg.lstsq(design * np.sqrt(weight[:, None]),
                                  np.log(luminosity) * np.sqrt(weight), rcond=None)[0]
    rms = np.sqrt(np.average((design @ coefficients - np.log(luminosity))**2,
                             weights=weight))
    return coefficients, float(rms)


def visible_signal(mass, energy, coefficients):
    ln_a, b, c = coefficients
    tau = (np.asarray(mass) / energy)**2
    luminosity = np.exp(ln_a) * tau**(-b) * (1 - np.sqrt(tau))**c
    return np.pi / (6 * energy**2) * luminosity * FB_PER_GEV2 * BR_JJ * ACCEPTANCE


def excluded_intervals(masses, signal, limit):
    """Find every crossing, using bisection on brackets from a dense mass grid."""
    def difference(mass):
        return float(np.log(signal(mass) / limit(mass)))

    values = np.log(signal(masses) / limit(masses))
    roots = [float(m) for m, value in zip(masses, values) if value == 0]
    for i in np.flatnonzero(values[:-1] * values[1:] < 0):
        lo, hi = float(masses[i]), float(masses[i + 1])
        for _ in range(45):
            mid = (lo + hi) / 2
            if difference(lo) * difference(mid) > 0:
                lo = mid
            else:
                hi = mid
        roots.append((lo + hi) / 2)
    roots = sorted(set(roots))
    boundaries = sorted(set([float(masses[0]), *roots, float(masses[-1])]))
    intervals = [[lo, hi] for lo, hi in zip(boundaries[:-1], boundaries[1:])
                 if difference((lo + hi) / 2) > 0]
    return roots, intervals


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--regenerate-production", action="store_true",
                        help="Recompute the supplied production grid with LHAPDF before fitting")
    args = parser.parse_args()
    rows = read_production(DATA / "production_lo.csv")
    if args.regenerate_production:
        rows = regenerate_production(rows)
    cms = np.genfromtxt(DATA / "cms_qq_observed.csv", delimiter=",", names=True)
    cms_mass, cms_limit = cms["mass_GeV"], cms["limit_sigma_Br_A_fb"]
    if (not np.all(np.isfinite(cms_mass)) or not np.all(np.isfinite(cms_limit))
            or np.any(np.diff(cms_mass) <= 0) or np.any(cms_limit <= 0)):
        raise ValueError("CMS input must contain finite, increasing masses and positive limits")
    # Scan only the common range covered by the CMS curve and the adopted study.
    minimum, maximum = max(2000.0, float(cms_mass[0])), float(cms_mass[-1])
    masses = np.linspace(minimum, maximum, int(np.ceil(maximum - minimum)) + 1)
    output = {
        "pdf": PDF_SET, "pdf_member": 0, "muF": "M",
        "production_inputs": "regenerated" if args.regenerate_production else "supplied",
        "lambda_abs": 1.0, "kappa2_abs": 1.0, "m2_over_M": 0.0,
        "Br_jj": BR_JJ, "acceptance": ACCEPTANCE, "K_QCD": 1.0,
        "cms_luminosity_fb_inv": 137.0, "scaling_reference_luminosity_fb_inv": 138.0,
        "HL_luminosity_fb_inv": 3000.0, "background_energy_factor": 1.41,
        "HL_limit_multiplier": float(HL_SCALE), "scan_range_GeV": [minimum, maximum],
        "limit_input": "CMS observed narrow-qq; HL uses a scaled observed limit",
        "channels": {},
    }
    curves = []
    for channel in ("ds", "db"):
        coefficients, rms = fit_luminosity(rows, channel)
        result = {"fit_lnA_b_c": coefficients.tolist(), "fit_log_rms": rms}
        for name, energy, factor in (("current", 13000.0, 1.0), ("HL", 14000.0, HL_SCALE)):
            signal = lambda m: visible_signal(m, energy, coefficients)
            limit = lambda m: np.exp(np.interp(m, cms_mass, np.log(cms_limit))) * factor
            roots, intervals = excluded_intervals(masses, signal, limit)
            # Figures 4/5 show the upper end of the first excluded interval.
            first_boundary = intervals[0][1] if intervals and intervals[0][0] == minimum else None
            if first_boundary == maximum:
                first_boundary = None  # A grid endpoint is not a measured crossing.
            result[name] = {"energy_GeV": energy, "crossings_GeV": roots,
                            "excluded_intervals_in_scan_GeV": intervals,
                            "first_boundary_GeV": first_boundary}
            curves.extend(dict(channel=channel, scenario=name, mass_GeV=float(m),
                               signal_sigma_Br_A_fb=float(s), limit_sigma_Br_A_fb=float(u))
                          for m, s, u in zip(masses, signal(masses), limit(masses)))
        output["channels"][channel] = result
        def boundary_label(name):
            boundary = result[name]["first_boundary_GeV"]
            return "no first boundary in scan" if boundary is None else f"{boundary/1000:.3f} TeV"

        print(f"{channel}: current {boundary_label('current')}; HL {boundary_label('HL')}")
        print("  Current excluded intervals within scan (GeV):",
              result["current"]["excluded_intervals_in_scan_GeV"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "limits.json").write_text(json.dumps(output, indent=2) + "\n")
    write_csv(args.output_dir / "curves.csv", curves)
    if args.regenerate_production:
        write_csv(args.output_dir / "production_lo.csv", rows)
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
