"""Broadband noise floor (plan P5, D3): spread of the broadband metrics over ROM inlet-noise realisations.

Reads the CSV of `broadband.py analyse` run over <closure> and <closure>_ns<k> (k = 2..5); seed 1 is the run without
suffix. Prints, per case and closure, mean and sd over the realisations of pdf_dist, crest_ratio and wavelength
(relative to DNS), then the case-mean metric per realisation (its sd is the noise floor of the headline number).

    python ml/structured_closure/noise_floor.py [--csv .../rom/broadband/broadband_noise_floor.csv]
"""
import argparse, os, re
import pandas as pd

B = os.path.join(os.environ["THINFILM_STORE"], "codes/ml-models/structured_closure/rom/broadband")
LABEL = {"lavalle": "Lavalle", "mlp_lumped_s0.5_L10_ext22_seed0_sg2": "final s0"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(B, "broadband_noise_floor.csv"))
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    dns = df[df.closure == "DNS"].set_index("case")
    df = df[df.closure != "DNS"].copy()
    m = df.closure.str.extract(r"^(.*?)(?:_ns(\d+))?$")
    df["base"], df["ns"] = m[0], m[1].fillna("1").astype(int)
    df["lam_ratio"] = df.wavelength / df.case.map(dns.wavelength)
    df["label"] = df.base.map(LABEL).fillna(df.base)

    g = df.groupby(["case", "label"])
    t = g.agg(n=("ns", "size"), pdf_mean=("pdf_dist", "mean"), pdf_sd=("pdf_dist", "std"),
              crest_mean=("crest_ratio", "mean"), crest_sd=("crest_ratio", "std"),
              lam_mean=("lam_ratio", "mean"), lam_sd=("lam_ratio", "std"))
    pd.set_option("display.width", 160)
    print("Per case, over noise realisations (ratios relative to DNS):")
    print(t.round(3).to_string())

    per = df.groupby(["label", "ns"]).pdf_dist.mean().unstack("label")
    print("\nCase-mean PDF distance per realisation:")
    print(per.round(3).to_string())
    print("\nmean / sd over realisations:")
    print(pd.DataFrame({"mean": per.mean(), "sd": per.std(), "min": per.min(), "max": per.max()}).round(3).to_string())
    d = per.iloc[:, 0] - per.iloc[:, 1]
    print(f"\npaired difference {per.columns[0]} - {per.columns[1]}: mean {d.mean():.3f}, sd {d.std():.3f}, min {d.min():.3f}")
    print(f"mean per-case sd of pdf_dist: " + ", ".join(f"{k} {v:.3f}" for k, v in t.pdf_sd.groupby(level='label').mean().items()))


if __name__ == "__main__":
    main()
