"""Plot the 10 ps CH3/Pt polarization response or a fixed-geometry comparison."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import adsorbate_figure_style as theme

CHANNELS = ("ppp", "ssp", "sps", "pss")
BAND_TABLE = Path(__file__).resolve().with_name("band-families.csv")
FAMILIES = ("umbrella", "bend", "bend2", "stretch", "stretch_envelope")

def read_bands(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        bands = list(csv.DictReader(source))
    if [r["family"] for r in bands] != list(FAMILIES):
        raise ValueError(f"Expected the five audited band families in {path}")
    return [(r["family"], float(r["lower_cm1"]), float(r["upper_cm1"])) for r in bands]

def mark_feature(ax, axis, curve, window, text, offset, *, circle=False):
    subset = np.flatnonzero((axis >= window[0]) & (axis <= window[1]))
    i = subset[np.argmax(curve[subset])]
    if i == subset[0] or i == subset[-1]:
        raise ValueError(f"No resolved maximum inside {window}")
    if circle:
        ax.plot(axis[i], curve[i], marker='o', ms=4.2, mfc='white', mec=theme.CORRECTED,
                mew=.9, zorder=4)
    ax.annotate(text, (axis[i], curve[i]), xytext=offset, textcoords="offset points",
                ha="center", va="center", fontsize=8, color=theme.INK,
                arrowprops=dict(arrowstyle="-", color=theme.CONTROL, lw=.65,
                                shrinkB=3 if circle else 1.6))


def render_dynamic(axis, curves, out, stem, bands):
    theme.apply_style()
    limits = {key: (lo, hi) for key, lo, hi in bands}
    # For display, both stretch bands include the unresolved shoulders.
    # The separate peak-search intervals in the source table retain their limits.
    shaded_bands = [
        (limits["umbrella"], "#ECE7DA", .65),
        (limits["bend"], "#DDE9E6", .65),
        (limits["bend2"], "#DDE9E6", .52),
        ((limits["stretch"][0], 2927.5), "#D69081", .32),
        ((2919.0, limits["stretch_envelope"][1]), "#7E9DBD", .33),
    ]
    zoom = (2710, 3130)
    fig, axes = plt.subplots(4, 2, figsize=(7.05, 5.0), sharex="col", sharey=True)
    fig.subplots_adjust(left=.09, right=.981, bottom=.105, top=.913, wspace=.15, hspace=.105)
    for i, (overview, detail) in enumerate(axes):
        ch = CHANNELS[i]
        curve = curves[ch]
        for ax in (overview, detail):
            ax.plot(axis, curve, lw=1.0, color=theme.CORRECTED)
            ax.set(ylim=(-.045, 1.16), yticks=[0,.5,1])
            ax.spines["left"].set_bounds(0,1)
            if i < 3:
                ax.spines["bottom"].set_visible(False)
                ax.tick_params(axis="x", bottom=False)
        overview.set(xlim=(850,3400), xticks=[1000,1500,2000,2500,3000])
        overview.text(.012,.94, f"({'abcd'[i]})  {ch}", transform=overview.transAxes,
                      va="top", fontsize=9, fontweight="bold")
        detail.set(xlim=zoom, xticks=[2750,2850,2950,3050])
        for (lo, hi), color, opacity in shaded_bands:
            for ax in (overview, detail):
                if hi > ax.get_xlim()[0] and lo < ax.get_xlim()[1]:
                    ax.axvspan(lo, hi, facecolor=color, alpha=opacity, linewidth=0, zorder=0)
        overview.axvspan(*zoom, facecolor="none", edgecolor=theme.INK, linestyle=(0,(3,2)),
                         linewidth=.75, clip_on=False, zorder=2.5)
        if ch in ("ppp","ssp"):
            mark_feature(detail, axis, curve, (2767,2779), r"$2\delta(\mathrm{E})$",
                         (17,12) if ch == "ppp" else (7,19), circle=True)
            mark_feature(detail, axis, curve, (2892,2910), r"$\nu(\mathrm{A}_1)$", (-16,0))
        if ch == "ssp":
            mark_feature(overview, axis, curve, limits["umbrella"], r"$\delta(\mathrm{A}_1)$", (27,-3))
        if ch == "sps":
            mark_feature(overview, axis, curve, limits["bend"], r"$\delta(\mathrm{E})$", (14,12))
        if ch == "pss":
            detail.text(3087,.91,r"$\nu(\mathrm{E})$", ha="center", fontsize=8)
    axes[0,0].set_title("Full spectrum", loc="left", fontweight="bold")
    axes[0,1].set_title("Bend overtone and C–H stretches", loc="left", fontweight="bold")
    for ax in axes[-1]:
        ax.set_xlabel(r"Wavenumber (cm$^{-1}$)")
    fig.supylabel(r"$|\chi_{\mathrm{eff}}^{(2)}|^2$", x=.014, fontsize=8)
    save_figure(fig,out,stem)


def render(axis, curves, rows, out, stem, *, bands=()):
    if bands:
        return render_dynamic(axis, curves, out, stem, bands)
    theme.apply_style()
    fig, axs = plt.subplots(4, 1, figsize=(6.65, 5.30), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.981, top=.985,
                        bottom=.105, hspace=.16)
    # Irreps describe the constituent vibrations, including in the two-quantum labels.
    labels = {"umbrella":(r"$\delta(\mathrm{A}_1)$", 8, 5),
              "bend":(r"$\delta(\mathrm{E})$", 9, 6),
              "umbrella2":(r"$2\delta(\mathrm{A}_1)$", -7, 6),
              "combination":(r"$\delta(\mathrm{A}_1)+\delta(\mathrm{E})$", -7, 8),
              "bend2":(r"$2\delta(\mathrm{E})$", -10, 4),
              "stretch":(r"$\nu(\mathrm{A}_1)$", 11, 6),
              "asymstretch":(r"$\nu(\mathrm{E})$", 10, 4)}
    for ax, letter, ch in zip(axs, "abcd", CHANNELS):
        ax.text(.012, .925, f"({letter})  {ch}", transform=ax.transAxes,
                fontsize=9.5, ha="left", va="top")
        ax.plot(axis, curves[ch], lw=1.35, color=theme.CORRECTED)
        visible = [r for r in rows if r["polarization"] == ch and r["included_in_label_group"]]
        for key, (label, dx, dy) in labels.items():
            group = [r for r in visible if r["family"] == key]
            if not group:
                continue
            peak = max(group, key=lambda r:r["normalized_height"])
            ax.annotate(label, (peak["peak_cm1"],peak["normalized_height"]),
                        xytext=(dx,dy), textcoords="offset points", color=theme.INK,
                        fontsize=8, ha="center", va="bottom",
                        arrowprops=dict(arrowstyle="-",color=theme.CONTROL,lw=.5,shrinkA=1,shrinkB=1))
        ax.set(xlim=(850, 3400), ylim=(-.045, 1.28), yticks=[0, .5, 1],
               xticks=[1000, 1500, 2000, 2500, 3000])
        ax.spines["left"].set_bounds(0, 1)
        if ax is not axs[-1]:
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    axs[-1].set_xlabel(r"Wavenumber (cm$^{-1}$)")
    fig.supylabel(r"$|\chi_{\mathrm{eff}}^{(2)}|^2$", x=.018, fontsize=8)
    save_figure(fig,out,stem)


def save_figure(fig, out, stem):
    fig.savefig(out/(stem+".pdf"))
    fig.savefig(out/(stem+".svg"))
    fig.savefig(out/(stem+".png"), dpi=450)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data", type=Path, help="Fixed-geometry spectrum and peak table directory")
    inputs.add_argument("--dynamic", type=Path, help="10 ps polarized-spectra.csv from the archived replay")
    parser.add_argument("--bands", type=Path, default=BAND_TABLE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.dynamic:
        receipt = json.loads(args.dynamic.with_name("spectrum-receipt.json").read_text(encoding="utf-8"))
        if (receipt["display_window_fs"] != 10000 or not receipt["unbroadened_resonant_only"]
                or hashlib.sha256(args.dynamic.read_bytes()).hexdigest() != receipt["spectra_sha256"]):
            raise ValueError("Expected the verified unbroadened 10 ps resonant spectrum")
        table = np.genfromtxt(args.dynamic, delimiter=",", names=True)
        axis = table["wavenumber_cm1"]
        np.testing.assert_array_equal(axis, np.arange(850, 3400.01, .25))
        curves = {}
        for ch in CHANNELS:
            field = table[ch + "_real"] + 1j * table[ch + "_imag"]
            raw = np.abs(field) ** 2
            curves[ch] = table[ch + "_normalized"]
            np.testing.assert_allclose(curves[ch], raw / raw.max(), atol=1e-12, rtol=1e-12)
        render(axis, curves, [], args.out, "methyl-polarized-sfg-10ps",
               bands=read_bands(args.bands))
        return
    spectra = np.genfromtxt(args.data / "corrected-spectra.csv", delimiter=",", names=True)
    with (args.data / "peak-assignments.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        row["included_in_label_group"] = row["included_in_label_group"] == "True"
        row["peak_cm1"] = float(row["peak_cm1"])
        row["normalized_height"] = float(row["normalized_height"])
    curves = {p: spectra[p + "_normalized"] for p in CHANNELS}
    render(spectra["wavenumber_cm1"], curves, rows, args.out, "methyl-polarized-sfg")


if __name__ == "__main__":
    main()
