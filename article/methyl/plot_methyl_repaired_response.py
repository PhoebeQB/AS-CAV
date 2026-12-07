"""Draw the paired 10 ps methyl spectra on the original 200 K environment histories."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

import adsorbate_figure_style as theme


def save(fig, target):
    for fmt in ("png", "pdf"):
        fig.savefig(target.with_suffix("." + fmt), dpi=350)
    plt.close(fig)


def peak_top(x, curve, limits):
    """Refine the sampled maximum by a parabola through its three nearest points."""
    indices = np.flatnonzero((x >= limits[0]) & (x <= limits[1]))
    i = indices[np.argmax(curve[indices])]
    if i in (indices[0], indices[-1]):
        raise ValueError(f"No interior peak in {limits}")
    a, b, c = np.polyfit(x[i-1:i+2] - x[i], curve[i-1:i+2], 2)
    dx = -b / (2 * a)
    return x[i] + dx, c + b * dx + a * dx**2


def draw_peak_pair(both, weak, x, curve, name, color):
    bend = peak_top(x, curve, (2600, 2800))
    stretch = peak_top(x, curve, (2800, 2960))
    for (wave, height), marker in ((bend, 'o'), (stretch, 'D')):
        both.plot(wave, height, marker=marker, ms=4.3, mfc='white', mec=color, mew=.95, zorder=5)
    weak.plot(bend[0], 100*bend[1], marker='o', ms=4.6, mfc='white', mec=color, mew=1, zorder=5)
    weak.annotate(f'{bend[0]:.1f}', xy=(bend[0],100*bend[1]), xytext=(0,9),
                  textcoords='offset points', ha='center', color=color, fontsize=8)
    if name == 'corrected':
        for peak, label, offset in ((bend, r'$2\delta(\mathrm{E})$', (-20,18)),
                                    (stretch, r'$\nu(\mathrm{A}_1)$'+'\n'+f'{stretch[0]:.1f}', (16,-21))):
            both.annotate(label, peak, xytext=offset, textcoords='offset points',
                          ha='center', fontsize=8, color=color,
                          arrowprops=dict(arrowstyle='-', color=color, lw=.65, shrinkB=3))
    else:
        both.annotate(f'{stretch[0]:.1f}', stretch, xytext=(-5,-10), textcoords='offset points',
                      ha='right', color=color, fontsize=8)
    y = 1.18 if name == 'original' else 1.44
    both.plot([bend[0], stretch[0]], [y, y], lw=.8, color=color, solid_capstyle='butt')
    both.plot([bend[0], stretch[0]], [y, y], ls='none', marker='|', ms=5, color=color)
    both.text((bend[0] + stretch[0])/2, y+.025, f'{stretch[0]-bend[0]:.1f}' + r' cm$^{-1}$',
              ha='center', va='bottom', fontsize=8, color=color)


def plot(source, out):
    out.mkdir(parents=True, exist_ok=True)
    with (source / "rotation-repair.json").open(encoding="utf-8") as handle:
        repair = json.load(handle)
    assert repair["end_fs_from_exact_tail"] == 10000 and repair["started_from_fresh_Gibbs"]
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    assert summary["window"] == 10000 and summary["dimensions"] == [191]
    assert summary["same_Gibbs_preparation_columns"] == ["W191_original_gibbs_linear","W191_corrected_gibbs_linear"]
    spec = np.genfromtxt(source / "spectrum-10000fs.csv", delimiter=",", names=True)
    x = spec["frequency_cm1"]
    sigma = 4 / np.sqrt(8*np.log(2)) / (x[1]-x[0])
    radius = int(4*sigma + .5)
    kernel = np.exp(-.5*(np.arange(-radius,radius+1)/sigma)**2)
    kernel /= kernel.sum()
    data = {"wavenumber_cm1": x}
    names = ("original", "corrected")
    responses = {name: spec[name + "_gibbs_linear_real"] + 1j*spec[name + "_gibbs_linear_imag"]
                 for name in names}
    theme.apply_style()
    infrared, (both, weak) = plt.subplots(1, 2, figsize=(7.05, 2.9))
    infrared.subplots_adjust(left=.095, right=.978, top=.81, bottom=.20, wspace=.38)
    for name, color in (("original", theme.ORIGINAL), ("corrected", theme.CORRECTED)):
        chi = responses[name]
        abs_ir = np.convolve(np.pad(-x*chi.imag,(radius,radius),mode="edge"),kernel,mode="valid")
        abs_ir = abs_ir / abs_ir.max()
        data[name+"_ir"] = abs_ir
        overview = (x >= 2580) & (x <= 2970)
        zoom = (x >= 2590) & (x <= 2808)
        both.plot(x[overview], abs_ir[overview], color=color, label=name.capitalize())
        weak.plot(x[zoom], 100*abs_ir[zoom], color=color)
        draw_peak_pair(both, weak, x, abs_ir, name, color)
    for i, panel in enumerate((both, weak)):
        limits = (2580, 2970) if i == 0 else (2590, 2808)
        for w in (2755., 2883.):  # Reported bands in the same Ueta et al. RAIRS measurement.
            if limits[0] < w < limits[1]:
                panel.axvline(w, ls=":", color=theme.MEASURED, lw=1,
                              ymax=.64 if i == 0 else .91, zorder=.5)
        panel.set(xlim=limits, xlabel=r"Wavenumber (cm$^{-1}$)")
    lower = min(data[n+"_ir"][overview].min() for n in names)
    both.set(ylim=(min(lower-.01,-.018),1.61), yticks=(0,.5,1), ylabel="Normalized absorption")
    both.legend(loc="center left", bbox_to_anchor=(.002,.55), handlelength=1.5, fontsize=7)
    region = (x >= 2590) & (x <= 2808)
    target_height = max(data[n+"_ir"][region].max() for n in ("original", "corrected")) * 100
    lower = min(data[n+"_ir"][region].min() for n in names) * 100
    weak.set(ylim=(min(lower-.025*target_height,-.025*target_height), 1.26*target_height),
             ylabel="% of spectrum maximum")
    x0,x1 = weak.get_xlim()
    y0,y1 = np.asarray(weak.get_ylim())/100
    both.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=theme.INK,
                             linewidth=.9,linestyle=(0,(3,2)),zorder=3))
    both.set_ylim(min(both.get_ylim()[0],y0-.015),both.get_ylim()[1])
    theme.panel_heading(infrared,both.get_position().x0,.93,"a","Stretch–overtone spacing")
    theme.panel_heading(infrared,weak.get_position().x0,.93,"b","Fermi-mixed bend overtone")
    save(infrared, out/"methyl-paired-ir")
    np.savetxt(out/"paired-curves.csv", np.column_stack(list(data.values())),
               delimiter=",", header=",".join(data), comments="", fmt="%.10g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(args.source, args.out)
