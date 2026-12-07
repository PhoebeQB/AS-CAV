"""Compare sps Raman readout along the actual orientation with the azimuth held fixed."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import adsorbate_figure_style as style

SOURCE = Path(__file__).resolve().parent
OUT=SOURCE.parents[1]/"figures/article"
OUT.mkdir(parents=True,exist_ok=True)
WINDOWS = [(1300, 1500), (2920, 3130)]
YLIMS = [(-.007, .155), (-.035, 1.075)]


def draw():
    style.apply_style()
    table = np.genfromtxt(SOURCE/"azimuth-readout-sps.csv", names=True, delimiter=",")
    x = table["wavenumber_cm1"]
    np.testing.assert_array_equal(x, np.arange(850, 3400.01, .25))
    fig = plt.figure(figsize=(7.05, 3.82))
    gs = fig.add_gridspec(2, 2, left=.105, right=.975, bottom=.145, top=.920,
                          wspace=.26, hspace=.67, height_ratios=(.77, 1))
    main = fig.add_subplot(gs[0,:],label="full")
    bend, stretch = [fig.add_subplot(gs[1,j],label=name) for j,name in enumerate(("bend","stretch"))]
    details = (bend, stretch)
    for key,label,col,ls in [("paired","Rotating azimuth",style.CORRECTED,"-"),
                             ("fixed_readout_yaw","Fixed azimuth",style.GROUND,(0,(4,2)))]:
        values = table[key] / np.max(table[key])
        for ax,bounds in zip((main,bend,stretch),[(850,3400),*WINDOWS]):
            mask = (x >= bounds[0]) & (x <= bounds[1])
            ax.plot(x[mask],values[mask],color=col,ls=ls,lw=1.1,label=label)
            ax.set_xlim(bounds)
    main.set(ylim=(-.10,1.14),yticks=(0,1),xticks=(1000,1500,2000,2500,3000))
    main.legend(loc="upper center",bbox_to_anchor=(.54,.99),ncol=2,fontsize=8)
    for ax,(lo,hi),(bottom,top) in zip(details,WINDOWS,YLIMS):
        ax.set(ylim=(bottom,top),xlabel=r"Wavenumber (cm$^{-1}$)")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        main.add_patch(Rectangle((lo,bottom),hi-lo,top-bottom,fc="none",ec=style.INK,
                                 linestyle=(0,(3,2)),lw=.8,zorder=3.5))
    for letter,title,ax in [("a","Full sps spectrum",main),
                            ("b",r"Asymmetric bend  $\delta(\mathrm{E})$",bend),
                            ("c",r"Asymmetric stretch  $\nu(\mathrm{E})$",stretch)]:
        pos=ax.get_position()
        style.panel_heading(fig,pos.x0,pos.y1+.035,letter,title)
    fig.supylabel(r"$|\chi_{\rm eff}^{(2)}|^2$ (a.u.)",x=.012,fontsize=8)
    for ext in ("pdf","svg","png"):
        fig.savefig(OUT/f"azimuth-comparison.{ext}",dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    draw()
