"""Render the seven main figures from the archived scientific inputs."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "article"
OUT = ROOT / "figures/article"


def run(folder, script, *args):
    env = dict(os.environ, PYTHONPATH=str(DATA), MPLBACKEND="Agg")
    subprocess.run([sys.executable, str(DATA / folder / script), *map(str,args)],
                   check=True, cwd=ROOT, env=env)


if __name__=="__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    run("method","plot_method.py")
    # The diagram renderer also exports the separate optical and calculation panels.
    for stem in ("adsorbate-method","calculation-flow","sfg-principle"):
        for ext in (".svg",".pdf",".png"):
            (DATA/"method"/(stem+ext)).replace(OUT/(stem+ext))
    run("co","plot_co_atop_dynamic.py","--out",OUT)
    m=DATA/"methyl"
    run("methyl","plot_methyl_repaired_response.py",m,OUT)
    run("methyl","plot_matched_ppp.py",m,OUT)
    p=DATA/"polarization"
    run("polarization","plot_methyl_polarized_sfg.py","--dynamic",p/"polarized-spectra.csv","--out",OUT)
    run("mechanism","plot_symmetry.py")
    run("polarization","plot_azimuth_comparison.py")
