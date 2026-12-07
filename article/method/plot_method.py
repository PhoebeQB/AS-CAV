"""Draw the potential-to-spectrum calculation and the optical SFG process."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import adsorbate_figure_style as style
from methyl_ball_and_stick import render_structure

TEAL, RED, BLUE = style.GROUND, style.CORRECTED, style.MEASURED
INK, GREY = style.INK, "#637781"


def label(ax, x, y, s, size=8, c=INK, **kwargs):
    ax.text(x, y, s, fontsize=size, color=c, ha=kwargs.pop("ha", "center"),
            va="center", **kwargs)


def arrow(ax, a, b, color=GREY, width=1.1, head=8):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=head,
                                lw=width, color=color, shrinkA=0, shrinkB=0))


def beam(ax, a, b, color, cycles):
    a, b = np.array(a), np.array(b)
    u = (b-a) / np.linalg.norm(b-a)
    n = np.array([-u[1], u[0]])
    t = np.linspace(0, 1, 180)
    p = a[:,None] + (b-a-2*u)[:,None]*t + .67*n[:,None]*np.sin(cycles*2*np.pi*t)*np.sin(np.pi*t)
    ax.plot(*p, color=color, lw=1.6)
    arrow(ax, b-3*u, b, color, 1.35)


def calculation(ax):
    from matplotlib.patches import Circle, FancyBboxPatch
    edge = "#B1C4C8"
    ax.set_ylim(0,54)

    def box(x,y,w,h,fill,stroke):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.12,rounding_size=1.45",
                                  linewidth=.75,edgecolor=stroke,facecolor=fill))

    # Distinct physical inputs meet once, at the same molecular geometry.
    for y,colour in [(32,TEAL),(4,style.ORIGINAL)]:
        box(1,y,46,16,"#F5F9F8" if y==32 else "#F6F7F8",edge)
    dat=np.genfromtxt(HERE/"methyl-gas-slice.csv", delimiter=",", names=True)
    cut=dat[np.isclose(dat["angle_deg"],120)]
    x=np.linspace(3.2,15.5,len(cut))
    scale=8.5/max(cut["ref_eV"].max(),cut["pbe_eV"].max())
    ax.fill_between(x,35+scale*cut["ref_eV"],35+scale*cut["pbe_eV"],color="#C7DFD8")
    ax.plot(x,35+scale*cut["pbe_eV"],color=style.ORIGINAL,ls=(0,(2,1)),lw=.8)
    ax.plot(x,35+scale*cut["ref_eV"],color=TEAL,lw=1.15)
    label(ax,31,43,"Gas-phase term",8.2,weight="bold")
    label(ax,31,36.5,r"$V_{\rm gas}^{\rm ref}-V_{\rm gas}^{\rm base}$",8.4,TEAL)
    for dx in (4.2,7.8,11.4,15.0):
        ax.scatter(dx,9.4,s=24,c="#8DA3AC",edgecolors="white",linewidths=.4,zorder=3)
    ax.plot([9.6,9.6],[10.0,14.7],c=GREY,lw=1.3)
    ax.plot([8.1,9.6,11.3],[17,14.7,16.9],c=GREY,lw=1.15)
    ax.scatter([9.6,8.1,11.3],[14.7,17,16.9],s=[16,6,6],color=GREY)
    label(ax,31,15.1,"Interface potential",8.1,weight="bold")
    label(ax,31,8.8,r"$V_{\rm orig}(R,Q)$",8.4)
    for y in (40,12):
        ax.plot([47,50,54.5],[y,y,26],color=GREY,lw=.9,solid_joinstyle="round")
    ax.add_patch(Circle((54.5,26),1.95,facecolor="white",edgecolor=GREY,lw=.8,zorder=5))
    label(ax,54.5,26,"+",8.2,zorder=6)
    nodes=[(61,83),(90,116),(123,148),(155,179)]
    for (left,right),clr in zip(nodes,["#F0F6F5","#F5F8F8","#F5F8F8","#F4F6FA"]):
        box(left,10.5,right-left,31,clr,edge)
    for a,b in [(56.6,60.7),(83,89.7),(116,122.7),(148,154.7)]:
        arrow(ax,(a,26),(b,26),GREY,.9,6)
    label(ax,72,32.3,r"$V(R,Q)$",10.1,TEAL)
    label(ax,72,18.7,"Adsorbate\npotential",8.0,weight="bold",linespacing=1.16)
    cut=np.genfromtxt(HERE/"signed-response-cut.csv",delimiter=",",names=True)
    t,y=cut["time_fs"],cut["mean_Rzzz"]
    ax.plot(93+20*t/t[-1],32.2+4.2*y/max(abs(y)),color=TEAL,lw=1.05)
    label(ax,103,18.7,"Quantum\npropagation",8.0,weight="bold",linespacing=1.16)
    # The infrared dipole prepares the response, the visible field reads alpha.
    label(ax,135.5,32,r"$\mu_k,\ \alpha_{ij}$",9.8,BLUE)
    label(ax,135.5,18.7,"Optical\ntensor",8.0,weight="bold",linespacing=1.16)
    source=HERE/"polarized-spectra.csv"
    if not source.exists():
        source=HERE.parent/"polarization/polarized-spectra.csv"
    sp=np.genfromtxt(source,delimiter=",",names=True)
    w=sp["wavenumber_cm1"]
    use=(w>=850)&(w<=3400)
    xx=158+18*(w[use]-850)/2550
    for pol,base,c in [("ppp",36,RED),("ssp",33,TEAL),("sps",30,BLUE),("pss",27,GREY)]:
        ax.plot(xx,base+2.7*sp[pol+"_normalized"][use],color=c,lw=.85)
    label(ax,167,18.7,"Polarized\nspectra",8.0,weight="bold",linespacing=1.16)


    label(ax,167,6.3,"ppp · ssp · sps · pss",7.0,GREY)


def optics(ax):
    # Same atop structure, projection and beam directions as the previous figure.
    dat = np.genfromtxt(HERE/"methyl-atop-reference.csv",delimiter=",",names=True)
    atoms = np.column_stack([dat[k] for k in ("x_A","y_A","z_A")])
    pt = np.loadtxt(HERE/"pt-atop-patch.csv",delimiter=",",skiprows=1)
    angle = np.deg2rad(62)
    view = np.array([[1.,0.,0.],[0.,np.cos(angle),np.sin(angle)]])
    slab = ax.inset_axes([6.5,0,66,34],transform=ax.transData,zorder=0)
    ext=(-6.45,6.45,-4.75,3.05)
    render_structure(slab,atoms,view,ext,platinum=pt,pixels=980)
    slab.set(xlim=ext[:2],ylim=ext[2:],aspect="equal")
    slab.axis("off")
    beam(ax,(4.5,40),(38.3,20.4),RED,3)
    beam(ax,(25.5,43),(38.3,22.7),TEAL,4)
    beam(ax,(42,22.3),(70.5,42),BLUE,6)
    label(ax,5,43.2,"IR",8.8,RED)
    label(ax,24.8,46.4,"Visible",8.8,TEAL)
    label(ax,70.6,45.1,"SFG",8.8,BLUE)
    label(ax,73,5.1,"Pt(111)",7.8,c=GREY)
    ax.plot([84,84],[5,42],lw=.6,color="#D3DCDF")
    left, right = 96,146
    for h, s, dash in [(6,"Ground state",False),(20,"Vibrational excitation",False),(40,"Virtual level",True)]:
        ax.plot([left,right],[h,h],lw=1,ls=(0,(3,2)) if dash else "-",color=GREY)
        label(ax,right+2,h,s,7.6,ha="left",c=GREY)
    for x,lo,hi,c in [(102,6.3,19.6,RED),(116,20.3,39.6,TEAL),(138,39.7,6.4,BLUE)]:
        arrow(ax,(x,lo),(x,hi),c,1.5,8.5)
    label(ax,107.5,12.5,r"$\omega_{\rm IR}$",8.1,RED)
    label(ax,122,30,r"$\omega_{\rm vis}$",8.1,TEAL)
    label(ax,132,13.2,r"$\omega_{\rm SF}$",8.1,BLUE)
    label(ax,121,46.5,r"$\omega_{\rm SF}=\omega_{\rm vis}+\omega_{\rm IR}$",9.5,BLUE)


def figure(which,stem):
    fig = plt.figure(figsize=(6.45,3.94 if len(which)==2 else 2.0))
    rows=fig.add_gridspec(len(which),1,top=.91 if len(which)==2 else .86,
                          bottom=.03,left=.013,right=.99,hspace=.29)
    for idx,(func,letter,title) in enumerate(which):
        ax=fig.add_subplot(rows[idx])
        ax.set_xlim(0,180)
        ax.set_ylim(0,49 if func is optics else 43)
        ax.axis("off")
        ax.text(.002,1.02,letter,transform=ax.transAxes,fontsize=11,weight="bold",va="bottom")
        ax.text(.038,1.02,title,transform=ax.transAxes,fontsize=10,weight="bold",va="bottom")
        func(ax)
    for suffix in ("svg","pdf","png"):
        fig.savefig(HERE/f"{stem}.{suffix}",dpi=420)
    plt.close(fig)


if __name__=="__main__":
    style.apply_style()
    stages=[(calculation,"a","Calculation of the polarized spectra"),
            (optics,"b","Vibrational sum-frequency generation at the interface")]
    figure(stages,"adsorbate-method")
    figure(stages[:1],"calculation-flow")
    figure(stages[1:],"sfg-principle")
