"""Render manuscript Figures 6 and S3 from their reduced numerical source data."""
import argparse
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
HERE=Path(__file__).resolve().parent
FIG=HERE.parents[1]/"figures/article"
FIG.mkdir(parents=True,exist_ok=True)
sys.path.insert(0, str(HERE.parent))
import adsorbate_figure_style as sty


def save(fig,stem):
    for ext in ('pdf','svg','png'):
        fig.savefig(FIG/f'{stem}.{ext}',dpi=450,facecolor='white')
    fig.savefig(FIG/f'{stem}-preview.png',dpi=155,facecolor='white')
    plt.close(fig)


def axes_style(ax):
    ax.tick_params(direction='out',length=2.4,pad=2.)
    for s in ax.spines.values():
        s.set_visible(True);s.set_linewidth(.5);s.set_color('#607079')


def alignment(fig, axes, ids, rows, cols, stem, audit):
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=ids,row_groups=rows,column_groups=cols,
                                           json_out=FIG/f'{stem}-alignment.json')


def maps(audit=False):
    sty.apply_style()
    from matplotlib.colors import AsinhNorm
    with np.load(HERE/'bend-interaction-display.npz') as f: p=dict(f)
    with np.load(HERE/'symmetry-densities.npz') as f: d=dict(f)
    fig=plt.figure(figsize=(7.08,4.65))
    xs=(.092,.420,.748); ys=(.65,.211); width=.225;height=.249
    axes=[fig.add_axes([x,y,width,height]) for y in ys for x in xs]
    titles=['Interaction energy','Ground state','Stretch fundamental','Partner bend','Overtones, cubic off','Overtones, cubic on']
    xlim=(p['x'][0],p['x'][-1]);ylim=(p['y_deg'][0],p['y_deg'][-1])
    for i,(ax,title) in enumerate(zip(axes,titles)):
        axes_style(ax)
        sty.panel_heading(fig,xs[i%3]+.006,ys[i//3]+height+.044,chr(97+i),title)
        ax.set(xlim=xlim,ylim=ylim,xticks=[-.2,0,.2],yticks=[-30,0,30],
               xlabel=r'Symmetric stretch $S_1$ (Å)',
               ylabel=(r'Bend $S_6$ (deg)' if i==3 else r'Bend $S_5$ (deg)'))
        ax.xaxis.labelpad=1.2;ax.yaxis.labelpad=1.0
        if i in (1,2,4,5):
            ax.set(xlim=(-.29,.37),ylim=(-53,53),xticks=[-.2,0,.2],yticks=[-40,0,40])
    signed=sty.continuous_scale('coupling',sty.DIVERGING)
    teal=sty.continuous_scale('probability',sty.TEAL_SCALE)
    warm=sty.continuous_scale('weight',sty.WARM_SCALE)
    energy_max=max(np.max(np.abs(p[k])) for k in ('bend_cross_meV','bend_partner_meV'))
    emax=np.ceil(energy_max/5)*5
    energy_norm=AsinhNorm(linear_width=5,vmin=-emax,vmax=emax)
    handles=[]
    for ax,k in [(axes[0],'bend_cross_meV'),(axes[3],'bend_partner_meV')]:
        im=ax.pcolormesh(p['x'],p['y_deg'],p[k].T,shading='gouraud',rasterized=True,cmap=signed,norm=energy_norm)
        ax.contour(p['x'],p['y_deg'],p[k].T,levels=[-30,-10,-3,3,10,30],colors='#3e5362',linewidths=.42)
        ax.axvline(0,color='#6d7e84',ls=':',lw=.55);ax.axhline(0,color='#6d7e84',ls=':',lw=.55)
    handles.append((im,[-emax,-10,0,10,emax],'Interaction (meV)'))
    x,y=d['x'],d['y_deg']
    for keys,sel,cmap,label in [(('ground','bright'),axes[1:3],teal,r'Probability (Å$^{-1}$ deg$^{-1}$)'),
                                (('weighted_off','weighted_on'),axes[4:],warm,r'Stretch weight (10$^{-6}$ Å deg$^{-1}$)')]:
        scale=1e6 if keys[0]=='weighted_off' else 1.
        vmax=max(d[k].max()*scale for k in keys)
        for ax,k in zip(sel,keys):
            field=d[k]*scale
            im=ax.pcolormesh(x,y,field.T,shading='auto',rasterized=True,cmap=cmap,norm=Normalize(0,vmax))
            lev=np.asarray([.12,.38,.70])*vmax
            good=lev[lev<field.max()]
            if len(good):
                ax.contour(x,y,field.T,levels=good,colors='#334853',linewidths=.48)
        handles.append((im,MaxNLocator(nbins=3).tick_values(0,vmax),label))
    # Colour scales on one baseline; each label identifies its respective panel pair.
    for left,(im,ticks,label) in zip(xs,handles):
        bar=fig.colorbar(im,cax=fig.add_axes([left,.072,width,.015]),orientation='horizontal',
                         ticks=[v for v in ticks if im.norm.vmin<=v<=im.norm.vmax])
        if im.norm is energy_norm:
            bar.set_ticks(ticks, labels=[f'{v:g}'.replace('-', '−') for v in ticks])
            bar.minorticks_off()
        bar.ax.tick_params(labelsize=7.2,length=2,pad=1.1);bar.outline.set_linewidth(.35)
        bar.set_label(label,fontsize=7.4,labelpad=.6)
    alignment(fig,axes,list('abcdef'),[list('abc'),list('def')],[list('ad'),list('be'),list('cf')],'stretch-bend',audit)
    save(fig,'stretch-bend')


def stretches(audit=False):
    sty.apply_style()
    with np.load(HERE/'shape-maps.npz') as f:p=dict(f)
    with np.load(HERE/'symmetry-densities.npz') as f:d=dict(f)
    fig=plt.figure(figsize=(7.08,2.60))
    axes=[fig.add_axes([x,.245,.235,.56]) for x in (.080,.409,.738)]
    for i,(ax,title) in enumerate(zip(axes,['Bond-length distribution','Stretch potential','Stretch–stretch coupling'])):
        axes_style(ax);sty.panel_heading(fig,ax.get_position().x0+.007,.890,chr(97+i),title)
        ax.set(xlim=(-.18,.18),xticks=[-.15,0,.15],xlabel=r'Symmetric stretch $S_1$ (Å)')
    visible=(d['x']>=-.29)&(d['x']<=.37)
    for i,(label,c) in enumerate([('Ground',sty.GROUND),('Stretch excited',sty.BRIGHT)]):
        axes[0].plot(d['x'][visible],d['stretch_marginal'][visible,i],color=c,label=label)
    axes[0].set(xlim=(-.29,.37),xticks=[-.2,0,.2])
    fig.legend(*axes[0].get_legend_handles_labels(), loc='center',
               bbox_to_anchor=(.196,.063), ncol=2, fontsize=7, handlelength=1.2)
    axes[0].set(ylim=(0,None),ylabel=r'Probability (Å$^{-1}$)')
    ax=axes[1]
    ax.plot(p['x'],p['stretch_cut_eV'],color=sty.INK,label='Surface potential')
    ax.plot(p['x'],p['stretch_quadratic_eV'],color=sty.BRIGHT,ls='--',lw=1.05,label='Local quadratic')
    ax.fill_between(p['x'],p['stretch_cut_eV'],p['stretch_quadratic_eV'],color=sty.BRIGHT,alpha=.12)
    ax.set(ylabel='Energy (eV)')
    fig.legend(*ax.get_legend_handles_labels(), loc='center',
               bbox_to_anchor=(.536,.063), ncol=2, fontsize=6.7, handlelength=1.2)
    ax=axes[2]; v=p['stretch_cross_meV']
    peak=np.ceil(abs(v).max()/25)*25
    im=ax.pcolormesh(p['x'],p['e'],v.T,shading='auto',rasterized=True,norm=TwoSlopeNorm(0,-peak,peak),
                     cmap=sty.continuous_scale('coupling',sty.DIVERGING))
    level=[.35]; opts=dict(levels=level,colors=sty.INK,linewidths=.8)
    ax.contour(p['x'],p['e'],p['stretch_total_eV'].T,**opts)
    ax.contour(p['x'],p['e'],(p['stretch_total_eV']-v/1000).T,linestyles='dashed',**opts)
    ax.set(ylabel=r'Asymmetric stretch $S_2$ (Å)',yticks=[-.2,0,.2])
    bar=fig.colorbar(im,cax=fig.add_axes([.765,.055,.175,.019]),orientation='horizontal',ticks=[-peak,0,peak])
    bar.ax.tick_params(labelsize=6.5,pad=1,length=1.4)
    fig.text(.750,.064,'meV',ha='right',va='center',fontsize=7)
    alignment(fig,axes,list('abc'),[list('abc')],[],'stretch-controls',audit)
    save(fig,'stretch-controls')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--audit',action='store_true')
    opt=cli.parse_args()
    maps(opt.audit);stretches(opt.audit)

