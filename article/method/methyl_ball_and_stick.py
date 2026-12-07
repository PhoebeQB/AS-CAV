"""Orthographic ball-and-stick rendering of CH3 and its atop Pt patch."""
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon


def render_structure(ax, atoms, view, extent, *, platinum=(), pixels=620):
    """Intersect orthographic rays with spheres and bond cylinders in camera space."""
    camera = np.vstack([view, np.cross(*view)])
    methyl = (atoms-atoms[0]) @ camera.T
    pt = np.asarray(platinum).reshape(-1,3) @ camera.T
    xmin,xmax,ymin,ymax = extent
    nx = pixels
    ny = max(1,round(nx*(ymax-ymin)/(xmax-xmin)))
    x = xmin+(np.arange(nx)+.5)*(xmax-xmin)/nx
    y = ymin+(np.arange(ny)+.5)*(ymax-ymin)/ny
    X,Y = np.meshgrid(x,y)
    front = np.full(X.shape,-np.inf)
    out = np.ones((*X.shape,4))
    out[...,3]=0
    light=np.array([-.36,.47,.805])
    light /= np.linalg.norm(light)
    half=light+[0,0,1]
    half/=np.linalg.norm(half)

    def surface(depth, normals, mask, colour):
        show=mask & (depth>front)
        if not np.any(show):
            return
        n=normals[show]
        diffuse=np.maximum(n@light,0.)
        gloss=np.maximum(n@half,0.)
        shade=(.36+.64*diffuse)[:,None]*to_rgb(colour)
        # A broad diffuse lobe and a small specular reflection reveal the curvature.
        out[show,:3]=np.clip(shade+.14*gloss[:,None]**12+.26*gloss[:,None]**50,0,1)
        out[show,3]=1
        front[show]=depth[show]

    def sphere(center,r,colour):
        dx,dy=X-center[0],Y-center[1]
        disc=r*r-dx*dx-dy*dy
        dz=np.sqrt(np.maximum(disc,0))
        surface(center[2]+dz,np.stack([dx,dy,dz],axis=-1)/r,disc>=0,colour)

    def bond(start,end,r,colour):
        segment=end-start
        length=np.linalg.norm(segment)
        u=segment/length
        a=1-u[2]**2
        if a<1e-9:  # Seen end-on and hidden inside the endpoint atoms.
            return
        dx,dy=X-start[0],Y-start[1]
        h=u[0]*dx+u[1]*dy
        disc=(h*u[2])**2-a*(dx**2+dy**2-h**2-r**2)
        dz=(h*u[2]+np.sqrt(np.maximum(0,disc)))/a
        t=h+dz*u[2]
        n=(np.stack([dx,dy,dz],axis=-1)-t[...,None]*u)/r
        surface(start[2]+dz,n,(disc>=0)&(t>=0)&(t<=length),colour)

    for p in pt:
        sphere(p,1.34,"#5386AE")
    if len(pt):
        bound=pt[np.argmin(np.linalg.norm(pt,axis=1))]
        bond(bound,methyl[0],.146,"#83909B")
    for h in methyl[1:]:
        mid=methyl[0]+.51*(h-methyl[0])
        bond(methyl[0],mid,.128,"#899095")
        bond(mid,h,.128,"#D0D2D1")
        sphere(h,.285,"#F6F6F3")
    sphere(methyl[0],.419,"#686B6D")
    ax.imshow(out,extent=extent,origin="lower",interpolation="lanczos",zorder=2)


def motion_arrow(ax, center, delta, colour):
    """Place a proportional projected displacement vector on the hydrogen."""
    length=np.linalg.norm(delta)
    if length<.045:
        return
    u=delta/length
    side=np.array([-u[1],u[0]])
    head=min(.255,length*.44)
    width=min(.086,length*.16)
    foot=center-.38*delta
    tip=foot+delta
    base=tip-head*u
    root=base-.015*u
    outline=np.array([foot-width*.33*side, root-width*.33*side, base-width*side,
                      tip, base+width*side, root+width*.33*side, foot+width*.33*side])
    ax.add_patch(Polygon(outline,closed=True,facecolor=colour,edgecolor="#8F251C",
                         linewidth=.36,joinstyle="round",zorder=6))
    ax.add_patch(Polygon([base+width*.85*side,tip,base+.08*head*u],
                         closed=True,fc="#F47C62",ec="none",zorder=7))
