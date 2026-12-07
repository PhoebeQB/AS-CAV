"""Run a case JSON from its projected operators or from a signed response."""
import argparse
import json
from pathlib import Path
import numpy as np

from .multimode import coupled_trace, unpack_terms
from .response import band_peak, duration, field, hermitian, observable, radial_trace


def table(path, names, arrays):
    np.savetxt(path,np.column_stack(arrays),header=','.join(names),comments='',delimiter=',',fmt='%.14g')


def load_trace(case, base):
    signals = []
    time = None
    for spec in case['traces']:
        cols = [spec['time'], *spec['columns'].values()]
        rows = np.genfromtxt(base/spec['file'],delimiter=',',names=True,usecols=cols)
        t = rows[spec['time']]
        duration(t)
        if time is not None and not np.array_equal(time,t):
            raise ValueError('Signed files must share the same time grid')
        time = t
        signals.extend((name,rows[col]) for name,col in spec['columns'].items())
    if len(dict(signals)) != len(signals):
        raise ValueError('Duplicate response channel')
    return time,dict(signals)


def propagate(case, base, steps):
    spec=case['operators']
    temp=case['temperature_K']
    names=spec['variants']
    if spec['representation'] in ('radial','lab'):
        with np.load(base/spec['file'],allow_pickle=False) as z:
            max_steps=len(z['time_fs'])-1
            count=checked_steps(steps,max_steps)
            t=z['time_fs'][:count+1]
            mids=z['midpoint_eV'][:count]
            initial=z['initial_eV']
            mu=z['dipole']
            if len(names)!=len(initial) or mids.shape[1]!=len(names):
                raise ValueError('Specify one label per Hamiltonian')
            if spec['representation']=='radial':
                tilt=z['cos_tilt'][:count+1]
                if np.max(abs(tilt))>1+1e-12:
                    raise ValueError('Invalid bond projection')
                mu=tilt[0,:,None,None]*mu
                alpha=z['alpha_perp'][None]+tilt[:,:,None,None]**2*z['alpha_anisotropy'][None]
            else:
                alpha=z['lab_readout'][:count+1]
        return t,{key:radial_trace(t,initial[i],mids[:,i],mu[i],alpha[:,i],temp,spec['kick'])
                  for i,key in enumerate(names)}
    if spec['representation']!='split':
        raise ValueError('Unknown projected representation')
    with np.load(base/spec['hamiltonian'],allow_pickle=False) as z:
        h,d,K,A,hbar=[z[key] for key in ('initial_eV','delta_eV','kinetic_eV','stretch','hbar_eV_fs')]
    hermitian('H0',h); hermitian('delta',d); hermitian('kinetic',K); hermitian('probe',A)
    F=unpack_terms([base/f for f in spec['potential_basis']],len(h))
    with np.load(base/spec['optics'],allow_pickle=False) as z:
        ops=hermitian('optical operators',z['operators'])
    with np.load(base/spec['histories'],allow_pickle=False) as z:
        v=z['potential_coefficients']
        count=checked_steps(steps,len(v))
        k=z['kinetic_coefficients'][:count]
        orientations=z['rotations'][:count+1]
    dt=float(spec['dt_fs'])
    if dt<=0 or not np.isfinite(dt) or hbar<=0:
        raise ValueError('Positive time and action units required')
    signals={}
    for name,parameter in names.items():
        values=coupled_trace(h,float(parameter)*d,K,F,k,v[:count],orientations,ops,A,dt,float(hbar),temp)
        signals[name]=values[:,0]
        for key,column in zip(('xxz','xzx','zxx','zzz'),values[:,1:].T):
            signals[name+'_'+key]=column
    return np.arange(count+1)*dt, signals


def checked_steps(steps,length):
    if steps is None: return length
    if not 1<=steps<=length: raise ValueError(f"steps must lie between 1 and {length}")
    return steps


def analyze(case,base,out,t,signals):
    profiles={}
    peaks={}
    lo,hi,step=case['spectrum']['wavenumbers_cm1']
    if step<=0 or hi<=lo: raise ValueError('Invalid wavenumber grid')
    nu=np.arange(lo,hi+.01*step,step)
    for name in case['spectrum']['channels']:
        chi=field(t,signals[name],nu)
        curve=observable(chi,nu,case['spectrum']['observable'],case['spectrum'].get('fwhm_cm1',0))
        profiles.update({name+'_real':chi.real,name+'_imag':chi.imag,name:curve})
        peaks[name]={label:band_peak(nu,curve,*bounds) for label,bounds in case['spectrum']['bands_cm1'].items()}
        if 'spacing' in case['spectrum']:
            a,b=(peaks[name][key] for key in case['spectrum']['spacing'])
            peaks[name]['spacing']=a-b if a is not None and b is not None else None
    table(out/'spectrum.csv',['wavenumber_cm1',*profiles],[nu,*profiles.values()])
    if 'polarizations' in case:
        spec=case['polarizations']
        with np.load(base/spec['projection'],allow_pickle=False) as z:
            axis,weights=z['wavenumber_cm1'],z['weights']
        if weights.shape!=(len(axis),len(spec['channels']),len(spec['components'])) or not np.isfinite(weights).all():
            raise ValueError('Fresnel weight axes must be frequency, polarization, tensor component')
        components=field(t,np.column_stack([signals[name] for name in spec['components']]),axis)
        fields=np.einsum('npc,nc->np',weights,components)
        columns={}
        for name,z in zip(spec['channels'],fields.T):
            intensity=abs(z)**2
            columns.update({name+'_real':z.real,name+'_imag':z.imag,name+'_raw':intensity,
                            name+'_normalized':intensity/intensity.max() if intensity.max()>0 else intensity})
        table(out/'polarizations.csv',['wavenumber_cm1',*columns],[axis,*columns.values()])
    return peaks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--start',choices=('operators','response'))
    p.add_argument('--steps',type=int,help='Operator replay only. A prefix writes a signed response for validation.')
    args=p.parse_args()
    case=json.loads(args.case.read_text(encoding='utf-8'))
    base=args.case.resolve().parent
    mode=args.start or case['start']
    if mode=='response' and args.steps is not None: p.error('--steps requires --start operators')
    if args.out.exists() and any(args.out.iterdir()): p.error('choose an empty output directory')
    if mode=='operators':
        t,signals=propagate(case,base,args.steps)
    elif mode=='response':
        t,signals=load_trace(case,base)
    else: p.error('unknown starting stage')
    args.out.mkdir(parents=True,exist_ok=True)
    table(args.out/'response.csv',['time_fs',*signals],[t,*signals.values()])
    report={'case':case['name'],'starting_stage':mode,'duration_fs':float(t[-1]),
            'preparation_K':case['temperature_K'],'history':case['history']}
    if args.steps is None:
        report['band_positions_cm1']=analyze(case,base,args.out,t,signals)
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
