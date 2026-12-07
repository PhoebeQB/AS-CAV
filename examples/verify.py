"""Compare calculated signed responses, peak positions and complex fields with the archive."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def compare(actual, expected, label, limit):
    scale=np.max(abs(expected))
    error=float(np.max(abs(actual-expected))/max(scale,1e-20))
    print(f"{label}: maximum difference / maximum signal = {error:.3g}")
    if error>limit:
        raise ValueError(f"{label} exceeds the relative tolerance {limit}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=["co-pt","ch3-pt"])
    p.add_argument("output",type=Path)
    a=p.parse_args()
    ref=ROOT/'article'
    summary=json.loads((a.output/'summary.json').read_text())
    case=json.loads((ROOT/'examples'/a.case/'case.json').read_text())
    if summary['case'] != case['name']: raise ValueError("Output case mismatch")
    y=np.genfromtxt(a.output/'response.csv',delimiter=',',names=True)
    for group in case['traces']:
        z=np.genfromtxt(ROOT/'examples'/a.case/group['file'],delimiter=',',names=True)[:len(y)]
        np.testing.assert_array_equal(y['time_fs'],z['time_fs'])
        for name,col in group['columns'].items():
            compare(y[name],z[col],name,2e-7)
    if 'band_positions_cm1' not in summary: return
    reference=({'original':[2006.27],'corrected':[2080.13]} if a.case=='co-pt' else
               {'original':[2828.706,2666.257,162.449],'corrected':[2900.228,2772.763,127.465]})
    for name,values in reference.items():
        measured=summary['band_positions_cm1'][name]
        keys=['stretch'] if a.case=='co-pt' else ['stretch','overtone','spacing']
        np.testing.assert_allclose([measured[key] for key in keys],values,rtol=0,atol=.05)
    if a.case=='ch3-pt':
        actual=np.genfromtxt(a.output/'polarizations.csv',delimiter=',',names=True)
        expected=np.genfromtxt(ref/'polarization/polarized-spectra.csv',delimiter=',',names=True)
        np.testing.assert_array_equal(actual['wavenumber_cm1'],expected['wavenumber_cm1'])
        for name in ('ppp','ssp','sps','pss'):
            a_field=actual[name+'_real']+1j*actual[name+'_imag']
            e_field=expected[name+'_real']+1j*expected[name+'_imag']
            compare(a_field,e_field,name,2e-7)
    print('Archived peaks reproduced within 0.05 cm^-1.')


if __name__=='__main__':
    main()
