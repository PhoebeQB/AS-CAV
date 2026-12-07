"""Rebuild the ppp comparison from the archived complex fields and Marsh markers."""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

import adsorbate_figure_style as theme
from plot_methyl_repaired_response import peak_top


def scale_displayed_intensity(values, mask):
    """Set the minimum and maximum of the visible samples to zero and one."""
    visible = values[mask]
    if not visible.size or not np.all(np.isfinite(visible)):
        raise ValueError("Expected finite intensities in the Figure 3 display window")
    low, high = float(visible.min()), float(visible.max())
    if high <= low:
        raise ValueError("Cannot scale a constant spectrum")
    return (values - low) / (high - low), {"minimum": low, "maximum": high}


def intensity_terms(x, z, fwhm):
    """Terms of the scanned-IR intensity after the instrument convolution."""
    sigma = fwhm / np.sqrt(8 * np.log(2)) / (x[1] - x[0])
    radius = int(np.ceil(5 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    terms = [np.abs(z) ** 2, z.real, z.imag, np.ones_like(x)]
    return np.stack([np.convolve(np.pad(t, radius, mode="edge"), kernel, mode="valid")
                     for t in terms], axis=1)


def coherent_fit(x, responses, measurement, bandwidth):
    """Profile a common optical scale and complex background on the original axes."""
    markers = np.asarray(measurement["wavenumbers_cm1"])
    counts = np.asarray(measurement["normalized_counts"])
    norm = max(np.abs(z).max() for z in responses.values())
    full = {name: intensity_terms(x, z / norm, bandwidth) for name, z in responses.items()}
    sampled = {name: np.column_stack([np.interp(markers, x, t) for t in basis.T])
               for name, basis in full.items()}
    basis = np.vstack(list(sampled.values()))
    target = np.tile(counts, len(responses))
    # With the resonant prefactor real and positive, the remaining complex
    # amplitude has two angles. For each angle pair the intensity scale is linear.
    angles = np.linspace(0, np.pi / 2, 41)
    phases = np.linspace(-np.pi, np.pi, 81)
    dtheta, dphi = angles[1] - angles[0], phases[1] - phases[0]
    for _ in range(6):
        theta, phi = np.meshgrid(angles, phases, indexing="ij")
        a = np.cos(theta.ravel())
        b = np.sin(theta.ravel()) * np.exp(1j * phi.ravel())
        terms = np.stack([a*a, 2*a*b.real, 2*a*b.imag, np.abs(b)**2])
        predictions = basis @ terms
        scale = np.maximum(0, target @ predictions / (predictions**2).sum(axis=0))
        mse = np.mean((predictions * scale - target[:, None])**2, axis=0)
        k = int(np.argmin(mse))
        t, p = theta.ravel()[k], phi.ravel()[k]
        coeffs = scale[k] * terms[:, k]
        amp = float(np.sqrt(scale[k]) * a[k])
        background = np.sqrt(scale[k]) * b[k]
        angles = np.linspace(max(0, t - dtheta), min(np.pi / 2, t + dtheta), 11)
        phases = np.linspace(p - dphi, p + dphi, 11)
        dtheta, dphi = angles[1] - angles[0], phases[1] - phases[0]
    fit = {"assumed_instrument_gaussian_fwhm_cm1": bandwidth,
           "markers": len(markers), "frequency_shift_cm1": 0.0,
           "common_chi_normalization": float(norm), "common_resonant_amplitude": amp,
           "background_real": float(background.real), "background_imag": float(background.imag),
           "flat_intensity_rms": float(counts.std()),
           "rms_on_digitized_ordinate": {name: float(np.mean((m @ coeffs-counts)**2)**0.5)
                                        for name, m in sampled.items()}}
    curves = {name: matrix @ coeffs for name, matrix in full.items()}
    assert all(np.min(values) > -1e-12 for values in curves.values())
    return curves, fit


def apply_calibration(x, field, calibration):
    normalized = field / calibration['common_chi_normalization']
    a = calibration['common_resonant_amplitude']
    b = complex(calibration['background_real'], calibration['background_imag'])
    basis = intensity_terms(x, normalized, calibration['assumed_instrument_gaussian_fwhm_cm1'])
    return basis @ [a*a, 2*a*b.real, 2*a*b.imag, abs(b)**2]


def main(source, output):
    output.mkdir(parents=True, exist_ok=True)
    fields = np.genfromtxt(source/'matched-ppp-fields.csv', delimiter=',', names=True)
    exp = json.loads((source/'experimental-markers-reviewed.json').read_text(encoding='utf-8'))
    x = fields['wavenumber_cm1']
    markers, counts = np.array(exp['wavenumbers_cm1']), np.array(exp['normalized_counts'])
    assert len(markers) == len(counts) == 27
    assert np.all(np.diff(markers) > 0) and np.ptp(counts) > 0
    visible = (x >= 2700) & (x <= 3000)
    names = ('original', 'corrected')
    complex_fields = {(name,t):fields[f'{name}_{t}_real'] + 1j*fields[f'{name}_{t}_imag']
                      for name in names for t in (8000,10000)}
    output_columns = {'wavenumber_cm1':x[visible]}
    report = {'primary_bandwidth_cm1':7, 'fit_windows_fs':[10000], 'marker_count':len(markers),
              'scan_cm1':[float(markers[0]), float(markers[-1])], 'bandwidths':{}}
    for width in (7,12):
        curves, fit = coherent_fit(x, {n:complex_fields[n,10000] for n in names}, exp, width)
        fit['window_peaks'] = {}
        for name in names:
            for end in (8000,10000):
                field = complex_fields[name,end]
                signal = apply_calibration(x, field, fit)
                if end == 10000:
                    np.testing.assert_allclose(signal, curves[name], atol=1e-12)
                scaled, ext = scale_displayed_intensity(signal, visible)
                assigned = (2800,2860) if name == 'original' else (2860,2930)
                resonant, _ = peak_top(x, np.abs(field)**2, assigned)
                apparent, _ = peak_top(x, signal, (2700,3000))
                fit['window_peaks'][f'{name}_{end}'] = {
                    'resonant_stretch_cm1':resonant,'apparent_max_display_band_cm1':apparent,
                    'extrema_before_display_normalization':ext}
                output_columns[f'{name}_{end}_{width}_raw'] = signal[visible]
                output_columns[f'{name}_{end}_{width}_display'] = scaled[visible]
        report['bandwidths'][str(width)] = fit
    pole = exp['best_single_pole']
    fit_axis = np.linspace(markers[0], markers[-1], 801)
    delta = fit_axis - pole['pole_position_cm1']
    c,u,v = pole['linear_coefficients']
    exp_fit = c + (u*delta+v)/(delta**2+pole['pole_hwhm_cm1']**2)
    theme.apply_style()
    fig, ax = plt.subplots(figsize=(6.65,2.55))
    fig.subplots_adjust(left=.12,right=.976,top=.95,bottom=.22)
    for name,color in zip(names,(theme.ORIGINAL,theme.CORRECTED)):
        ax.plot(x[visible], output_columns[f'{name}_10000_7_display'], color=color, label=name.capitalize()+' potential')
    ax.scatter(markers, counts, s=17, facecolor='white', edgecolor=theme.MEASURED, linewidth=.95,
               label='Marsh et al.', zorder=5)
    ax.plot(fit_axis, exp_fit, color=theme.MEASURED, ls=(0,(4,2.6)), lw=1.25, label='Experimental fit', zorder=3)
    ax.set(xlim=(2700,3000), ylim=(-.025,1.06), yticks=np.linspace(0,1,6), xlabel=r'Wavenumber (cm$^{-1}$)',
           ylabel=r'$|\chi^{(2)}_{\mathrm{ppp}}|^2$ (a.u.)')
    ax.legend(loc='upper left', fontsize=7.3)
    fig.savefig(output/'methyl-matched-ppp.pdf')
    fig.savefig(output/'methyl-matched-ppp.svg')
    fig.savefig(output/'methyl-matched-ppp.png', dpi=600)
    plt.close(fig)
    (output/'matched-ppp-fit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    np.savetxt(output/'matched-ppp-curves.csv',np.column_stack(list(output_columns.values())),delimiter=',',
               header=','.join(output_columns),comments='',fmt='%.12g')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
