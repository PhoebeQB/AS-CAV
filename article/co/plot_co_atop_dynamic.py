"""Rebuild the conditional CO/Pt(111) figure from its measured and simulated signals."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import fftconvolve, find_peaks

from adsorbate_figure_style import apply_style, ORIGINAL, CORRECTED, MEASURED


SOURCE = Path(__file__).resolve().parent
C_CM_FS = 2.99792458e-5


def get_field(time, signal, limits=(1850., 2240.)):
    step = time[1] - time[0]
    np.testing.assert_allclose(np.diff(time), step, rtol=0, atol=1e-10)
    weights = (1 + np.cos(np.pi * time / time[-1])) / 2
    weights[[0, -1]] *= 0.5
    nfft = 2**21
    wavenumber = np.fft.rfftfreq(nfft, d=step) / C_CM_FS
    domain = (limits[0] <= wavenumber) & (wavenumber <= limits[1])
    wavenumber = wavenumber[domain]
    return wavenumber, step * np.fft.rfft(weights * signal, n=nfft)[domain]


def peak_at(wavenumber, intensity):
    index = int(np.argmax(intensity))
    if index == 0 or index == len(wavenumber)-1:
        return float(wavenumber[index])
    left, middle, right = intensity[index-1:index+2]
    peak = wavenumber[index] + (wavenumber[1] - wavenumber[0]) * (
        (left - right) / (2 * (left + right - 2 * middle))
    )
    return float(peak)


def half_width(x, y, k):
    half = y[k]/2
    l = np.where(y[:k] < half)[0]
    r = np.where(y[k:] < half)[0]
    if len(l) == 0 or len(r) == 0 or y[k] <= 0:
        return None
    i, j = l[-1], k+r[0]
    left = np.interp(half, y[i:i+2], x[i:i+2])
    right = np.interp(half, y[j-1:j+1][::-1], x[j-1:j+1][::-1])
    return float(right-left)


def apparent_metrics(axis, profile, nr_only, centre):
    contrast = profile - nr_only
    central = np.abs(axis-centre) < 25
    # Work only with interior, positive local features. These are descriptive
    # interference features, with no fitted molecular peak or material linewidth.
    values = {'global_max_cm1':peak_at(axis, profile), 'global_max_intensity':float(profile.max())}
    for curve, tag in [(profile,'total'), (contrast,'above_fitted_nr')]:
        candidates = find_peaks(curve)[0]
        candidates = [k for k in candidates if central[k] and curve[k] > 0]
        if not candidates:
            values[tag] = None
            continue
        k = max(candidates, key=lambda i:curve[i])
        minima = find_peaks(-curve)[0]
        i = max([int(v) for v in minima if v < k], default=0)
        j = min([int(v) for v in minima if v > k], default=len(axis)-1)
        width = half_width(axis[i:j+1], curve[i:j+1], k-i)
        values[tag] = dict(peak_cm1=peak_at(axis[k-1:k+2], curve[k-1:k+2]),
                           height=float(curve[k]), nr_only_intensity=float(nr_only[k]),
                           local_fwhm_cm1=width, connected_fwhm_cm1=half_width(axis, curve, k))
    return values


def background_comparison(time, data, freq_exp, exp, width, centres, calibration=None):
    """Fit the two fields, in their common native units, to one homodyne trace."""
    names = ('original', 'corrected')
    fields = {}
    sigma_ir, sigma_vis = np.array([200., width]) / (2 * np.sqrt(np.log(2)))
    for name in names:
        extended, impulse_field = get_field(time, data[name], limits=(1750.,2340.))
        dnu = extended[1]-extended[0]
        ir = np.exp(-0.5*((extended-2090.)/sigma_ir)**2)
        n = int(np.ceil(9*sigma_vis/dnu))
        visible = np.exp(-0.5*(np.arange(-n, n+1)*dnu/sigma_vis)**2)
        visible /= visible.sum()
        keep = (extended >= 1850.) & (extended <= 2240.)
        axis = extended[keep]
        fields[name] = fftconvolve(impulse_field*ir, visible, mode='same')[keep]
    norm = (max(np.max(np.abs(f)) for f in fields.values()) if calibration is None
            else calibration['shared_field_normalization_before_fit'])
    total = np.hypot(sigma_ir, sigma_vis)
    nr = sigma_ir/total * np.exp(-0.5*((axis-2090.)/total)**2)
    np.testing.assert_allclose(fftconvolve(ir, visible, mode='same')[keep], nr, atol=2e-12, rtol=0)
    exp_nr = np.interp(freq_exp, axis, nr)
    measured_fields = np.stack([np.interp(freq_exp, axis, fields[k])/norm for k in names])
    def residual(params):
        a, re, im = params
        return (abs(a*measured_fields+(re+1j*im)*exp_nr)**2-exp).ravel()
    if calibration is None:
        seeds = ([a, .25*np.cos(p), .25*np.sin(p)] for a in (.1, 1.) for p in np.arange(8)*np.pi/4)
        best = min((least_squares(residual, seed, bounds=([0, -np.inf, -np.inf],[np.inf]*3),
                                  ftol=1e-13, xtol=1e-13, gtol=1e-13) for seed in seeds),
                   key=lambda result: result.cost)
        params = best.x.tolist()
    else:
        params = calibration['shared_scale_and_background_real_imag']
    a, re, im = params
    nr_only = (re*re + im*im)*nr**2
    profiles = {k:np.abs(a*field/norm+(re+1j*im)*nr)**2 for k,field in fields.items()}
    background_only = np.dot(exp, exp_nr**2)/np.dot(exp_nr**2,exp_nr**2)*exp_nr**2
    metrics = {
        'visible_intensity_fwhm_cm1':width, 'IR_center_cm1':2090., 'IR_intensity_fwhm_cm1':200.,
        'x_shift_cm1':0., 'field_model':'common Gaussian IR field times (trajectory resonant susceptibility + complex nonresonant constant), followed by visible-field convolution and modulus squared',
        'IR_source':'Sec. II reports 2090 cm-1 and 200 cm-1 bandwidth; Gaussian intensity FWHM and flat spectral phase assumed, no measured pulse spectrum is available here',
        'fit_endpoint_fs':2544, 'shared_field_normalization_before_fit':norm,
        'shared_scale_and_background_real_imag':params,
        'target':'digitized published fit, Figure 1a, excluding overprinted gray pixels',
        'fit_wavenumber_interval_cm1':[float(freq_exp[0]),float(freq_exp[-1])],
        'nr_phase_convention':'real non-negative resonant scale; background phase has no independent assignment',
        'rms_vs_published_curve_shared_fit':{k:float(np.mean(err**2)**.5) for k,err in zip(names,residual(params).reshape(2,-1))},
        'rms_background_only':float(np.mean((background_only-exp)**2)**.5),
        'display_max_cm1':{k:peak_at(axis,y) for k,y in profiles.items()},
        'raw_max_intensity':{k:float(y.max()) for k,y in profiles.items()}
    }
    metrics['local_feature_metrics'] = {k:apparent_metrics(axis, y, nr_only, centres[k]) for k,y in profiles.items()}
    return axis,profiles,metrics,nr_only


def main(out, qa_tools):
    out.mkdir(parents=True, exist_ok=True)
    data = np.genfromtxt(SOURCE / "response-2544fs.csv", delimiter=",", names=True)
    measured = np.genfromtxt(SOURCE / "published-fit.csv", delimiter=",", names=True)
    time = data["time_fs"]
    np.testing.assert_array_equal(time, np.arange(5089) * 0.5)
    assert np.all(np.diff(measured["wavenumber_cm1"]) > 0)
    apply_style()
    matplotlib.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, (a, b) = plt.subplots(1, 2, sharex=True, figsize=(7.12, 2.55))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.225, top=0.73, wspace=0.32)
    peaks = {}
    curves = {}
    for field, label, color, line in [
        ("original", "Original potential", ORIGINAL, "--"),
        ("corrected", "Corrected potential", CORRECTED, "-"),
    ]:
        signal = data[field]
        axis, f = get_field(time, signal)
        intensity = abs(f)**2
        peaks[field] = peak_at(axis, intensity)
        intensity /= intensity.max()
        curves[field] = intensity
        a.plot(axis, intensity, color=color, ls=line, label=label)

    exp = measured["published_fit_normalized"]
    sensitivity = {}
    native = {}
    prefix = data[time <= 2000.]
    for end in (500, 1000, 2000, 2544):
        segment = data[time <= end]
        native[str(end)] = {}
        for name in ('original', 'corrected'):
            nu, field = get_field(segment['time_fs'], segment[name])
            power = abs(field)**2
            native[str(end)][name] = {
                'peak_cm1':peak_at(nu,power), 'fwhm_cm1':half_width(nu,power,np.argmax(power)),
                'peak_height_native':float(power.max())}
        # Envelope FWHM of the complex single-frequency reference is exactly twice
        # its positive-detuning half-width, sampled on the same 0.5 fs grid.
        tau = segment['time_fs']
        w = .5*(1+np.cos(np.pi*tau/tau[-1]))
        w[[0, -1]] *= .5
        df = np.fft.rfftfreq(2**21, d=tau[1]-tau[0])/C_CM_FS
        single = np.abs(np.fft.rfft(w, n=2**21))**2
        ii = np.flatnonzero(single < single[0]/2)[0]
        native[str(end)]['undamped_single_line'] = {'fwhm_cm1':float(2*np.interp(
            single[0]/2,single[ii-1:ii+1][::-1],df[ii-1:ii+1][::-1]))}
    export = [axis, curves["original"], curves["corrected"]]
    headers = ['wavenumber_cm1', 'original_intrinsic_normalized', 'corrected_intrinsic_normalized']
    for width in (3.5,6.1):
        axis, profiles, cal, nr = background_comparison(time, data, measured["wavenumber_cm1"], exp, width, peaks)
        short_centres = {k:native['2000'][k]['peak_cm1'] for k in peaks}
        _, short_profiles, early, short_nr = background_comparison(prefix['time_fs'], prefix,
            measured["wavenumber_cm1"], exp, width, short_centres, calibration=cal)
        np.testing.assert_array_equal(nr, short_nr)
        sensitivity[str(width)] = {'2544':cal,'2000':early}
        export.append(nr)
        headers.append(f'background_intensity_{width:g}')
        for name,label,color,line in [('original','Original potential',ORIGINAL,'--'),
                                      ('corrected','Corrected potential',CORRECTED,'-')]:
            y = profiles[name]
            export.extend((y,y/y.max(),short_profiles[name],short_profiles[name]/y.max()))
            headers.extend((f'{name}_2544fs_{width:g}_raw',f'{name}_2544fs_{width:g}_normalized',
                            f'{name}_2000fs_{width:g}_raw',f'{name}_2000fs_{width:g}_divided_by_2544fs_max'))
            if width == 6.1:
                b.plot(axis, y/y.max(), color=color, ls=line, label=label)
    b.plot(measured["wavenumber_cm1"], exp / exp.max(), color=MEASURED, label="Experiment (fit)")
    for letter, title, ax in [("a", "Resonant response", a), ("b", "SFG with Pt background", b)]:
        ax.set(xlabel=r"Wavenumber (cm$^{-1}$)", ylabel="Normalized intensity",
               xlim=(1910, 2180), ylim=(-0.015, 1.075), xticks=(1950, 2000, 2050, 2100, 2150),
               yticks=(0, 0.25, 0.5, 0.75, 1))
        ax.text(-0.155, 1.075, letter, transform=ax.transAxes, fontweight="bold",
                fontsize=11, va="baseline", ha="left")
        ax.set_title(title, loc="left", pad=8, fontweight="bold")
    fig.legend(*b.get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.012), handlelength=2.4, columnspacing=2.2)
    if qa_tools:
        sys.path.insert(0, str(qa_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, panel_ids=["a", "b"],
                                          json_out=out / "alignment.json")
    fig.savefig(out / "co-atop-dynamic.png", dpi=600)
    fig.savefig(out / "co-atop-dynamic.pdf")
    fig.savefig(out / "co-atop-dynamic.svg")
    plt.close(fig)
    np.savetxt(out / "dynamic-spectra.csv", np.column_stack(export), delimiter=",",
        header=','.join(headers), comments="", fmt="%.10g")
    np.testing.assert_allclose(list(peaks.values()), [2006.27062,2080.13006], atol=0.002, rtol=0)
    reference = 2083.5
    result = {
        "scope": "Independent finite-window normal resonant intensity maxima for a single thermal preparation per potential",
        "coverage_ML_calculated": 1 / 9, "coverage_ML_measured": 0.11,
        "preparation_target_K": 273, "response_ps": 2.544, "dt_fs": 0.5,
        "measured_resonance_cm1": reference, "measured_FWHM_cm1": 6.9,
        "published_fit_display_max_cm1": float(measured["wavenumber_cm1"][exp.argmax()]),
        "calculated_peaks_cm1": peaks,
        "peak_minus_measured_resonance_cm1": {k: v-reference for k, v in peaks.items()},
        "shared_background_comparison":sensitivity,
        "time_window_intrinsic":native,
    }
    (out / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=SOURCE.parent)
    parser.add_argument("--qa-tools", type=Path)
    args = parser.parse_args()
    main(args.out, args.qa_tools)
