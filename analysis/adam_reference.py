from pathlib import Path
import ctypes
import subprocess
import numpy as np
from scipy.constants import h, c, electron_volt
from methyl_delta import internal_xyz, surface_correction
CM_TO_EV=h*c*100/electron_volt
SOURCE=Path(__file__).resolve().parents[1]/'reference'/'adam'
class AdamPotential:
    def __init__(self, build=False, published_pes1=True):
        code = (SOURCE / 'ch3_pes_f90.txt').read_bytes()
        inputs = (SOURCE / 'ch3_pes_inp.txt').read_bytes()
        lines = inputs.decode().splitlines()
        start, = [i for i, line in enumerate(lines) if line.startswith('rho ')]
        self.parameters = np.array([float(line[14:32].replace('D', 'E')) for line in lines[start:start + 307]])
        if published_pes1:
            # Adam et al. 2019 Table 2 reports the ab-initio PES-1 geometry.
            # The demonstration input in Zenodo has a different 1.10 A value.
            self.parameters[1] = 1.07736927
            # The demonstration's a=1 also fails its own electronic examples.
            # The first ten planar example energies recover 2.39973 A^-1.
            self.parameters[2] = 2.4
        self.examples = np.loadtxt(lines[start + 308:])
        library = SOURCE / 'adam_vector.so'
        if build:
            src = code.decode()
            begin = src.index(' double precision function potential(')
            end = src.index(' end function potential', begin) + len(' end function potential')
            wrapper = '''module adam_vector
use iso_c_binding
contains
subroutine evaluate(n,p,x,v) bind(C, name="adam_potential")
integer(c_int), value :: n
real(c_double), intent(in) :: p(307), x(6,n)
real(c_double), intent(out) :: v(n)
integer :: i
do i=1,n
  v(i)=potential(307,p,x(:,i))
end do
end subroutine
'''
            compiled = SOURCE / 'adam_vector.f90'
            compiled.write_text(wrapper + src[begin:end] + '\nend module\n', encoding='ascii')
            subprocess.run(['gfortran', '-O2', '-fPIC', '-shared', compiled.name, '-o', library.name],
                           cwd=SOURCE, check=True)
        self.dll = ctypes.CDLL(str(library))
        self.routine = self.dll.adam_potential
        data = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        self.routine.argtypes = (ctypes.c_int, data, data, data)
        self.routine.restype = None
        if published_pes1 and self.archive_mismatch_cm1() > 0.5:
            raise ValueError('PES-1 energies differ from the tabulated electronic reference points.')

    def internal_cm1(self, rows):
        points = np.ascontiguousarray(rows, dtype=np.float64).reshape(-1, 6)
        out = np.empty(len(points))
        self.routine(len(points), self.parameters, points, out)
        if not np.isfinite(out).all():
            raise ValueError('Nonfinite author energy')
        return out

    def __call__(self, xyz):
        r, angles = internal_xyz(xyz)
        return self.internal_cm1(np.concatenate((r, angles), axis=-1)).reshape(r.shape[:-1]) * CM_TO_EV

    def archive_mismatch_cm1(self):
        x = self.examples[self.examples[:, 0] > 0].copy()
        rows = np.c_[x[:, :3], np.deg2rad(x[:, 3:6][:, ::-1])]
        residual = self.internal_cm1(rows) - x[:, 6]
        return float(np.max(abs(residual[10:] - np.mean(residual[:10]))))

def gas_delta(xyz, params, reference):
    minimum=np.array([[0.,0.,0.]]+[[1.07736927*np.cos(a),1.07736927*np.sin(a),0.] for a in np.arange(3)*2*np.pi/3])
    return surface_correction(xyz,reference(xyz)-reference(minimum),params)
