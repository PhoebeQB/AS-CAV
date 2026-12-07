import tempfile
import unittest
from pathlib import Path
import numpy as np
from prvs_ads.prepare import prepare
from prvs_ads.response import HBAR, KB, band_peak, field, radial_trace, transferred_potential
from prvs_ads.feedback import CanonicalState, HamiltonianEvaluation, MeanFieldStepper, ModelContract


class WorkflowTests(unittest.TestCase):
    def test_grid_to_pulse(self):
        # An exactly solvable vibrational doublet checks the phase and frequency.
        b=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
        temperature=250.
        time=np.arange(301)*.2
        with tempfile.TemporaryDirectory() as folder:
            source, target = (Path(folder)/name for name in ('grid.npz','ops.npz'))
            np.savez(source,time_fs=time,basis=b,kinetic_eV=np.diag([0.,.27]),
                     surface_eV=np.zeros((len(time),2)),gas_reference_eV=[.01,.02],
                     gas_baseline_eV=[0.,0.],dipole0=[1.,-1.],alpha=np.tile([1.,-1.],(len(time),1)))
            prepare(source,target)
            with np.load(target) as z:
                np.testing.assert_allclose(z['initial_eV'][1]-z['initial_eV'][0],
                                           b.T@np.diag([.01,.02])@b,atol=1e-15)
                kick=.001
                result=radial_trace(time,z['initial_eV'][0],z['midpoint_eV'][:,0],
                                    z['dipole'][0],z['lab_readout'][:,0],temperature,kick)
            exact=np.tanh(.27/(2*KB*temperature))*np.sin(2*kick)/kick*np.sin(.27*time/HBAR)
            np.testing.assert_allclose(result,exact,rtol=0,atol=1e-11)

    def test_feedback(self):
        def provider(r,p):
            coupling=np.diag([-.1,.1])
            return HamiltonianEvaluation(float(p[0]**2/2),np.zeros(1),p,
                    np.diag([0.,.2])+r[0]*coupling,coupling[None],np.zeros((1,2,2)))
        stepper=MeanFieldStepper(provider,ModelContract('linear-coupling','two-level',derivatives_include_all_canonical_terms=True))
        for state,force in [(0,.1),(1,-.1)]:
            rho=np.diag(np.eye(2)[state])
            after,info=stepper.step(CanonicalState(np.zeros(1),np.zeros(1),rho),.2)
            np.testing.assert_allclose(after.P_eV_fs_A,[.2*force])
            np.testing.assert_allclose(after.R_A,[.02*force])
            self.assertLess(abs(info['energy_change_eV']),1e-12)

    def test_domains_and_fourier(self):
        with self.assertRaises(ValueError): transferred_potential([0.,0.],[1.],[1.,3.])
        time=np.arange(201)*.5
        y=np.sin(.35*time)
        nu=np.arange(1700.,2100.1,1.)
        taper=.5*(1+np.cos(np.pi*time/time[-1]))
        direct=np.trapezoid(y*taper*np.exp(-2j*np.pi*2.99792458e-5*nu[5]*time),time)
        np.testing.assert_allclose(field(time,y,nu)[5],direct,atol=1e-10)
        self.assertIsNone(band_peak(nu,nu,1800,1900))


if __name__=='__main__':
    unittest.main()
