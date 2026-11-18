#%%
import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np

from diffractionphasemicroscope import make_dpm
from functions import (
    letterwavefront,
    referencewavefront,
    rms,
)
from plotting_functions import (
    imshow_amplitude_and_phase,
    imshow_before_after,
    imshow_real_imaginary,
    imshow_stokes_vector,
)
from wavefront_reconstruction import *


def test_fourier_reconstruction(show=False):    
    for polarized in [False, True]:
        dpm = make_dpm(polarization=polarized)
        wf_in = letterwavefront(dpm)
        
        wf_out_reference = dpm.forward(referencewavefront(dpm, shape='circle'))
        wf_out = dpm.forward(wf_in)
        wf_out_netjes = wf_out.intensity #- wf_out_reference.intensity
        wf_reconstructed = fourier_reconstruction(wf_out_netjes, dpm, show=False)
        
        # If these fail, something has changed in the reconstruction
        if polarized:
            assert abs(np.abs(rms(wf_in.electric_field, wf_reconstructed)) - 0.2688114064529624) < 1e-15
        else:
            assert abs(np.abs(rms(wf_in.electric_field, wf_reconstructed)) - 0.2616085832007185) < 1e-15

        if show:
            imshow_before_after(wf_in, wf_reconstructed, imshow_real_imaginary, title="Reconstructed wavefront using Fourier transform")
            imshow_before_after(wf_in, wf_reconstructed, title="Reconstructed wavefront using Fourier transform")

def test_fourier_reconstruction_with_phase_correction(show=False):
    for polarized in [False]:
        dpm = make_dpm(polarization=polarized, pinhole_location='side')

        wf_in = letterwavefront(dpm, type='APh')
        wf_ref_in = referencewavefront(dpm, shape='circle')
        wf_ref_out = dpm.forward(wf_ref_in)
        wf_out = dpm.forward(wf_in)
        wf_out_netjes = wf_out.intensity #- wf_ref_out.intensity

        phaseshift = 0
        field = fourier_reconstruction_with_phase_correction(wf_out_netjes, dpm)
        wf_reconstructed_phaseshift = hc.Wavefront(field, dpm.wavelength)
        
        test = rms(wf_in.electric_field, field)
        # If these fail, something has changed in the reconstruction
        if polarized:
            assert abs(np.abs(test) - 0.) < 1e-15 # getal invullen als hij met polarisatie werkt
        else:
            assert abs(np.abs(test) - 0.26199024403234195) < 1e-15

        if show:
            imshow_before_after(wf_in, wf_reconstructed_phaseshift, vmaxp=np.pi, title=f"Reconstructed wavefront with phase shifted by {phaseshift}")
            imshow_before_after(wf_in, wf_reconstructed_phaseshift, imshow_real_imaginary, vmaxp=np.pi, title=f"Reconstructed wavefront with phase shifted by {phaseshift}")
            imshow_before_after(wf_in, wf_reconstructed_phaseshift, imshow_stokes_vector, vmaxp=np.pi, title=f"Reconstructed wavefront with phase shifted by {phaseshift}")
            # imshow_stokes_vector(hc.QuarterWavePlate(np.pi/4)(wf_reconstructed_phaseshift), title="Reconstructed wavefront with QuarterWavePlate(np.pi/4)")
            # imshow_amplitude_and_phase(hc.QuarterWavePlate(np.pi/4)(wf_reconstructed_phaseshift), title="Reconstructed wavefront with QuarterWavePlate(np.pi/4)", filename=f"images/{today()}_nonlinear_reconstruction_polarization_qwp.png")
            # imshow_real_imaginary(hc.QuarterWavePlate(np.pi/4)(wf_reconstructed_phaseshift), title="Reconstructed wavefront with QuarterWavePlate(np.pi/4)", filename=f"images/{today()}_nonlinear_reconstruction_polarization_qwp_RI.png")
        

def test_nonlinear_reconstruction_zelfgemaakt(show=False):
    for polarized in [False]:
        dpm = make_dpm(grating_period = 100e-6, polarization=polarized, pinhole_location='center')

        wf_in = letterwavefront(dpm)
        wf_out = dpm.forward(wf_in)

        first_guess = referencewavefront(dpm, shape='circle').electric_field
        guess_phaseonly = np.abs(wf_in.electric_field) * np.exp(1j * np.angle(first_guess))
        first_guess = guess_phaseonly
        n_iter = 5
        result_steep_field, errors_steep_field = nonlinear_reconstruction_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='steepest', mode='wholefield')
        result_steep_phase, errors_steep_phase = nonlinear_reconstruction_zelfgemaakt(guess_phaseonly, wf_out.intensity, dpm, n_iter, method='steepest', mode='phaseonly')

        # If these fail, something has changed in the reconstruction
        if polarized:
            assert abs(np.abs(rms(wf_in.electric_field, result_steep_field)) - 0.) < 1e-15 # getal invullen als hij met polarisatie werkt
        else:
            assert abs(np.abs(rms(wf_in.electric_field, result_steep_field)) - 0.18621128822887173) < 1e-15
            assert abs(np.abs(rms(wf_in.electric_field, result_steep_phase)) - 0.19003537653602828) < 1e-15
            assert abs(sum(errors_steep_field) - 0.9738944458814693) < 1e-15
        
        if show:
            imshow_amplitude_and_phase(result_steep_field, title=f'steepest descent, whole field ({n_iter} iterations)')
            imshow_amplitude_and_phase(result_steep_phase, title=f'steepest descent, phase only ({n_iter} iterations)')
            
            plt.plot(errors_steep_field, label='steepest descent, whole field')
            plt.plot(errors_steep_phase, label='steepest descent, phase only')
            plt.yscale('log')
            plt.xlabel('iterations')
            plt.ylabel('loss function')
            plt.legend()
            plt.show()

def test_nonlinear_reconstruction(show=False):
    for polarized in [False]:
        dpm = make_dpm(grating_period = 100e-6, polarization=polarized)

        wf_in = letterwavefront(dpm, type="APh")
        wf_out = dpm.forward(wf_in)
        guess = referencewavefront(dpm).electric_field

        method = 'L-BFGS-B'
        maxiter = 5
        options = {'maxiter':maxiter, 'disp':True}#, 'return_all':True}
        result, errors = nonlinear_reconstruction(guess, wf_out.intensity, dpm, method=method, show=True, options=options)
        
        # If these fail, something has changed in the reconstruction
        if polarized:
            assert abs(np.abs(rms(wf_in.electric_field, result)) - 0.) < 1e-15 # getal invullen als hij met polarisatie werkt
        else:
            assert abs(np.abs(rms(wf_in.electric_field, result)) - 0.17960615318820344) < 1e-15
            assert abs(sum(errors) - 3899.60155323952) < 1e-15
        
        if show:
            imshow_before_after(wf_in, result, title=f"Nonlinear reconstruction, with method {method} and {maxiter} iterations")
            imshow_before_after(wf_in, result, imshow_real_imaginary, title=f"Nonlinear reconstruction, with method {method} and {maxiter} iterations")
            
            plt.plot(errors, label=method)
            plt.yscale('log')
            plt.xlabel('iterations')
            plt.ylabel('loss function')
            plt.legend()
            plt.show()

if __name__ == "__main__":
    test_fourier_reconstruction(show=True)
    test_fourier_reconstruction_with_phase_correction(show=True)
    test_nonlinear_reconstruction_zelfgemaakt(show=True)
    test_nonlinear_reconstruction(show=True)
