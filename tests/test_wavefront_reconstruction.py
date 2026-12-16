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
    for polarized in [False]:
        dpm = make_dpm(polarization=polarized)

        wf_in = letterwavefront(dpm, type='APh')
        wf_ref_in = referencewavefront(dpm)
        wf_ref_out = dpm.forward(wf_ref_in)
        wf_out = dpm.forward(wf_in)
        wf_out_netjes = wf_out.intensity #- wf_ref_out.intensity

        wf_rec = fourier_reconstruction(wf_out_netjes, dpm)
        field = wf_rec.electric_field
        
        if show:
            imshow_before_after(wf_in, wf_rec, vmaxp=np.pi, title="Reconstructed wavefront")
            imshow_before_after(wf_in, wf_rec, imshow_real_imaginary, vmaxp=np.pi, title="Reconstructed wavefront")
            imshow_before_after(wf_in, wf_rec, imshow_stokes_vector, vmaxp=np.pi, title="Reconstructed wavefront")
            # imshow_stokes_vector(hc.QuarterWavePlate(np.pi/4)(wf_reconstructed_phaseshift), title="Reconstructed wavefront with QuarterWavePlate(np.pi/4)")
            # imshow_amplitude_and_phase(hc.QuarterWavePlate(np.pi/4)(wf_reconstructed_phaseshift), title="Reconstructed wavefront with QuarterWavePlate(np.pi/4)", filename=f"images/{today()}_nonlinear_reconstruction_polarization_qwp.png")
            # imshow_real_imaginary(hc.QuarterWavePlate(np.pi/4)(wf_reconstructed_phaseshift), title="Reconstructed wavefront with QuarterWavePlate(np.pi/4)", filename=f"images/{today()}_nonlinear_reconstruction_polarization_qwp_RI.png")

        # If these fail, something has changed in the reconstruction
        if polarized:
            print(np.abs(rms(wf_in.electric_field - field)))
            assert abs(np.abs(rms(wf_in.electric_field - field)) - 0.) < 1e-15 # getal invullen als hij met polarisatie werkt
        else:
            print(np.abs(rms(wf_in.electric_field - field)))
            assert abs(np.abs(rms(wf_in.electric_field - field)) - 0.2621404538545736) < 1e-15
            print(np.mean(np.angle(field)))
            assert np.mean(np.angle(field)) < 1e-16


def test_nonlinear_reconstruction(show=False):
    for polarized in [False]:
        for phaseonly in [False, True]:
            dpm = make_dpm(grating_period = 100e-6, polarization=polarized)

            wf_in = letterwavefront(dpm, type="APh")
            wf_out = dpm.forward(wf_in)
            guess = referencewavefront(dpm).electric_field

            maxiter = 5
            methods = ['steepest', 'L-BFGS-B']
            for method in methods:
                options = {'maxiter':maxiter, 'disp':True}#, 'return_all':True}
                wf_rec, loss_history = nonlinear_reconstruction(guess, wf_out.intensity, dpm, method=method, show=show, options=options, phaseonly=phaseonly)
                
                if show:
                    imshow_before_after(wf_in, wf_rec, title=f"Nonlinear reconstruction, with method {method} and {maxiter} iterations")
                    imshow_before_after(wf_in, wf_rec, imshow_real_imaginary, title=f"Nonlinear reconstruction, with method {method} and {maxiter} iterations")
                    
                    plt.plot(loss_history)
                    plt.yscale('log')
                    plt.xlabel('iterations')
                    plt.ylabel('loss function')
                    plt.show()
                
                if method == 'steepest':
                    # If these fail, something has changed in the reconstruction
                    if polarized:
                        assert abs(np.abs(rms(wf_in.electric_field - wf_rec.electric_field)) - 0.) < 1e-15 # getal invullen als hij met polarisatie werkt
                    else:
                        print(np.abs(rms(wf_in.electric_field - wf_rec.electric_field)))
                        print(sum(loss_history))
                        if phaseonly:
                            assert abs(np.abs(rms(wf_in.electric_field - wf_rec.electric_field)) - 0.30911892773381483) < 1e-15
                            assert abs(sum(loss_history) - 525.5996818777339) < 1e-15
                        else:
                            assert abs(np.abs(rms(wf_in.electric_field - wf_rec.electric_field)) - 0.4195095580225193) < 1e-15
                            assert abs(sum(loss_history) - 515.4334355792041) < 1e-15
            
                if method == 'L-BFGS-B':
                    # If these fail, something has changed in the reconstruction
                    if polarized:
                        assert abs(np.abs(rms(wf_in.electric_field - wf_rec.electric_field)) - 0.) < 1e-15 # getal invullen als hij met polarisatie werkt
                    else:
                        print(np.abs(rms(wf_in.electric_field - wf_rec.electric_field)))
                        print(sum(loss_history))
                        if phaseonly:
                            assert abs(np.abs(rms(wf_in.electric_field - wf_rec.electric_field)) - 0.34535414206697873) < 1e-15 
                            assert abs(sum(loss_history) - 525.0684963333756) < 1e-15
                        else:
                            assert abs(np.abs(rms(wf_in.electric_field - wf_rec.electric_field)) - 0.42578941140527016) < 1e-15 
                            assert abs(sum(loss_history) - 447.7841528244076) < 1e-15 


if __name__ == "__main__":
    # test_fourier_reconstruction(show=True)
    test_nonlinear_reconstruction(show=True)
