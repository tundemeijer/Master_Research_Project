#%%
from datetime import datetime

import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np

from diffractionphasemicroscope import make_dpm, scan_dpm
from functions import (
    letterwavefront,
    referencewavefront,
    today,
)
from plotting_functions import (
    imshow_amplitude_and_phase,
    imshow_jones_vector,
    imshow_real_imaginary,
    imshow_stokes_vector,
)
from wavefront_reconstruction import *


def test_fourier_reconstruction():
    # To test fourier_reconstruction()
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    factor_spatialfilter_diameter=.6
    grating_period = 42e-6
    
    for polarized in [False]:
        dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                                            f, extent_pupilgrid, 
                                            gamma=gamma, 
                                            factor_period_pixelpitch=factor_period_pixelpitch,
                                            factor_spatialfilter_diameter=factor_spatialfilter_diameter,
                                            polarization=polarized)
        scan_dpm(dpm)
        wf_in = letterwavefront(dpm, polarized=polarized)
        imshow_amplitude_and_phase(wf_in)

        wf_out_reference = dpm.forward(referencewavefront(dpm, polarized=polarized, shape='circle'))
        wf_out = dpm.forward(wf_in)
        hc.imshow_field(wf_out.intensity, cmap='inferno')
        plt.show()
        wf_out_netjes = wf_out.intensity #- wf_out_reference.intensity
        offset = (dpm.pupil_grid.delta*dpm.pupil_grid.dims)[0] / dpm.grating.period
        diameter = offset * max(dpm.center_hole_diameter / dpm.hole_spacing, dpm.side_hole_diameter / dpm.hole_spacing)
        werkt = fourier_reconstruction(np.asarray(wf_out_netjes.shaped), 
                                            diameter, offset, 
                                            polarization=polarized, show=True)
        
        werkt = hc.Wavefront(hc.Field(werkt, dpm.pupil_grid), dpm.wavelength)
        # imshow_real_imaginary(wf_in, title="wf_in")
        imshow_real_imaginary(werkt, title=f"Reconstructed wavefront using Fourier transform\ngrating_period={grating_period:.6f}")
        # imshow_amplitude_and_phase(wf_in, title="wf_in")
        imshow_amplitude_and_phase(werkt, title=f"Reconstructed wavefront using Fourier transform\ngrating_period={grating_period:.6f}")
    

def test_fourier_reconstruction_with_phase_correction():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    factor_spatialfilter_diameter=.6
    grating_period = 42e-6
    for polarized in [True]:
        dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                                            f, extent_pupilgrid, 
                                            gamma=gamma, 
                                            factor_period_pixelpitch=factor_period_pixelpitch,
                                            factor_spatialfilter_diameter=factor_spatialfilter_diameter,
                                            polarization=polarized, pinhole_location='side')

        wf_in = letterwavefront(dpm, polarized=polarized, type='APh')
        wf_ref_in = referencewavefront(dpm, polarized=polarized, shape='circle')
        wf_ref_out = dpm.forward(wf_ref_in)
        wf_out = dpm.forward(wf_in)
        wf_out_netjes = wf_out.intensity #- wf_ref_out.intensity

        offset = (dpm.pupil_grid.delta*dpm.pupil_grid.dims)[0] / dpm.grating.period
        phaseshift = 0
        field = fourier_reconstruction_with_phase_correction(wf_out_netjes.shaped, wf_ref_out.intensity.shaped, offset*factor_spatialfilter_diameter, offset, polarized)
        wf_reconstructed_phaseshift = hc.Wavefront(hc.Field(field, dpm.pupil_grid), dpm.wavelength)

        imshow_amplitude_and_phase(wf_in, title="wf_in", vmaxp=np.pi)
        imshow_stokes_vector(wf_in, "wf_in")
        imshow_jones_vector(wf_in, "wf_in")
        imshow_real_imaginary(wf_in, title="wf_in", filename=f"images/{today()}_wf_in_polarization_APh_as_RI.png")
        imshow_amplitude_and_phase(wf_reconstructed_phaseshift, vmaxp=np.pi, title=f"Reconstructed wavefront with phase shifted by {phaseshift}")
        imshow_stokes_vector(wf_reconstructed_phaseshift, title=f"Reconstructed wavefront with phase shifted by {phaseshift}")
        imshow_stokes_vector(hc.QuarterWavePlate(np.pi/4)(wf_reconstructed_phaseshift), title=f"Reconstructed wavefront with QuarterWavePlate(np.pi/4)")
        imshow_amplitude_and_phase(hc.QuarterWavePlate(np.pi/4)(wf_reconstructed_phaseshift), title=f"Reconstructed wavefront with QuarterWavePlate(np.pi/4)", filename=f"images/{today()}_nonlinear_reconstruction_polarization_qwp.png")
        imshow_real_imaginary(hc.QuarterWavePlate(np.pi/4)(wf_reconstructed_phaseshift), title=f"Reconstructed wavefront with QuarterWavePlate(np.pi/4)", filename=f"images/{today()}_nonlinear_reconstruction_polarization_qwp_RI.png")
        
        # imshow_real_imaginary(wf_reconstructed_phaseshift, title=f"Reconstructed wavefront with phase shifted by {phaseshift}")


def test_nonlinear_reconstruction_scalar_zelfgemaakt():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6 
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 42e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

    polarized = False
    dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                    f, extent_pupilgrid, 
                    gamma=gamma, 
                    factor_period_pixelpitch=factor_period_pixelpitch,
                    factor_spatialfilter_diameter=0.6,
                    polarization=polarized, pinhole_location='center')

    wf_in = letterwavefront(dpm, polarized=polarized)
    # imshow_real_imaginary(wf_in, title="wf_in")
    imshow_amplitude_and_phase(wf_in, title="wf_in", vmaxp=np.pi)
    wf_out = dpm.forward(wf_in)

    first_guess = referencewavefront(dpm, polarized, shape='circle').electric_field
    n_iter = 10
    result_steep_field, errors_steep_field = nonlinear_reconstruction_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='steepest', mode='wholefield')
    imshow_amplitude_and_phase(result_steep_field, title=f'steepest descent, whole field ({n_iter} iterations)', filename=f"images/{today()}_nonlinear_reconstruction_scalar_N=10.png")
    # imshow_real_imaginary(result_steep_field, title='steepest descent, whole field')
    # result_conj_field, errors_conj_field = nonlinear_reconstruction_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='conjugate', mode='wholefield')
    # imshow_amplitude_and_phase(result_conj_field, title='conjugate gradient, whole field')
    # result_conj_phase, errors_conj_phase = wavefront_reconstruction_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='conjugate', mode='phaseonly')
    # imshow_real_imaginary(result_conj_phase)
    # result_steep_phase, errors_steep_phase = wavefront_reconstruction_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='steepest', mode='phaseonly')
    # imshow_real_imaginary(result_steep_phase)

    
    plt.plot(errors_steep_field, label='steepest descent, whole field')
    # plt.plot(errors_conj_field, label='conjugate gradient, whole field')
    # plt.plot(errors_steep_phase, label='steepest descent, phase only')
    # plt.plot(errors_conj_phase, label='conjugate gradient, phase only')
    plt.yscale('log')
    plt.xlabel('iterations')
    plt.ylabel('loss function')
    plt.legend()
    plt.show()

def test_nonlinear_reconstruction_scalar():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6 
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 42e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

    dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                    f, extent_pupilgrid, 
                    gamma=gamma, 
                    factor_period_pixelpitch=factor_period_pixelpitch,
                    factor_spatialfilter_diameter=0.6,
                    polarization=False)

    wf_in = letterwavefront(dpm, polarized=False, type="APh")
    imshow_amplitude_and_phase(wf_in, title="wf_in")
    imshow_real_imaginary(wf_in, title="wf_in")
    wf_out = dpm.forward(wf_in)
    # imshow_amplitude_and_phase(wf_out, title="wf_out")
    # imshow_real_imaginary(wf_out, title="wf_out")
    guess = referencewavefront(dpm).electric_field

    for method, maxiter in [['L-BFGS-B',500], ['CG',500], ['Newton-CG',50]]:
        start_time = datetime.now()  # noqa: DTZ005
        result = nonlinear_reconstruction(guess, wf_out.intensity, dpm, method=method,show=True, maxiter=maxiter)
        end_time = datetime.now()  # noqa: DTZ005
        print(f"Method {method} took {end_time-start_time} to complete")
        imshow_amplitude_and_phase(result, title=f"Method {method} took {end_time-start_time} to complete", filename=f"images/{today()}_nonlinear_reconstruction_scalar_scipy_{method}.png")
        # imshow_real_imaginary(result, title=f"Method {method} took {end_time-start_time} to complete")


def test_nonlinear_reconstruction_polarization_zelfgemaakt():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6 
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 100e-6 # aantal pixels in fourier domein, maar niet de 'zoom'
    factor_spatialfilter_diameter=0.6
    polarization = True
    dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                    f, extent_pupilgrid, 
                    gamma=gamma, 
                    factor_period_pixelpitch=factor_period_pixelpitch,
                    factor_spatialfilter_diameter=factor_spatialfilter_diameter,
                    polarization=polarization, pinhole_location='center')

    wf_in = letterwavefront(dpm, polarized=polarization)
    imshow_amplitude_and_phase(wf_in, title="wf_in")
    #imshow_amplitude_and_phase(wf_in)
    wf_out = dpm.forward(wf_in)

    first_guess = referencewavefront(dpm, polarized=polarization, shape='circle').electric_field
    n_iter = 10
    result_steep_field, errors_steep_field = nonlinear_reconstruction_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='steepest', mode='wholefield')
    imshow_amplitude_and_phase(hc.Wavefront(result_steep_field, dpm.wavelength), title='steepest descent, whole field', vmaxI=2, vmaxp=.1) 
    # result_conj_field, errors_conj_field = nonlinear_reconstruction_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='conjugate', mode='wholefield')
    # imshow_jones_vector(result_conj_field, title='conjugate gradient, whole field')
    # result_conj_phase, errors_conj_phase = wavefront_reconstruction_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='conjugate', mode='phaseonly')
    # imshow_jones_vector(result_conj_phase)
    # result_steep_phase, errors_steep_phase = wavefront_reconstruction_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='steepest', mode='phaseonly')
    # imshow_jones_vector(result_steep_phase)

    
    plt.plot(errors_steep_field, label='steepest descent, whole field')
    # plt.plot(errors_conj_field, label='conjugate gradient, whole field')
    # plt.plot(errors_steep_phase, label='steepest descent, phase only')
    # plt.plot(errors_conj_phase, label='conjugate gradient, phase only')
    plt.yscale('log')
    plt.legend()
    plt.show()

def test_nonlinear_reconstruction_polarization():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6 
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 100e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

    dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                    f, extent_pupilgrid, 
                    gamma=gamma, 
                    factor_period_pixelpitch=factor_period_pixelpitch,
                    factor_spatialfilter_diameter=0.6,
                    polarization=True)

    wf_in = letterwavefront(dpm)
    imshow_jones_vector(wf_in, title="wf_in")
    imshow_stokes_vector(wf_in, title="wf_in")
    wf_out = dpm.forward(wf_in)

    measurement = wf_out.intensity
    guess = referencewavefront(dpm, polarized=True).electric_field

    for method, maxiter in [['CG',50]]:
        start_time = datetime.now()  # noqa: DTZ005
        reconstruction = nonlinear_reconstruction(guess, measurement, dpm, method=method, maxiter=maxiter)
        end_time = datetime.now()  # noqa: DTZ005
        print(f"Method {method} took {end_time-start_time} to complete")
        imshow_jones_vector(reconstruction, title=f"Method {method} took {end_time-start_time} to complete")
        wf_reconstructed = hc.Wavefront(reconstruction, dpm.wavelength)
        imshow_stokes_vector(wf_reconstructed, title=f"Method {method} took {end_time-start_time} to complete")


if __name__ == "__main__":
    test_fourier_reconstruction()
    test_fourier_reconstruction_with_phase_correction()
    test_nonlinear_reconstruction_scalar_zelfgemaakt()
    test_nonlinear_reconstruction_scalar()
    test_nonlinear_reconstruction_polarization_zelfgemaakt()
    test_nonlinear_reconstruction_polarization()
