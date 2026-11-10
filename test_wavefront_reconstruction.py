#%%
from datetime import datetime

import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np

from diffractionphasemicroscope import make_dpm, scan_dpm
from functions import (
    letterwavefront,
    referencewavefront,
)
from plotting_functions import (
    imshow_amplitude_and_phase,
    imshow_jones_vector,
    imshow_real_imaginary,
    imshow_stokes_vector,
)
from wavefront_reconstruction import *


def test_fourier_reconstruction_scalar():
    # To test phase_reconstruction_fourier_scalar()
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    factor_spatialfilter_diameter=.6
    grating_period = 40e-6
    dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                                        f, extent_pupilgrid, 
                                        gamma=gamma, 
                                        factor_period_pixelpitch=factor_period_pixelpitch,
                                        factor_spatialfilter_diameter=factor_spatialfilter_diameter,
                                        polarization=False)
    scan_dpm(dpm)

    for type in ['RI', 'APh']:
        wf_in = letterwavefront(dpm, polarized=False, type=type)
        # scan_dpm(dpm)

        wf_out_reference = dpm.forward(referencewavefront(dpm))
        wf_out = dpm.forward(wf_in)
        wf_out_netjes = wf_out.intensity - wf_out_reference.intensity
        offset = (dpm.pupil_grid.delta*dpm.pupil_grid.dims)[0] / dpm.grating.period
        werkt = fourier_reconstruction_scalar(np.asarray(wf_out_netjes.shaped), 
                                            offset*factor_spatialfilter_diameter, offset, show=True)
        
        werkt = hc.Wavefront(hc.Field(werkt, dpm.pupil_grid), dpm.wavelength)
        if type=='RI':
            imshow_real_imaginary(wf_in, title="wf_in")#, filename="20261110_wf_in_scalar_RI.png")
            imshow_real_imaginary(werkt, title=f"Reconstructed wavefront using Fourier transform\ngrating_period={grating_period:.6f}", 
            filename="images/20261110_fourier_reconstruction_scalar_RI_+offset_bigholecenter.png")
        if type=='APh':
            imshow_amplitude_and_phase(wf_in, title="wf_in")#, filename="20261110_wf_in_scalar_APh.png")
            imshow_amplitude_and_phase(werkt, title=f"Reconstructed wavefront using Fourier transform\ngrating_period={grating_period:.6f}", 
            filename="images/20261110_fourier_reconstruction_scalar_APh_+offset_bigholecenter.png")


def test_fourier_reconstruction_polarization():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 40e-6 # aantal pixels in fourier domein, maar niet de 'zoom'
    factor_spatialfilter_diameter=.5

    dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                                        f, extent_pupilgrid, 
                                        gamma=gamma, 
                                        factor_period_pixelpitch=factor_period_pixelpitch,
                                        factor_spatialfilter_diameter=factor_spatialfilter_diameter)
    scan_dpm(dpm)
    # Versie met polarisatie
    for type in ['RI', 'APh']:
        wf_in = letterwavefront(dpm, polarized=True, type=type, size="klein")
        
        wf_out_reference = dpm.forward(referencewavefront(dpm, polarized=True))
        wf_out = dpm.forward(wf_in)

        wf_out_netjes = wf_out.intensity - wf_out_reference.intensity
        offset = (dpm.pupil_grid.delta*dpm.pupil_grid.dims)[0] / dpm.grating_L.period
        werkt = fourier_reconstruction_polarization(np.asarray(wf_out_netjes.shaped), 
                                            offset*factor_spatialfilter_diameter, offset, show=True)
        
        werkt_wf = hc.Wavefront(hc.Field(werkt, dpm.pupil_grid), dpm.wavelength)
        
        if type=='APh':
            imshow_amplitude_and_phase(wf_in, title="wf_in")#, filename="20261110_wf_in_polarization_APh.png")
            imshow_amplitude_and_phase(werkt_wf, title="Reconstructed wavefront using Fourier transform", 
            filename="images/20261110_fourier_reconstruction_polarization_APh_+offset_bigholecenter.png")
        elif type=='RI':
            imshow_jones_vector(wf_in, title="wf_in")#, filename="20261110_wf_in_polarization_RI.png")
            imshow_jones_vector(werkt_wf, title=f"Reconstructed wavefront using Fourier transform\ngrating_period={grating_period}", 
            filename="images/20261110_fourier_reconstruction_polarization_RI_+offset_bigholecenter.png")


def test_nonlinear_reconstruction_scalar_zelfgemaakt():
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
                    polarization=False)

    wf_in = letterwavefront(dpm, polarized=False)
    imshow_real_imaginary(wf_in, title="wf_in")
    #imshow_amplitude_and_phase(wf_in)
    wf_out = dpm.forward(wf_in)

    first_guess = referencewavefront(dpm).electric_field
    n_iter = 10
    result_conj_field, errors_conj_field = nonlinear_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='conjugate', mode='wholefield')
    imshow_real_imaginary(result_conj_field, title='conjugate gradient, whole field')
    result_steep_field, errors_steep_field = nonlinear_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='steepest', mode='wholefield')
    imshow_real_imaginary(result_steep_field, title='steepest descent, whole field')
    # result_conj_phase, errors_conj_phase = wavefront_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='conjugate', mode='phaseonly')
    # imshow_real_imaginary(result_conj_phase)
    # result_steep_phase, errors_steep_phase = wavefront_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='steepest', mode='phaseonly')
    # imshow_real_imaginary(result_steep_phase)

    
    plt.plot(errors_steep_field, label='steepest descent, whole field')
    plt.plot(errors_conj_field, label='conjugate gradient, whole field')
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
    grating_period = 100e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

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

    for method, maxiter in [['CG',50]]:
        start_time = datetime.now()  # noqa: DTZ005
        result = nonlinear_reconstruction_scalar(guess, wf_out.intensity, dpm, method=method,show=True, maxiter=maxiter)
        end_time = datetime.now()  # noqa: DTZ005
        print(f"Method {method} took {end_time-start_time} to complete")
        imshow_amplitude_and_phase(result, title=f"Method {method} took {end_time-start_time} to complete")
        imshow_real_imaginary(result, title=f"Method {method} took {end_time-start_time} to complete")


def test_nonlinear_reconstruction_polarization_zelfgemaakt():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6 
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 100e-6 # aantal pixels in fourier domein, maar niet de 'zoom'
    factor_spatialfilter_diameter=0.6
    dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                    f, extent_pupilgrid, 
                    gamma=gamma, 
                    factor_period_pixelpitch=factor_period_pixelpitch,
                    factor_spatialfilter_diameter=factor_spatialfilter_diameter,
                    polarization=False)

    wf_in = letterwavefront(dpm, polarized=True)
    imshow_jones_vector(wf_in, title="wf_in")
    #imshow_amplitude_and_phase(wf_in)
    wf_out = dpm.forward(wf_in)

    first_guess = referencewavefront(dpm, polarized=True).electric_field
    n_iter = 10
    result_conj_field, errors_conj_field = nonlinear_reconstruction_polarization_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='conjugate', mode='wholefield')
    imshow_jones_vector(result_conj_field, title='conjugate gradient, whole field')
    result_steep_field, errors_steep_field = nonlinear_reconstruction_polarization_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='steepest', mode='wholefield')
    imshow_jones_vector(result_steep_field, title='steepest descent, whole field')
    # result_conj_phase, errors_conj_phase = wavefront_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='conjugate', mode='phaseonly')
    # imshow_jones_vector(result_conj_phase)
    # result_steep_phase, errors_steep_phase = wavefront_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='steepest', mode='phaseonly')
    # imshow_jones_vector(result_steep_phase)

    
    plt.plot(errors_steep_field, label='steepest descent, whole field')
    plt.plot(errors_conj_field, label='conjugate gradient, whole field')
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
        reconstruction = nonlinear_reconstruction_polarization(guess, measurement, dpm, method=method, maxiter=maxiter)
        end_time = datetime.now()  # noqa: DTZ005
        print(f"Method {method} took {end_time-start_time} to complete")
        imshow_jones_vector(reconstruction, title=f"Method {method} took {end_time-start_time} to complete")
        wf_reconstructed = hc.Wavefront(reconstruction, dpm.wavelength)
        imshow_stokes_vector(wf_reconstructed, title=f"Method {method} took {end_time-start_time} to complete")

#%%
if __name__ == "__main__":
    test_fourier_reconstruction_scalar()
    test_fourier_reconstruction_polarization()
    test_nonlinear_reconstruction_scalar_zelfgemaakt()
    test_nonlinear_reconstruction_scalar()
    test_nonlinear_reconstruction_polarization_zelfgemaakt()
    test_nonlinear_reconstruction_polarization()



# def test_nonlinear_reconstruction(dpm, name_variable):
#     wf_in = testwavefront(dpm)
#     wf_out = dpm.forward(testwavefront(dpm))
#     guess = hc.Field(dpm.aperture, dpm.pupil_grid) # first guess
#     scan_dpm(dpm, show=False)
#     suptitle, filename = get_suptitle_filename(dpm)
#     result = wavefront_reconstruction_scalar(guess, wf_out.intensity, dpm, n_iter=10, show=False)
#     imshow_amplitude_and_phase(result - wf_in.electric_field, title=f"Remaining difference betweeen input wavefront and reconstructed wavefront\n{suptitle}",
#                                filename="images/nonlinear_difference_"+name_variable+"_"+filename+".png", vminI=0, vmaxI=1, show=False)

# for grating_period_temp in np.arange(25e-6, 30.1e-6, 1e-6):
#     print("grating_period =", grating_period_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period_temp, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm)
# for f_temp in np.arange(0.02, 0.091, 0.01):
#     print("f =", f_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f_temp, extent_pupilgrid, 
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm)
# for extent_pupilgrid_temp in np.arange(1500e-6, 4000e-6, 500e-6):
#     print("extent_pupilgrid =", extent_pupilgrid_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid_temp, 
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm)

# for gamma_temp in [1,2,3,4,5,6]:
#     print("gamma =", gamma_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      gamma=gamma_temp, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm)
# for factor_period_pixelpitch_temp in np.arange(4.13, 6.13, 0.1):
#     print("factor_period_pixelpitch =", factor_period_pixelpitch_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch_temp)
#     test_nonlinear_reconstruction(dpm)
# for factor_spatialfilter_diameter_temp in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
#     variable = "factor_spatialfilter_diameter"
#     print(variable, "=", factor_spatialfilter_diameter_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      factor_spatialfilter_diameter=factor_spatialfilter_diameter_temp,
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm, variable)

