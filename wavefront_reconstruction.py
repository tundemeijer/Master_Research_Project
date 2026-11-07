#%%
from datetime import datetime

import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

from diffractionphasemicroscope import make_dpm, make_scalar_dpm, scan_dpm
from functions import (
    complex_to_real,
    real_to_complex,
    referencewavefront,
    testwavefront,
)
from plotting_functions import (
    get_suptitle_filename,
    imshow_intensity_and_phase,
    imshow_real_imaginary,
)
from functions import img_to_arr, letterwavefront


def phase_reconstruction_fourier_polarization(interferogram, diameter, offset):
    '''
    Nog niet correct, vermengt de x- en y-componenten van het inkomende veld
    In:
        interferogram  --  Field or numpy array
        diameter  --  integer, size of the sidelobe
        offset  --  integer, distance from the center to the sidelobe
    '''

    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(interferogram)))
    mask_x = np.asarray(hc.evaluate_supersampled(hc.make_circular_aperture(diameter, [offset,0]),
                                               grid=hc.make_uniform_grid(F.shape, F.shape[0]), 
                                               oversampling=2).shaped) # type: ignore
    F_sideband_x = F*mask_x
    F_centered_x = np.roll(F_sideband_x,shift=(0,-offset),axis=(0,1))

    mask_y = np.asarray(hc.evaluate_supersampled(hc.make_circular_aperture(diameter, [0, offset]),
                                               grid=hc.make_uniform_grid(F.shape, F.shape[0]), 
                                               oversampling=2).shaped) # type: ignore
    F_sideband_y = F*mask_y
    F_centered_y = np.roll(F_sideband_y,shift=(-offset,0),axis=(0,1))

    # # Show what's happening
    # plt.imshow(np.log10(np.abs(F)))
    # plt.title("log10(fft(interferogram))")
    # plt.show()
    # ncols = 2
    # fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(3*ncols,3))
    # axes[0].set_title('x')
    # axes[0].imshow(np.log10(np.abs(F_sideband_x)))
    # axes[1].set_title('y')
    # axes[1].imshow(np.log10(np.abs(F_sideband_y)))
    # plt.show()
    field_x = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F_centered_x)))
    field_y = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F_centered_y)))
    return [field_x, field_y] #np.conj([field_x, field_y]) * 1j


def phase_reconstruction_fourier_scalar(interferogram, diameter, offset):
    '''
    In:
        interferogram  --  Field or numpy array
        diameter  --  integer, size of the sidelobe
        offset  --  integer, distance from the center to the sidelobe
    '''

    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(interferogram)))
    mask = np.asarray(hc.evaluate_supersampled(hc.make_circular_aperture(diameter, [0, offset]),
                                               grid=hc.make_uniform_grid(F.shape, F.shape[0]), 
                                               oversampling=2).shaped) # type: ignore
    F_sideband = F*mask
    F_centered = np.roll(F_sideband,shift=(-offset,0),axis=(0,1))

    # Show what's happening
    # plt.imshow(np.log10(np.abs(F)))
    # plt.title("log10(fft(interferogram))")
    # plt.show()
    # ncols = 2
    # _fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(3*ncols,3))
    # axes[0].set_title('Not centered')
    # axes[0].imshow(np.log10(np.abs(F_sideband)))
    # axes[1].set_title('Centered')
    # axes[1].imshow(np.log10(np.abs(F_centered)))
    # plt.show()

    field = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F_centered)))
    return field #np.conj(field) * 1j


if __name__ == '__main__':
    # To test phase_reconstruction_fourier_fringe_analysis()
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6 
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 40e-6 # aantal pixels in fourier domein, maar niet de 'zoom'
    factor_spatialfilter_diameter=.5

    dpm = make_scalar_dpm(wavelength, grating_period, grating_amplitude, 
                                        f, extent_pupilgrid, 
                                        gamma=gamma, 
                                        factor_period_pixelpitch=factor_period_pixelpitch,
                                        factor_spatialfilter_diameter=factor_spatialfilter_diameter)
    
    Rx = img_to_arr('Rx.png', dpm.pupil_grid.dims)
    Ix = img_to_arr('Ix.png', dpm.pupil_grid.dims)
    wf_in = hc.Wavefront(hc.Field(Rx+1j*Ix, dpm.pupil_grid), dpm.wavelength)
    #imshow_real_imaginary(wf_in)
    #imshow_intensity_and_phase(wf_in)
    scan_dpm(dpm)

    wf_out_reference = dpm.forward(referencewavefront(dpm))
    wf_out = dpm.forward(wf_in)
    wf_out_netjes = wf_out.intensity #- wf_out_reference.intensity
    offset = (dpm.pupil_grid.delta*dpm.pupil_grid.dims)[0] / dpm.grating.period
    werkt = phase_reconstruction_fourier_scalar(np.asarray(wf_out_netjes.shaped), 
                                        offset*factor_spatialfilter_diameter, offset)
    
    imshow_real_imaginary(werkt, title=f"Reconstructed wavefront using Fourier transform\ngrating_period={grating_period}")
    #imshow_intensity_and_phase(werkt, title="Reconstructed wavefront using Fourier transform")

#%%

def wavefront_reconstruction_scalar_zelfgemaakt(initial_guess, measurement, dpm, n_iter, method='conjugate', mode='wholefield'):
    ''' 
    Reconstruct an incoming electric field on a Diffraction Phase Microscope, using backpropagation
    Two possible methods: steepest descent, or conjugate gradient
    Can reconstruct either the entire electric field, or only the phase while keeping the input intensity constant
    In:
        initial_guess : Field
        measurement : intensity
        dpm : ScalarDPM
    Out: 
        guess: Field
        errors: value of the loss function at each step
    '''
    guess = initial_guess
    weights = np.ones_like(measurement)

    # Cost function
    def costfunction(guess):
        Eout = dpm.forward(hc.Wavefront(guess, dpm.wavelength)).electric_field
        I = np.abs(Eout)**2
        J = weights * (measurement - I)**2
        return np.sum(J)
    
    def gradient(guess):
        Eout = dpm.forward(hc.Wavefront(guess, dpm.wavelength)).electric_field
        I = np.abs(Eout)**2    
        dI = -2 * weights * (measurement - I) # Gradient of cost function
        dEout = 2 * dI * Eout # Gradient of output electric field
        dEin = dpm.backward(hc.Wavefront(dEout, dpm.wavelength)).electric_field # Gradient of input electric field
        return dEin
    
    errors = []
    learning_rate = 1
    gamma = 0

    grad_prev = gradient(guess) #grad
    step_direction_prev = grad_prev #grad
    
    for i in tqdm(range(1,n_iter+1)):
        J = costfunction(guess)
        errors.append(J)
        if J < 1e-3:
            return guess, errors

        grad = gradient(guess)
        if method=='conjugate':
            gamma = np.dot((grad - grad_prev), grad) / np.dot(grad_prev, grad_prev)
            step_direction = grad + gamma * step_direction_prev
        else:
            step_direction = grad # if not using conjugate
        
        learning_rate = minimize(fun=lambda x: costfunction(guess - x * step_direction), x0=learning_rate).x

        if mode == 'wholefield':
            guess = guess - grad * learning_rate
        elif mode == 'phaseonly':
            dPh = np.imag(grad * np.conjugate(guess))
            phase = np.angle(guess) - learning_rate * dPh
            guess = np.abs(guess) * np.exp(1j * phase)
            
    return guess, errors

if __name__ == '__main__':
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6 
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 100e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

    dpm = make_scalar_dpm(wavelength, grating_period, grating_amplitude, 
                    f, extent_pupilgrid, 
                    gamma=gamma, 
                    factor_period_pixelpitch=factor_period_pixelpitch,
                    factor_spatialfilter_diameter=0.6)

    wf_in = letterwavefront(dpm, polarized=False)
    imshow_real_imaginary(wf_in)
    #imshow_intensity_and_phase(wf_in)
    wf_out = dpm.forward(wf_in)

    first_guess = referencewavefront(dpm).electric_field
    n_iter = 10
    result_conj_field, errors_conj_field = wavefront_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='conjugate', mode='wholefield')
    imshow_real_imaginary(result_conj_field)
    result_steep_field, errors_steep_field = wavefront_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='steepest', mode='wholefield')
    imshow_real_imaginary(result_steep_field)
    # result_conj_phase, errors_conj_phase = wavefront_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='conjugate', mode='phaseonly')
    # imshow_real_imaginary(result_conj_phase)
    # result_steep_phase, errors_steep_phase = wavefront_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='steepest', mode='phaseonly')
    # imshow_real_imaginary(result_steep_phase)

    
    plt.plot(errors_steep_field, label='steepest descent, whole field')
    plt.plot(errors_conj_field, label='conjugate gradient, whole field')
    # plt.plot(errors_steep_phase, label='steepest descent, phase only')
    # plt.plot(errors_conj_phase, label='conjugate gradient, phase only')
    plt.yscale('log')
    plt.legend()
    plt.show()

#%%
def wavefront_reconstruction_scalar(initial_guess, measurement, dpm, method='Newton-CG', mode='wholefield', show=True):
    '''
    Reconstruct an incoming electric field on a Diffraction Phase Microscope, using backpropagation
    Uses scipy for minimizing the cost function
    Reconstructs the entire electric field
    TODO: add option for reconstructing only the phase
    In:
        initial_guess : Field
        measurement : intensity
        dpm : ScalarDPM
        method: Newton-CG seems the best, CG also works, L-BFGS-B is faster but less accurate
    Out: 
        guess: Field
        errors: value of the loss function at each step

    '''
    initial_guess = complex_to_real(initial_guess)
    weights = np.ones_like(measurement)

    def costfunction(guess):
        guess = real_to_complex(guess)
        Eout = dpm.forward(hc.Wavefront(hc.Field(guess, dpm.pupil_grid), dpm.wavelength)).electric_field
        I = np.abs(Eout)**2
        J = weights * (measurement - I)**2
        return np.sum(J)

    def gradient(guess):
        guess = real_to_complex(guess)
        Eout = dpm.forward(hc.Wavefront(hc.Field(guess, dpm.pupil_grid), dpm.wavelength)).electric_field
        I = np.abs(Eout)**2
        dI = -2 * weights * (measurement - I) # Gradient of cost function
        dEout = 2 * dI * Eout # Gradient of output electric field
        dEin = dpm.backward(hc.Wavefront(dEout, dpm.wavelength)).electric_field # Gradient of input electric field
        return complex_to_real(dEin)
        
    result = minimize(costfunction, x0=initial_guess, method=method, jac=gradient)
    return hc.Field(real_to_complex(result.x), dpm.pupil_grid)

if __name__ == '__main__':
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
                    factor_spatialfilter_diameter=0.6)

    wf_in = letterwavefront(dpm, polarized=False)
    imshow_intensity_and_phase(wf_in)
    wf_out = dpm.forward(wf_in)#testwavefront(dpm))
    imshow_intensity_and_phase(wf_out)
    guess = referencewavefront(dpm).electric_field

    for method in ['Newton-CG']:
        start_time = datetime.now()
        result = wavefront_reconstruction_scalar(guess, wf_out.intensity, dpm, method=method,show=True)
        end_time = datetime.now()
        print(f"Method {method} took {end_time-start_time} to complete")
        imshow_intensity_and_phase(result, title=f"Method {method} took {end_time-start_time} to complete")


# %% # Parameter scan voor nonlinear reconstruction

def test_nonlinear_reconstruction(dpm, name_variable):
    wf_in = testwavefront(dpm)
    wf_out = dpm.forward(testwavefront(dpm))
    guess = hc.Field(dpm.aperture, dpm.pupil_grid) # first guess
    scan_dpm(dpm, show=False)
    suptitle, filename = get_suptitle_filename(dpm)
    result = wavefront_reconstruction_scalar(guess, wf_out.intensity, dpm, n_iter=10, show=False)
    imshow_intensity_and_phase(result - wf_in.electric_field, title=f"Remaining difference betweeen input wavefront and reconstructed wavefront\n{suptitle}",
                               filename="images/nonlinear_difference_"+name_variable+"_"+filename+".png", vminI=0, vmaxI=1, show=False)
    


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

