from datetime import datetime

import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

from functions import (
    complex_to_real,
    is_dpm_polarized,
    jones_to_real,
    make_mean_phase_0,
    real_to_complex,
    real_to_jones,
    referencewavefront,
    wrap_phase,
)


def fourier_reconstruction(interferogram, dpm, offset_sign=None, show=False):
    '''
    In:
        interferogram  --  Field
        diameter  --  integer, size of the sidelobe
        offset  --  integer, distance from the center to the sidelobe
    Out: 
        Field
    '''
    if interferogram.__class__.__name__ != "OldStyleField":
        raise TypeError ("interferogram must be a Field")
    valid_offset_sign = {None, -1,1}
    if offset_sign not in valid_offset_sign:
        raise ValueError (f"offset_sign must be one of {valid_offset_sign}.")
    if offset_sign is None:
        if dpm.pinhole_location == 'side':
            offset_sign = 1
        elif dpm.pinhole_location == 'center':
            offset_sign = -1
        else:
            raise ValueError ("Please provide offset sign")

    offset = offset_sign * (dpm.pupil_grid.delta*dpm.pupil_grid.dims)[0] / dpm.grating.period
    diameter = offset * max(dpm.center_hole_diameter / dpm.hole_spacing, dpm.side_hole_diameter / dpm.hole_spacing)
    polarization = is_dpm_polarized(dpm)
    
    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(interferogram.shaped)))
    
    mask_y = np.asarray(hc.evaluate_supersampled(hc.make_circular_aperture(diameter, [0, offset]),
                                            grid=hc.make_uniform_grid(F.shape, F.shape[0]), 
                                            oversampling=2).shaped) # type: ignore
    F_sideband_y = F*mask_y
    F_centered_y = np.roll(F_sideband_y,shift=(-offset,0),axis=(0,1))

    field_y = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F_centered_y)))
    field_y = np.rot90(field_y,2).flatten()

    if polarization:
        mask_x = np.asarray(hc.evaluate_supersampled(hc.make_circular_aperture(diameter, [offset,0]),
                                                grid=hc.make_uniform_grid(F.shape, F.shape[0]), 
                                                oversampling=2).shaped) # type: ignore
        F_sideband_x = F*mask_x
        F_centered_x = np.roll(F_sideband_x,shift=(0,-offset),axis=(0,1))

        field_x = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F_centered_x)))
        field_x = np.rot90(field_x,2).flatten()

    if show:
        plt.imshow(np.log10(np.abs(F)))

        # Draw the circle that is cut out
        center = len(F)//2
        theta = np.linspace( 0 , 2 * np.pi , 150 )
        radius = diameter*.5
        a = radius * np.cos( theta )
        b = radius * np.sin( theta )
        plt.plot(center+a, center+offset+b, 'r', linestyle='dashed')

        plt.title("log10(fft(interferogram))")
        plt.show()

    if polarization:
        return hc.Field([field_x.flatten(), field_y.flatten()], dpm.pupil_grid)
    return hc.Field(field_y.flatten(), dpm.pupil_grid)

def fourier_reconstruction_with_phase_correction(interferogram, dpm, phaseshift=0, offset_sign=None, show=False):
    '''
    In: 
        interferogram -- science image (Field or ndarray)
        reference -- interferogram from a flat wavefront (Field or ndarray)
    Out:
        Field
    '''
    reference = dpm.forward(referencewavefront(dpm)).intensity
    reconstructed = fourier_reconstruction(interferogram, 
                                        dpm, offset_sign, show)
    ref_reconstructed = fourier_reconstruction(reference, 
                                        dpm, offset_sign, show)
    phasediff = wrap_phase(np.angle(reconstructed) - np.angle(ref_reconstructed))
    field = np.abs(reconstructed) * np.exp(1j*(phasediff+phaseshift)) * dpm.aperture

    for i in range(len(field)):
        if np.abs(field[i]) == 0.:
            field[i] = 0+0j
    print(np.mean(np.angle(field)))
    return make_mean_phase_0(field, dpm)

def nonlinear_reconstruction(initial_guess, measurement, dpm, method='L-BFGS-B', mode='wholefield', show=True, tol=None, options=None):
    '''
    Reconstruct an incoming electric field on a Diffraction Phase Microscope, using backpropagation
    Uses scipy for minimizing the cost function
    Reconstructs the entire electric field
    In:
        initial_guess : Field
        measurement : intensity
        dpm : ScalarDPM or PolarizationDPM
        method: Newton-CG seems the best, CG also works, L-BFGS-B is faster but less accurate
    Out: 
        guess: Field
        errors: value of the loss function at each step
    TODO: add option for reconstructing only the phase
    '''
    if is_dpm_polarized(dpm):
        fun_real_to_complex = real_to_jones
        fun_complex_to_real = jones_to_real
    else:
        fun_real_to_complex = real_to_complex
        fun_complex_to_real = complex_to_real
    ref_in = referencewavefront(dpm)
    ref_back = dpm.backward(dpm.forward(ref_in))
    ref_corr = ref_in.electric_field / ref_back.electric_field

    initial_guess = fun_complex_to_real(initial_guess)
    weights = np.ones_like(measurement)

    def costfunction(guess):
        guess = fun_real_to_complex(guess)
        Eout = dpm.forward(hc.Wavefront(hc.Field(guess, dpm.pupil_grid), dpm.wavelength)).electric_field
        I = np.abs(Eout)**2
        J = weights * (measurement - I)**2
        return np.sum(J)

    def gradient(guess):
        guess = fun_real_to_complex(guess)
        Eout = dpm.forward(hc.Wavefront(hc.Field(guess, dpm.pupil_grid), dpm.wavelength)).electric_field
        I = np.abs(Eout)**2
        dI = -2 * weights * (measurement - I) # Gradient of cost function
        dEout = 2 * dI * Eout # Gradient of output electric field

        # Ensure the mean phase is 0
        # mask = (dpm.aperture != 0)
        # corr = np.mean(np.angle(dEout)[mask])
        # dEout = shift_phase(dEout, -corr)

        dEin = dpm.backward(hc.Wavefront(dEout, dpm.wavelength)).electric_field # Gradient of input electric field
        return fun_complex_to_real(dEin * ref_corr)
    
    loss_history = []
    def callback(intermediate_result):
        loss_history.append(intermediate_result.fun)
    
    start = datetime.now()  # noqa: DTZ005
    result = minimize(costfunction, x0=initial_guess, method=method, jac=gradient, tol=tol, options=options, callback=callback)
    end = datetime.now()  # noqa: DTZ005
    if show:
        print(result)
        print(f"Method {method} took {end-start} to complete")
    return hc.Field(fun_real_to_complex(result.x), dpm.pupil_grid), loss_history

def nonlinear_reconstruction_zelfgemaakt(initial_guess, measurement, dpm, n_iter, method='steepest', phaseonly=False, mode='wholefield', show=False):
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
    if is_dpm_polarized(dpm):
        fun_real_to_complex = real_to_jones
        fun_complex_to_real = jones_to_real
    else:
        fun_real_to_complex = real_to_complex
        fun_complex_to_real = complex_to_real
    ref_in = referencewavefront(dpm)
    ref_back = dpm.backward(dpm.forward(ref_in))
    ref_corr = ref_in.electric_field / ref_back.electric_field

    guess = fun_complex_to_real(initial_guess)
    weights = np.ones_like(measurement)

    def costfunction(guess):
        guess = fun_real_to_complex(guess)
        Eout = dpm.forward(hc.Wavefront(hc.Field(guess, dpm.pupil_grid), dpm.wavelength)).electric_field
        I = np.abs(Eout)**2
        J = weights * (measurement - I)**2
        return np.sum(J)
    
    def gradient(guess):
        guess = fun_real_to_complex(guess)
        Eout = dpm.forward(hc.Wavefront(hc.Field(guess, dpm.pupil_grid), dpm.wavelength)).electric_field
        I = np.abs(Eout)**2    
        dI = -2 * weights * (measurement - I) # Gradient of cost function
        dEout = 2 * dI * Eout # Gradient of output electric field
        dEin = dpm.backward(hc.Wavefront(dEout, dpm.wavelength)).electric_field # Gradient of input electric field
        return fun_complex_to_real(dEin * ref_corr)
    
    errors = []
    learning_rate = 1
    gamma = 0

    grad_prev = gradient(guess) #grad
    step_direction_prev = grad_prev #grad
    
    arr = range(1,n_iter+1)
    if show:
        arr = tqdm(arr)
    for i in arr:
        J = costfunction(guess)
        errors.append(J)

        grad = gradient(guess)
        if method=='conjugate':
            gamma = np.dot((grad - grad_prev), grad) / np.dot(grad_prev, grad_prev)
            step_direction = grad + gamma * step_direction_prev
        else:
            step_direction = grad # if not using conjugate
        
        learning_rate = minimize(fun=lambda x: costfunction(guess - x * step_direction), x0=learning_rate).x  # noqa: B023
        
        if phaseonly==False:#mode == 'wholefield':
            guess = guess - grad * learning_rate
        elif phaseonly==True:#mode == 'phaseonly':
            guess = real_to_complex(guess)
            grad = real_to_complex(grad)
            dPh = np.imag(grad * np.conjugate(guess))
            phase = np.angle(guess) - learning_rate * dPh
            guess = np.abs(guess) * np.exp(1j * phase)
            guess = complex_to_real(guess)
            
    return hc.Field(fun_real_to_complex(guess), dpm.pupil_grid), errors

def _nonlinear_reconstruction_scalar_zelfgemaakt(initial_guess, measurement, dpm, n_iter, method='conjugate', mode='wholefield'):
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
    ref_in = referencewavefront(dpm)
    ref_back = dpm.backward(dpm.forward(ref_in))
    ref_corr = ref_in.electric_field / ref_back.electric_field

    guess = initial_guess
    weights = np.ones_like(measurement)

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
        return dEin * ref_corr
    
    errors = []
    learning_rate = 1
    gamma = 0

    grad_prev = gradient(guess) #grad
    step_direction_prev = grad_prev #grad
    
    for i in tqdm(range(1,n_iter+1)):
        J = costfunction(guess)
        errors.append(J)

        grad = gradient(guess)
        if method=='conjugate':
            gamma = np.dot((grad - grad_prev), grad) / np.dot(grad_prev, grad_prev)
            step_direction = grad + gamma * step_direction_prev
        else:
            step_direction = grad # if not using conjugate
        
        learning_rate = minimize(fun=lambda x: costfunction(guess - x * step_direction), x0=learning_rate).x  # noqa: B023

        if mode == 'wholefield':
            guess = guess - grad * learning_rate
        elif mode == 'phaseonly':
            dPh = np.imag(grad * np.conjugate(guess))
            phase = np.angle(guess) - learning_rate * dPh
            guess = np.abs(guess) * np.exp(1j * phase)
            
    return guess, errors

def _nonlinear_reconstruction_polarization_zelfgemaakt(initial_guess, measurement, dpm, n_iter, method='conjugate', mode='wholefield', show=True):
    '''
    Reconstruct an incoming electric field on a Diffraction Phase Microscope, using backpropagation
    Two possible methods: steepest descent, or conjugate gradient
    Reconstructs the entire electric field
    TODO: add option for reconstructing only the phase
    In:
        initial_guess : Field
        measurement : intensity
        dpm : PolarizationDPM
    Out: 
        guess: Field
        errors: value of the loss function at each step
    '''
    ref_in = referencewavefront(dpm, polarized=True)
    ref_back = dpm.backward(dpm.forward(ref_in))
    ref_corr = ref_in.electric_field / ref_back.electric_field

    guess = jones_to_real(initial_guess)
    weights = np.ones_like(measurement)

    def costfunction(guess):
        guess = real_to_jones(guess)
        Eout = dpm.forward(hc.Wavefront(hc.Field(guess, dpm.pupil_grid), dpm.wavelength)).electric_field
        I = np.abs(Eout)**2
        J = weights * (measurement - I)**2
        return np.sum(J)

    def gradient(guess):
        guess = real_to_jones(guess)
        Eout = dpm.forward(hc.Wavefront(hc.Field(guess, dpm.pupil_grid), dpm.wavelength)).electric_field
        I = np.abs(Eout)**2
        dI = -2 * weights * (measurement - I) # Gradient of cost function
        dEout = 2 * dI * Eout # Gradient of output electric field
        dEin = dpm.backward(hc.Wavefront(dEout, dpm.wavelength)).electric_field # Gradient of input electric field
        return jones_to_real(dEin * ref_corr)

    errors = []
    learning_rate = 1
    gamma = 0

    grad_prev = gradient(guess) #grad
    step_direction_prev = grad_prev #grad
    
    for i in tqdm(range(1,n_iter+1)):
        J = costfunction(guess)
        errors.append(J)

        grad = gradient(guess)
        if method=='conjugate':
            gamma = np.dot((grad - grad_prev), grad) / np.dot(grad_prev, grad_prev)
            step_direction = grad + gamma * step_direction_prev
        else:
            step_direction = grad # if not using conjugate
        
        learning_rate = minimize(fun=lambda x: costfunction(guess - x * step_direction), x0=learning_rate).x  # noqa: B023

        if mode == 'wholefield':
            guess = guess - grad * learning_rate
        # elif mode == 'phaseonly':
        #     dPh = np.imag(grad * np.conjugate(guess))
        #     phase = np.angle(guess) - learning_rate * dPh
        #     guess = np.abs(guess) * np.exp(1j * phase)

    guess = hc.Field(real_to_jones(guess), dpm.pupil_grid)
    return guess, errors
