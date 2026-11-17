import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

from functions import (
    complex_to_real,
    jones_to_real,
    real_to_complex,
    real_to_jones,
    referencewavefront,
    wrap_phase,
)


def fourier_reconstruction(interferogram, diameter, offset, polarization=False, show=False):
    '''
    In:
        interferogram  --  Field or numpy array
        diameter  --  integer, size of the sidelobe
        offset  --  integer, distance from the center to the sidelobe
    '''
    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(interferogram)))
    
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
        # Show what's happening
        plt.imshow(np.log10(np.abs(F)))
        plt.title("log10(fft(interferogram))")
        plt.show()
        uitgeknipt = np.abs(F_sideband_y)
        if polarization:
            uitgeknipt += np.abs(F_sideband_x)
        ncols = 1
        _fig, ax = plt.subplots(ncols=ncols, layout='compressed',figsize=(3*ncols,3))
        ax.imshow(np.log10(uitgeknipt))
        plt.show()

    if polarization:
        return np.array([field_x, field_y])
    return field_y

def fourier_reconstruction_with_phase_correction(interferogram, reference, diameter, offset, polarized, phaseshift=0, show=False):
    '''
    In: 
        interferogram -- science image (Field or ndarray)
        reference -- interferogram from a flat wavefront (Field or ndarray)
    '''
    reconstructed = fourier_reconstruction(np.asarray(interferogram), 
                                        diameter, offset, 
                                        polarization=polarized, show=False)
    ref_reconstructed = fourier_reconstruction(np.asarray(reference), 
                                        diameter, offset, 
                                        polarization=polarized, show=False)
    phasediff = wrap_phase(np.angle(reconstructed) - np.angle(ref_reconstructed))
    return np.abs(reconstructed) * np.exp(1j*(phasediff+phaseshift))


def _fourier_reconstruction_scalar(interferogram, diameter, offset, show=False):
    '''
    In:
        interferogram  --  Field or numpy array
        diameter  --  integer, size of the sidelobe
        offset  --  integer, distance from the center to the sidelobe
    '''
    return fourier_reconstruction(interferogram, diameter, offset, polarization=False, show=show)
    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(interferogram)))
    mask = np.asarray(hc.evaluate_supersampled(hc.make_circular_aperture(diameter, [0, offset]),
                                               grid=hc.make_uniform_grid(F.shape, F.shape[0]), 
                                               oversampling=2).shaped) # type: ignore
    F_sideband = F*mask
    F_centered = np.roll(F_sideband,shift=(-offset,0),axis=(0,1))

    if show:
        # Show what's happening
        plt.imshow(np.log10(np.abs(F)))
        plt.title("log10(fft(interferogram))")
        plt.show()
        ncols = 2
        _fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(3*ncols,3))
        axes[0].set_title('Not centered')
        axes[0].imshow(np.log10(np.abs(F_sideband)))
        axes[1].set_title('Centered')
        axes[1].imshow(np.log10(np.abs(F_centered)))
        plt.show()

    field = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F_centered)))
    return np.rot90(field,2).flatten()

def _fourier_reconstruction_polarization(interferogram, diameter, offset, show=False):
    '''
    Nog niet correct, vermengt de x- en y-componenten van het inkomende veld
    In:
        interferogram  --  Field or numpy array
        diameter  --  integer, size of the sidelobe
        offset  --  integer, distance from the center to the sidelobe
    '''
    return fourier_reconstruction(interferogram, diameter, offset, polarization=False, show=show)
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

    if show:
        # # Show what's happening
        plt.imshow(np.log10(np.abs(F)))
        plt.title("log10(fft(interferogram))")
        plt.show()
        ncols = 3
        _fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(3*ncols,3))
        axes[0].set_title('x')
        axes[0].imshow(np.log10(np.abs(F_sideband_x)))
        axes[1].set_title('y')
        axes[1].imshow(np.log10(np.abs(F_sideband_y)))
        axes[2].imshow(np.log10(np.abs(F_centered_y)))
        plt.show()
    
    field_x = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F_centered_x)))
    field_y = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F_centered_y)))
    field_x = np.rot90(field_x,2).flatten()
    field_y = np.rot90(field_y,2).flatten()
    return np.array([field_x, field_y])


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

def _nonlinear_reconstruction_scalar(initial_guess, measurement, dpm, method='Newton-CG', mode='wholefield', show=True, maxiter=None):
    '''
    Reconstruct an incoming electric field on a Diffraction Phase Microscope, using backpropagation
    Uses scipy for minimizing the cost function
    Reconstructs the entire electric field
    In:
        initial_guess : Field
        measurement : intensity
        dpm : ScalarDPM
        method: Newton-CG seems the best, CG also works, L-BFGS-B is faster but less accurate
    Out: 
        guess: Field
        errors: value of the loss function at each step
    TODO: add option for reconstructing only the phase
    '''
    ref_in = referencewavefront(dpm)
    ref_back = dpm.backward(dpm.forward(ref_in))
    ref_corr = ref_in.electric_field / ref_back.electric_field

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
        return complex_to_real(dEin * ref_corr)
        
    result = minimize(costfunction, x0=initial_guess, method=method, jac=gradient, 
        options={'maxiter':maxiter})
    print(result)
    return hc.Field(real_to_complex(result.x), dpm.pupil_grid)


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

def _nonlinear_reconstruction_polarization(initial_guess, measurement, dpm, method='Newton-CG', mode='wholefield', show=True, maxiter=None):
    '''
    Reconstruct an incoming electric field on a Diffraction Phase Microscope, using backpropagation
    Uses scipy for minimizing the cost function
    Reconstructs the entire electric field
    In:
        initial_guess : Field
        measurement : intensity
        dpm : PolarizationDPM
        method: Newton-CG seems the best, CG also works, L-BFGS-B is faster but less accurate
    Out: 
        guess: Field
        errors: value of the loss function at each step
    TODO: add option for reconstructing only the phase
    '''
    initial_guess = jones_to_real(initial_guess)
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
        return jones_to_real(dEin)

    result = minimize(costfunction, x0=initial_guess, method=method, jac=gradient, 
                        options={'maxiter':maxiter}
                        )
    print(result)
    return hc.Field(real_to_jones(result.x), dpm.pupil_grid)

def nonlinear_reconstruction_zelfgemaakt(initial_guess, measurement, dpm, n_iter, method='conjugate', mode='wholefield', show=True):
    if dpm.__class__.__name__ == "PolarizationDPM":
        return _nonlinear_reconstruction_polarization_zelfgemaakt(initial_guess, measurement, dpm, n_iter, method, mode)
    if dpm.__class__.__name__ == "ScalarDPM":
        return _nonlinear_reconstruction_scalar_zelfgemaakt(initial_guess, measurement, dpm, n_iter, method, mode)

    
def nonlinear_reconstruction(initial_guess, measurement, dpm, method='Newton-CG', mode='wholefield', show=True, maxiter=None):
    if dpm.__class__.__name__ == "PolarizationDPM":
        return _nonlinear_reconstruction_polarization(initial_guess, measurement, dpm, method, mode, show, maxiter)
    if dpm.__class__.__name__ == "ScalarDPM":
        return _nonlinear_reconstruction_scalar(initial_guess, measurement, dpm, method, mode, show, maxiter)