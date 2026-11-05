#%%
import hcipy as hc
import numpy as np


def complex_to_real(field):
    '''
    Takes a complex ndarray of size N, and returns a real ndarray of size 2N
    (all the real values first, then all the imaginary values)
    Reverse of real_to_complex
    '''
    return np.concatenate((np.real(field), np.imag(field)))

def real_to_complex(arr):
    '''
    Takes a real ndarray of size 2N, and returns a complex ndarray of size N
    The first half of arr is used for the real values, the second half for the imaginary values
    Reverse of complex_to_real
    '''
    real = arr[:len(arr)//2]
    imag = arr[len(arr)//2:]
    return real + 1j * imag


def test1():
    '''
    An array sent through complex_to_real() and then through 
    real_to_complex() should come back unchanged
    '''
    arr_in = np.linspace(1, 8, 10)
    arr_out = real_to_complex(complex_to_real(arr_in))
    return sum(arr_in != arr_out) == 0

def test2():
    '''
    If complex_to_real() is given an already real array, 
    the second half should all be zeros
    '''
    arr_in = np.linspace(1, 8, 10)
    arr_out = complex_to_real(arr_in)
    return sum(np.abs(arr_out[len(arr_out)//2:])) == 0


#%%

def referencewavefront(dpm):
    # Make reference image
    wf_in_reference = hc.Wavefront(hc.Field(dpm.aperture, dpm.pupil_grid), dpm.wavelength)
    return wf_in_reference

def testwavefront(dpm, num_modes=7, a=.1): # was eerst 5 en .4
    # Image with different input phase
    zernike_basis = hc.make_zernike_basis(num_modes, D=(dpm.pupil_grid.delta * dpm.pupil_grid.dims)[0]*.8, grid=dpm.pupil_grid) # ModeBasis
    zernike_coefficients = np.ones(num_modes) * a
    phase = zernike_basis.transformation_matrix @ zernike_coefficients # type: ignore
    input_phase = hc.Field(phase.flatten(), dpm.pupil_grid)

    wf_in = hc.Wavefront(dpm.aperture * np.exp(1j * input_phase), wavelength=dpm.wavelength) # type: ignore
    #wf_in = hc.Wavefront(dpm.aperture * np.abs(np.sqrt(input_phase+.6)), wavelength=dpm.wavelength)
    return wf_in