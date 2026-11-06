#%%
import hcipy as hc
import numpy as np
from plotting_functions import imshow_intensity_and_phase, imshow_jones_vector, imshow_stokes_vector
from diffractionphasemicroscope import make_dpm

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
#%%

def referencewavefront(dpm):
    # Make a flat wavefront
    wf_in_reference = hc.Wavefront(hc.Field(dpm.aperture, dpm.pupil_grid), dpm.wavelength)
    return wf_in_reference

def testwavefront(dpm, num_modes=7, a=.1): # was eerst 5 en .4
    # Image with different input phase
    input_phase = zernike_mode_field(dpm, num_modes, a)
    field = hc.Field(dpm.aperture * np.exp(1j * input_phase), dpm.pupil_grid)
    wf_in = hc.Wavefront(field, wavelength=dpm.wavelength)
    return wf_in

def zernike_mode_field(dpm, num_modes, a):
    # Image with different input phase
    zernike_basis = hc.make_zernike_basis(num_modes, D=(dpm.pupil_grid.delta * dpm.pupil_grid.dims)[0]*.8, grid=dpm.pupil_grid) # ModeBasis
    zernike_coefficients = np.ones(num_modes) * a
    phase = zernike_basis.transformation_matrix @ zernike_coefficients # type: ignore
    return phase.flatten()



