#%%
import numpy as np

from functions import *
from plotting_functions import (
    imshow_amplitude_and_phase,
    imshow_jones_vector,
    imshow_real_imaginary,
)


def test_complex_to_real():
    '''
    An array sent through complex_to_real() and then through 
    real_to_complex() should come back unchanged
    '''
    arr_in = np.linspace(1, 8, 10)
    arr_out = real_to_complex(complex_to_real(arr_in))
    assert sum(arr_in != arr_out) == 0

    '''
    If complex_to_real() is given an already real array, 
    the second half should all be zeros
    '''
    arr_in = np.linspace(1, 8, 10)
    arr_out = complex_to_real(arr_in)
    assert sum(np.abs(arr_out[len(arr_out)//2:])) == 0

    '''
    Multiplication should be done in the complex form, not while stored as real values
    '''
    arr1R = np.linspace(1,8,10)
    arr2R = np.linspace(2,7,10)
    arr1C = real_to_complex(arr1R)
    arr2C = real_to_complex(arr2R)
    assert sum(np.abs(arr1C*arr2C - real_to_complex(arr1R*arr2R))) != 0
    assert sum(np.abs(arr1R*arr2R - complex_to_real(arr1C*arr2C))) != 0

    '''
    Addition should be the same wether done in the complex form, or while stored as real values
    '''
    arr1R = np.linspace(1,8,10)
    arr2R = np.linspace(2,7,10)
    arr1C = real_to_complex(arr1R)
    arr2C = real_to_complex(arr2R)
    assert sum(np.abs(arr1C+arr2C - real_to_complex(arr1R+arr2R))) == 0
    assert sum(np.abs(arr1R+arr2R - complex_to_real(arr1C+arr2C))) == 0


def test_jones_to_real():
    '''
    An array sent through jones_to_real() and then through 
    real_to_jones() should come back unchanged
    TODO: This shouldn't be dependent on the existence of a dpm object
    '''
    Rx = zernike_mode_field(dpm, 7, .1)
    Ry = zernike_mode_field(dpm, 5, .2)
    Ix = zernike_mode_field(dpm, 3, .3)
    Iy = zernike_mode_field(dpm, 9, .1)
    arr_in = np.array([Rx+1j*Ix, Ry+1j*Iy])
    arr_out = real_to_jones(jones_to_real(arr_in))
    assert np.sum(arr_in != arr_out) == 0


if __name__ == '__main__':
    from diffractionphasemicroscope import make_dpm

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

def test_letterwavefront():
    from diffractionphasemicroscope import make_dpm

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
                    factor_spatialfilter_diameter=0.6, polarization=False)
    
    wf = letterwavefront(dpm, type="APh")
    imshow_amplitude_and_phase(wf)
    imshow_real_imaginary(wf)

    dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                    f, extent_pupilgrid, 
                    gamma=gamma, 
                    factor_period_pixelpitch=factor_period_pixelpitch,
                    factor_spatialfilter_diameter=0.6, polarization=True)

    wf = letterwavefront(dpm, type="APh")
    imshow_amplitude_and_phase(wf)
    imshow_jones_vector(wf)

    wf = letterwavefront(dpm, type="RI")
    imshow_amplitude_and_phase(wf)
    imshow_jones_vector(wf)


if __name__ == '__main__':
    test_complex_to_real()
    test_jones_to_real()
    test_letterwavefront()
