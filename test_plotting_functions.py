#%%
import hcipy as hc
import numpy as np

from diffractionphasemicroscope import make_dpm
from functions import img_to_arr, letterwavefront
from plotting_functions import *

gamma = 4
wavelength = 1e-6
grating_amplitude = 1 # hoogte pieken en dalen in interferogram
f = .05
extent_pupilgrid = 3000e-6 
factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
grating_period = 100e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

dpm_s = make_dpm(wavelength, grating_period, grating_amplitude, 
                f, extent_pupilgrid, 
                gamma=gamma, 
                factor_period_pixelpitch=factor_period_pixelpitch,
                factor_spatialfilter_diameter=0.6, polarization=False)

dpm_p = make_dpm(wavelength, grating_period, grating_amplitude, 
                f, extent_pupilgrid, 
                gamma=gamma, 
                factor_period_pixelpitch=factor_period_pixelpitch,
                factor_spatialfilter_diameter=0.6, polarization=True)

# Volledig gepolariseerd wavefront
wf_pol = letterwavefront(dpm_p)
field_pol = wf_pol.electric_field
arr_pol = np.asarray(field_pol.shaped)

# Ongepolariseerd wavefront
wf_scalar = letterwavefront(dpm_s)
field_scalar = wf_scalar.electric_field
arr_scalar = np.asarray(field_scalar.shaped)

# Partially polarized wavefront
path = "letters/"
Rx = img_to_arr(path+'Rx-groot.png', dpm_p.pupil_grid.dims)
Ry = img_to_arr(path+'Ry-groot.png', dpm_p.pupil_grid.dims)
Ix = img_to_arr(path+'Ix-groot.png', dpm_p.pupil_grid.dims)
Iy = img_to_arr(path+'Iy-groot.png', dpm_p.pupil_grid.dims)
wf_parpol = hc.Wavefront(hc.Field(dpm_p.aperture, dpm_p.pupil_grid), dpm_p.wavelength, input_stokes_vector=[Rx, Ix, Ry, Iy])
field_parpol = wf_parpol.electric_field
arr_parpol = np.asarray(field_parpol.shaped)

def test_deduce_polarization_from_array():
    assert deduce_polarization_from_array(field_scalar) == (False, False, False)
    assert deduce_polarization_from_array(field_scalar.shaped) == (False, False, True)
    assert deduce_polarization_from_array(arr_scalar) == (False, False, True)

    assert deduce_polarization_from_array(field_pol) == (True, False, False)
    assert deduce_polarization_from_array(field_pol.shaped) == (True, False, True)
    assert deduce_polarization_from_array(arr_pol) == (True, False, True)

    assert deduce_polarization_from_array(field_parpol) == (True, True, False)
    assert deduce_polarization_from_array(field_parpol.shaped) == (True, True, True)
    assert deduce_polarization_from_array(arr_parpol) == (True, True, True)


def test_imshow_stokes_vector():
    imshow_stokes_vector(wf_scalar, "Scalar Wavefront") # runs
    imshow_stokes_vector(wf_pol, "Fully polarized Wavefront") # runs
    imshow_stokes_vector(wf_parpol, "Partially polarized Wavefront") # runs
    for item in [field_scalar, field_pol, field_parpol, arr_scalar, arr_pol, arr_parpol]:
        try:
            imshow_stokes_vector(item) # TypeError: Input must be a Wavefront, not OldStyleField
        except TypeError:
            pass
        else:
            raise Exception ("Hé die hoorde niet goed te gaan")


def test_imshow_jones_vector():
    # Test imshow_jones_vector_field():
    imshow_jones_vector(wf_pol, "Fully polarized Wavefront") # runs
    for item in [wf_scalar, wf_parpol]:
        try:
            imshow_jones_vector(item) # TypeError: Input must be a Wavefront, not OldStyleField
        except TypeError:
            pass
        else:
            raise Exception ("Hé die hoorde niet goed te gaan")

    imshow_jones_vector(field_pol, "Fully polarized Field") # runs
    for item in [field_scalar, field_scalar.shaped, field_parpol, field_parpol.shaped]:
        try:
            imshow_jones_vector(item) # TypeError: Input Field must be fully polarized
        except TypeError:
            pass
        else:
            raise Exception ("Hé die hoorde niet goed te gaan")
    
    try:
        imshow_jones_vector(field_pol.shaped) # TypeError: Input Field should not be shaped
    except NotImplementedError:
        pass
    else:
        raise Exception ("Ik dacht dat een shaped veld niet zou moeten werken")

    # Test imshow_jones_vector_ndarray():
    imshow_jones_vector(arr_pol, "Fully polarized ndarray") # runs
    for item in [arr_scalar, arr_parpol]:
        try:
            imshow_jones_vector(item) # TypeError: Input Field must be fully polarized
        except TypeError:
            pass
        else:
            raise Exception ("Hé die hoorde niet goed te gaan")
    

def test_imshow_real_imaginary():
    # Test imshow_real_imaginary_field():
    imshow_real_imaginary(wf_scalar, "Scalar Wavefront") # runs
    imshow_real_imaginary(field_scalar, "Scalar Field") # runs
    
    imshow_real_imaginary(wf_pol, "Fully polarized Wavefront") # calls imshow_jones_vector()
    imshow_real_imaginary(field_pol, "Fully polarized Field") # calls imshow_jones_vector()

    for item in [wf_parpol, field_parpol, field_parpol.shaped]:
        try:
            imshow_real_imaginary(item) # TypeError: Input Field must be unpolarized
        except TypeError:
            pass
        else:
            raise Exception ("Hé die hoorde niet goed te gaan")   
    for item in [field_scalar.shaped, field_pol.shaped]:
        try:
            imshow_real_imaginary(item) # TypeError: Input Field should not be shaped
        except NotImplementedError:
            pass
        else:
            raise Exception ("Ik dacht dat een shaped veld niet zou moeten werken")

    # Test imshow_real_imaginary_ndarray():
    imshow_real_imaginary(arr_scalar, "Scalar ndarray") # runs
    imshow_real_imaginary(arr_pol, "Fully polarized ndarray") # calls imshow_jones_vector()
    for item in [arr_parpol]:
        try:
            imshow_real_imaginary(item) # TypeError: Input Field must be unpolarized
        except TypeError:
            pass
        else:
            raise Exception ("Hé die hoorde niet goed te gaan")    


def test_imshow_amplitude_and_phase():
    # Test imshow_amplitude_and_phase_wavefront():
    imshow_amplitude_and_phase(wf_scalar, "Scalar Wavefront") # runs
    imshow_amplitude_and_phase(wf_pol, "Fully polarized Wavefront") # runs
    imshow_amplitude_and_phase(wf_parpol, "Partially polarized Wavefront") # runs maar geen idee of het klopt

    # Test imshow_amplitude_and_phase_field()
    imshow_amplitude_and_phase(field_scalar, "Scalar Field") # runs
    imshow_amplitude_and_phase(field_pol, "Fully polarized Field")
    for item in [field_parpol, field_parpol.shaped]:
        try:
            imshow_amplitude_and_phase(item) # NotImplementedError: Deze werkt vooralsnog alleen voor niet-gepolariseerde velden
        except NotImplementedError:
            pass
        else:
            raise Exception ("Hé die hoorde niet goed te gaan")
    
    for item in [field_scalar.shaped, field_pol.shaped]:
        try:
            imshow_amplitude_and_phase(item) # TypeError: Input Field should not be shaped
        except NotImplementedError:
            pass
        else:
            raise Exception ("Ik dacht dat een shaped veld niet zou moeten werken")

    # Test imshow_amplitude_and_phase_ndarray()
    imshow_amplitude_and_phase(arr_scalar, "Scalar ndarray") # runs
    for item in [arr_pol, arr_parpol]:
        try:
            imshow_amplitude_and_phase(item) # NotImplementedError: Deze werkt vooralsnog alleen voor niet-gepolariseerde velden
        except NotImplementedError:
            pass
        else:
            raise Exception ("Hé die hoorde niet goed te gaan")


def test_imshow_before_after():
    fun = imshow_stokes_vector
    for wf in [wf_scalar, wf_pol, wf_parpol]:
        imshow_before_after(wf, wf, fun, vmin=0.1, vmax=1.2, vmaxp=np.pi)
    fun = imshow_real_imaginary
    for wf in [wf_scalar, wf_pol]:
        imshow_before_after(wf, wf, fun, vmin=0.1, vmax=1.2, vmaxp=np.pi)
    fun = imshow_amplitude_and_phase
    for wf in [wf_scalar, wf_pol, wf_parpol]:
        imshow_before_after(wf, wf, fun, vmin=0.1, vmax=1.2, vmaxp=np.pi)

    fun = imshow_real_imaginary
    for wf in [field_scalar, field_pol]:
        imshow_before_after(wf, wf, fun, vmin=0.1, vmax=1.2, vmaxp=np.pi)
    fun = imshow_amplitude_and_phase
    for wf in [field_scalar, field_pol]:
        imshow_before_after(wf, wf, fun, vmin=0.1, vmax=1.2, vmaxp=np.pi)

    fun = imshow_real_imaginary
    for wf in [arr_scalar, arr_pol]:
        imshow_before_after(wf, wf, fun, vmin=0.1, vmax=1.2, vmaxp=np.pi)
    fun = imshow_amplitude_and_phase
    for wf in [arr_scalar]:
        imshow_before_after(wf, wf, fun, vmin=0.1, vmax=1.2, vmaxp=np.pi)

if __name__ == "__main__":
    test_imshow_stokes_vector()
    test_imshow_jones_vector()
    test_imshow_real_imaginary()
    test_imshow_amplitude_and_phase()
    test_deduce_polarization_from_array()
    test_imshow_before_after()
