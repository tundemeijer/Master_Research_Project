#%%
import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

from diffractionphasemicroscope import scan_dpm, make_dpm
from functions import (
    complex_to_real,
    real_to_complex,
    referencewavefront,
    testwavefront,
    zernike_mode_field,
)
from plotting_functions import get_suptitle_filename, imshow_intensity_and_phase, imshow_stokes_vector, imshow_waveplate_effect, imshow_jones_vector, imshow_real_imaginary
from wavefront_reconstruction import (
    wavefront_reconstruction_scalar,
    phase_reconstruction_fourier_scalar
)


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

Rx = zernike_mode_field(dpm, 7, .1)
Ry = zernike_mode_field(dpm, 5, .2)
Ix = zernike_mode_field(dpm, 3, .3)
Iy = zernike_mode_field(dpm, 9, .1)
wf_in = hc.Wavefront(hc.Field([Rx+1j*Ix, Ry+1j*Iy], dpm.pupil_grid), dpm.wavelength)
imshow_jones_vector(wf_in, vmin=-0.5, vmax=1.6, title="wf_in")
wf_out = dpm.forward(wf_in)

wf_back = dpm.backward(wf_out)
imshow_jones_vector(wf_back, vmin=-0.5/2, vmax=1.6/2, title="wf_back")

#%%
imshow_intensity_and_phase(wf_in)
imshow_intensity_and_phase(wf_back)