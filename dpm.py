#%%
from datetime import datetime

import hcipy as hc
import numpy as np

from diffractionphasemicroscope import *
from functions import *
from plotting_functions import *
from wavefront_reconstruction import *

gamma = 4
wavelength = 1e-6
grating_amplitude = 1 # hoogte pieken en dalen in interferogram
f = .05
extent_pupilgrid = 3000e-6
factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
factor_spatialfilter_diameter=.6
grating_period = 42e-6
polarized = False

dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                                    f, extent_pupilgrid, 
                                    gamma=gamma, 
                                    factor_period_pixelpitch=factor_period_pixelpitch,
                                    factor_spatialfilter_diameter=factor_spatialfilter_diameter,
                                    polarization=polarized, pinhole_location='side')

intensity = dpm.aperture
phase = dpm.aperture * 2
wf_in = hc.Wavefront(hc.Field(intensity * np.exp(1j*phase), dpm.pupil_grid), dpm.wavelength)
# imshow_amplitude_and_phase(wf_in, "wf_in")

wf_ref_in = referencewavefront(dpm, shape='circle')
wf_ref_out = dpm.forward(wf_ref_in)
wf_out = dpm.forward(wf_in)
wf_out_netjes = wf_out.intensity #- wf_ref_out.intensity

offset = (dpm.pupil_grid.delta*dpm.pupil_grid.dims)[0] / dpm.grating.period
phaseshift = 0
field = fourier_reconstruction(wf_out_netjes.shaped, dpm)
imshow_amplitude_and_phase(field)
#%%
wf_reconstructed_phaseshift = hc.Wavefront(hc.Field(field, dpm.pupil_grid), dpm.wavelength)

imshow_before_after(wf_in, wf_reconstructed_phaseshift, imshow_amplitude_and_phase, title="Fourier reconstruction", vmax=1, vmaxp=np.pi)
#%%
method = 'L-BFGS-B'
start_time = datetime.now()  # noqa: DTZ005
wf_reconstructed = nonlinear_reconstruction(wf_ref_in, wf_out.intensity, dpm, method=method)
end_time = datetime.now()  # noqa: DTZ005
print(f"Method {method} took {end_time-start_time} to complete")
imshow_before_after(wf_in, wf_reconstructed, imshow_amplitude_and_phase, vmaxp=np.pi, title="Nonlinear reconstruction")
