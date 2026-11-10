#%%
import hcipy as hc
import numpy as np

from diffractionphasemicroscope import *
from functions import *
from plotting_functions import *
from wavefront_reconstruction import *

polarized = True
gamma = 4
wavelength = 1e-6
grating_amplitude = 1 # hoogte pieken en dalen in interferogram
f = .05
extent_pupilgrid = 3000e-6
factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
factor_spatialfilter_diameter=.6
grating_period = 31e-6

dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                                    f, extent_pupilgrid, 
                                    gamma=gamma, 
                                    factor_period_pixelpitch=factor_period_pixelpitch,
                                    factor_spatialfilter_diameter=factor_spatialfilter_diameter,
                                    polarization=polarized)

type = 'APh'
wf_in = letterwavefront(dpm, polarized=polarized, type=type)

def fourier_reconstruction_with_phase_correction(dpm, polarized, phaseshift=0.9):
    wf_ref_in = referencewavefront(dpm, polarized=polarized, shape='rectangle')
    wf_ref_out = dpm.forward(wf_ref_in)
    wf_out = dpm.forward(wf_in)
    wf_out_netjes = wf_out.intensity - wf_ref_out.intensity

    offset = (dpm.pupil_grid.delta*dpm.pupil_grid.dims)[0] / dpm.grating.period

    wf_reconstructed = fourier_reconstruction_polarization(np.asarray(wf_out_netjes.shaped), 
                                        offset*factor_spatialfilter_diameter, offset, show=False)
    wf_ref_reconstructed = fourier_reconstruction_polarization(np.asarray(wf_ref_out.intensity.shaped), 
                                        offset*factor_spatialfilter_diameter, offset, show=False)

    phasediff = wrap_phase(np.angle(wf_reconstructed) - np.angle(wf_ref_reconstructed))
    wf_reconstructed_phaseshift = hc.Wavefront(hc.Field(np.abs(wf_reconstructed) * np.exp(1j*(phasediff+phaseshift)), dpm.pupil_grid), dpm.wavelength)

    imshow_amplitude_and_phase(wf_in, title="wf_in", vmaxp=np.pi)#, filename="20261110_wf_in_scalar_APh.png")
    # imshow_amplitude_and_phase(wf_reconstructed, title=f"Reconstructed wavefront using Fourier transform\ngrating_period={grating_period:.6f}", filename=f"images/{today()}_fourier_reconstruction_polarization_uncorrected.png")
    # imshow_amplitude_and_phase(wf_ref_reconstructed, title="Reconstructed reference wavefront", filename=f"images/{today()}_fourier_reconstruction_polarization_correction.png")
    imshow_amplitude_and_phase(wf_reconstructed_phaseshift, vmaxp=np.pi, title=f"Reconstructed wavefront with phase shifted by {phaseshift}", filename=f"images/{today()}_fourier_reconstruction_polarization_corrected.png")

fourier_reconstruction_with_phase_correction(dpm, True)