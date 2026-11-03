import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

from plotting_functions import imshow_intensity_and_phase, get_suptitle_filename
from diffractionphasemicroscope import scan_dpm, make_dpm



# %% # Phase reconstruction with Fourier transform

def phase_reconstruction_fourier_fringe_analysis(interferogram, diameter, offset):
    '''
    In:
        interferogram  --  Field or numpy array
        diameter  --  integer, size of the sidelobe
        offset  --  integer, distance from the center to the sidelobe
    '''

    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(interferogram)))
    mask = np.asarray(hc.evaluate_supersampled(hc.make_circular_aperture(diameter, [0, offset]),
                                               grid=hc.make_uniform_grid(F.shape, F.shape[0]), 
                                               oversampling=2).shaped)
    F_sideband = F*mask
    F_centered = np.roll(F_sideband,shift=(-offset,0),axis=(0,1))

    plt.imshow(np.log10(np.abs(F)))
    plt.title("log10(fft(interferogram))")
    plt.show()
    # Show what's happening
    # ncols = 2
    # fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(3*ncols,3))
    # axes[0].set_title('Not centered')
    # axes[0].imshow(np.log10(np.abs(F_sideband)))
    # axes[1].set_title('Centered')
    # axes[1].imshow(np.log10(np.abs(F_centered)))
    # plt.show()

    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F_centered)))


# gamma = 4
# wavelength = 1e-6
# grating_amplitude = 1 # hoogte pieken en dalen in interferogram
# f = .05
# extent_pupilgrid = 3000e-6 
# factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
# grating_period = 42e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

# dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      gamma=gamma, 
#                                      factor_period_pixelpitch=factor_period_pixelpitch,
#                                      factor_spatialfilter_diameter=0.6)

# imshow_intensity_and_phase(testwavefront(dpm))
# scan(dpm)

# wf_out_reference = dpm.forward(referencewavefront(dpm))
# wf_out = dpm.forward(testwavefront(dpm))
# wf_out_netjes = wf_out.intensity - wf_out_reference.intensity

# offset = (dpm.pupil_grid.delta*dpm.pupil_grid.dims)[0] / dpm.grating.period
# werkt = phase_reconstruction_fourier_fringe_analysis(np.asarray(wf_out_netjes.shaped), offset*dpm.factor_spatialfilter_diameter, offset)

# imshow_intensity_and_phase(werkt, title="Reconstructed wavefront using Fourier transform")



