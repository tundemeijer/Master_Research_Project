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
    jones_to_real,
    real_to_jones,
    referencewavefront,
    testwavefront,
    zernike_mode_field,
    img_to_arr,
    letterwavefront
)
from plotting_functions import get_suptitle_filename, imshow_intensity_and_phase, imshow_stokes_vector, imshow_waveplate_effect, imshow_jones_vector, imshow_real_imaginary
from wavefront_reconstruction import (
    wavefront_reconstruction_scalar,
    phase_reconstruction_fourier_scalar,
    phase_reconstruction_fourier_polarization
)

gamma = 4
wavelength = 1e-6
grating_amplitude = 1 # hoogte pieken en dalen in interferogram
f = .05
extent_pupilgrid = 3000e-6 
factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
grating_period = 50e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                f, extent_pupilgrid, 
                gamma=gamma, 
                factor_period_pixelpitch=factor_period_pixelpitch,
                factor_spatialfilter_diameter=0.6)



def wavefront_reconstruction_polarization(initial_guess, measurement, dpm, method='Newton-CG', mode='wholefield', show=True):
    '''
    Reconstruct an incoming electric field on a Diffraction Phase Microscope, using backpropagation
    Uses scipy for minimizing the cost function
    Reconstructs the entire electric field
    TODO: add option for reconstructing only the phase
    In:
        initial_guess : Field
        measurement : intensity
        dpm : ScalarDPM
        method: Newton-CG seems the best, CG also works, L-BFGS-B is faster but less accurate
    Out: 
        guess: Field
        errors: value of the loss function at each step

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
                        options={'maxiter':10}
                        )
    print(result)
    return hc.Field(real_to_jones(result.x), dpm.pupil_grid)

wf_in = letterwavefront(dpm)
imshow_jones_vector(wf_in, title="wf_in")
wf_out = dpm.forward(wf_in)
imshow_jones_vector(wf_out)
wf_back = dpm.backward(wf_in)
imshow_jones_vector(wf_back)

measurement = wf_out.intensity

#%%
guess = referencewavefront(dpm, polarized=True).electric_field
reconstruction = wavefront_reconstruction_polarization(guess, measurement, dpm, method='L-BFGS-B')
imshow_jones_vector(reconstruction, title="reconstruction")

#%%
offset = (dpm.pupil_grid.delta*dpm.pupil_grid.dims)[0] / dpm.grating_L.period
four = phase_reconstruction_fourier_polarization(measurement.shaped, .6*offset, offset)
x, y = four
x = x.flatten()
y = y.flatten()
field = hc.Field([x,y], dpm.pupil_grid)
wf = hc.Wavefront(field, dpm.wavelength)
#%%
imshow_jones_vector(wf)
imshow_stokes_vector(wf)
#%%
def test(angle):
    qwp = hc.QuarterWavePlate(angle).forward(wf)
    #imshow_jones_vector(qwp, title=angle)
    imshow_stokes_vector(qwp, title=angle)

for angle in [0, np.pi*.25, np.pi*.5, np.pi*.75, np.pi*1,
np.pi*1.25, np.pi*1.5, np.pi*1.75, np.pi*2]:
    test(angle)


# %%
