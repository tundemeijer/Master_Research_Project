#%%
import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

from diffractionphasemicroscope import make_dpm, scan_dpm
from functions import real_to_complex, complex_to_real
from plotting_functions import get_suptitle_filename, imshow_intensity_and_phase


def referencewavefront(dpm):
    # Make reference image
    wf_in_reference = hc.Wavefront(hc.Field(dpm.aperture, dpm.pupil_grid), dpm.wavelength)
    return wf_in_reference

def testwavefront(dpm, num_modes=7, a=.1): # was eerst 5 en .4
    # Image with different input phase
    zernike_basis = hc.make_zernike_basis(num_modes, D=(dpm.pupil_grid.delta * dpm.pupil_grid.dims)[0]*.8, grid=dpm.pupil_grid) # ModeBasis
    zernike_coefficients = np.ones(num_modes) * a
    phase = zernike_basis.transformation_matrix @ zernike_coefficients # ndarray
    input_phase = hc.Field(phase.flatten(), dpm.pupil_grid)

    wf_in = hc.Wavefront(dpm.aperture * np.exp(1j * input_phase), wavelength=dpm.wavelength)
    #wf_in = hc.Wavefront(dpm.aperture * np.abs(np.sqrt(input_phase+.6)), wavelength=dpm.wavelength)
    return wf_in

gamma = 4
wavelength = 1e-6
grating_amplitude = 1 # hoogte pieken en dalen in interferogram
f = .05
extent_pupilgrid = 3000e-6 
factor_period_pixelpitch = 21.4 #5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
grating_period = 42e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                                     f, extent_pupilgrid, 
                                     gamma=gamma, 
                                     factor_period_pixelpitch=factor_period_pixelpitch,
                                     factor_spatialfilter_diameter=0.6)

# %% # Phase reconstruction with back propagation

def phase_reconstruction_nonlinear(initial_guess, measurement, dpm, n_iter, show=True):
    ''' 
    In:
        initial_guess : OldStyleField
        measurement : 
        dpm : DiffractionPhaseMicroscope
    Out: 
        guess: Field
    '''
    guess = initial_guess
    weights = np.ones_like(measurement)
    
    # Cost function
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
        return dEin
    
    suptitle, filename = get_suptitle_filename(dpm)

    errors = []

    learning_rate = 1
    
    for i in tqdm(range(1,N+1)):
        Eout = dpm.forward(hc.Wavefront(guess, dpm.wavelength)).electric_field
        I = np.abs(Eout)**2 

        J = costfunction(guess)
        errors.append(J)
        if J < 1e-3:
            return guess, errors

        grad = gradient(guess)

        learning_rate_test = minimize(fun=lambda x: costfunction(guess - x * grad), x0=learning_rate)
        print(learning_rate_test)
        learning_rate = learning_rate_test.x

        guess = guess - grad * learning_rate
        # imshow_intensity_and_phase(guess, title=f'Reconstructed wavefront (guess {i})', 
        #                            vmaxp=None)
        # diff = guess - true_wf_in.electric_field 
        # imshow_intensity_and_phase(diff, title=f"Remaining difference between input wavefront and reconstructed wavefront (guess {i})",
        #                           vmaxp=None)
        
        # if i==N or (i%10 == 0):
        #     imshow_intensity_and_phase(guess, title=f'Reconstructed wavefront (guess {i})', filename=f"images/nonlinear_guess{i}_"+filename+".png",
        #                                show=show, vmaxp=None)
        #     imshow_intensity_and_phase(diff, title=f"Remaining difference between input wavefront and reconstructed wavefront (guess {i})", filename=f"images/nonlinear_difference_guess{i}_"+filename+".png",
        #                                vmaxp=None, show=show)


        # Phase gradient only
        # da = dEin
        # dPh = np.imag(da * np.conjugate(guess))
        # phase = np.angle(guess) - learning_rate * dPh
        # guess = np.abs(guess) * np.exp(1j * phase)
        # imshow_intensity_and_phase(guess, title=f'Reconstructed wavefront (guess {i})', 
        #                                 vmaxp=None)


    return guess, errors


wf_in = testwavefront(dpm)
wf_out = dpm.forward(testwavefront(dpm))

#guess = referencewavefront(dpm).electric_field
#result, errors = phase_reconstruction_nonlinear(guess, wf_out.intensity, dpm, n_iter=5, show=True)
#imshow_intensity_and_phase(result)



#%%


def phase_reconstruction_scipy(initial_guess, measurement, dpm, show=True):

    weights = np.ones_like(measurement)

    # Cost function
    def costfunction(guess):
        #print('costfunction', guess.__class__.__name__)
        guess = real_to_complex(guess)
        Eout = dpm.forward(hc.Wavefront(hc.Field(guess, dpm.pupil_grid), dpm.wavelength)).electric_field
        I = np.abs(Eout)**2
        J = weights * (measurement - I)**2
        return np.sum(J)

    def gradient(guess):
        #print('gradient', guess.__class__.__name__)
        guess = real_to_complex(guess)
        Eout = dpm.forward(hc.Wavefront(hc.Field(guess, dpm.pupil_grid), dpm.wavelength)).electric_field
        I = np.abs(Eout)**2
        dI = -2 * weights * (measurement - I) # Gradient of cost function
        dEout = 2 * dI * Eout # Gradient of output electric field
        dEin = dpm.backward(hc.Wavefront(dEout, dpm.wavelength)).electric_field # Gradient of input electric field
        
        return complex_to_real(dEin)
    #print(costfunction(guess))
    #print(imshow_intensity_and_phase(guess))
    test = minimize(costfunction, x0=initial_guess, method='L-BFGS-B', jac=gradient, options = {'maxiter':50})
    return test

# CG -- casting complex
# BFGS -- TiB array
# Newton-CG -- casting complex
# L-BFGS-B -- casting complex, maar komt wel verder dan de eerdere, forceert float64
# TNC -- heeft geen maxiter, casting complex
# SLSQP
# dogleg
# trust-ncg
# trust-krylov
# trust-exact
# trust-constr

guess = referencewavefront(dpm).electric_field
guess = complex_to_real(guess)

result = phase_reconstruction_scipy(guess, wf_out.intensity, dpm, show=True)
print(result)
#%%
reconstructed = hc.Field(real_to_complex(result.x), dpm.pupil_grid)
imshow_intensity_and_phase(reconstructed)

#%%
# Testen met een bekende functie
def func(x):
    return (x-2)**2

def grad(x):
    return 2*(x-2)

test = minimize(func, x0=100, method='cg', jac=grad, options = {'maxiter':10})
print(test)


#%%
wf_out = dpm.forward(testwavefront(dpm))
guess = referencewavefront(dpm).electric_field

#imshow_intensity_and_phase(wf_in.electric_field - guess, title="wf_in - first_guess")

N=2
result, errors = phase_reconstruction_nonlinear(guess, wf_out.intensity, dpm, N, show=True)

imshow_intensity_and_phase(result, title=f'Reconstructed wavefront (guess {N})')

plt.plot(np.log10(errors))
plt.title("Loss function(reconstruction, actual wavefront)")
#plt.savefig("images/errors_guess=correcteinput.png")
plt.ylabel("weights * (d - I)**2")
plt.xlabel("Iterations")
plt.show()
plt.close()



# %% # Parameter scan voor nonlinear reconstruction

def test_nonlinear_reconstruction(dpm, name_variable):
    wf_in = testwavefront(dpm)
    wf_out = dpm.forward(testwavefront(dpm))
    guess = hc.Field(dpm.aperture, dpm.pupil_grid) # first guess
    scan_dpm(dpm, show=False)
    suptitle, filename = get_suptitle_filename(dpm)
    result = phase_reconstruction_nonlinear(guess, wf_out.intensity, dpm, N=10, show=False)
    imshow_intensity_and_phase(result - wf_in.electric_field, title=f"Remaining difference betweeen input wavefront and reconstructed wavefront\n{suptitle}",
                               filename="images/nonlinear_difference_"+name_variable+"_"+filename+".png", vminI=0, vmaxI=1, show=False)
    


# for grating_period_temp in np.arange(25e-6, 30.1e-6, 1e-6):
#     print("grating_period =", grating_period_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period_temp, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm)
# for f_temp in np.arange(0.02, 0.091, 0.01):
#     print("f =", f_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f_temp, extent_pupilgrid, 
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm)
# for extent_pupilgrid_temp in np.arange(1500e-6, 4000e-6, 500e-6):
#     print("extent_pupilgrid =", extent_pupilgrid_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid_temp, 
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm)

# for gamma_temp in [1,2,3,4,5,6]:
#     print("gamma =", gamma_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      gamma=gamma_temp, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm)
# for factor_period_pixelpitch_temp in np.arange(4.13, 6.13, 0.1):
#     print("factor_period_pixelpitch =", factor_period_pixelpitch_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch_temp)
#     test_nonlinear_reconstruction(dpm)
# for factor_spatialfilter_diameter_temp in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
#     variable = "factor_spatialfilter_diameter"
#     print(variable, "=", factor_spatialfilter_diameter_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      factor_spatialfilter_diameter=factor_spatialfilter_diameter_temp,
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm, variable)

