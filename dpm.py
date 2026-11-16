#%%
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
grating_period = 100e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

polarized = False
dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                f, extent_pupilgrid, 
                gamma=gamma, 
                factor_period_pixelpitch=factor_period_pixelpitch,
                factor_spatialfilter_diameter=0.6,
                polarization=polarized, pinhole_location='center')



# wf_in = testwavefront(dpm) #letterwavefront(dpm, polarized=polarized)
# wf_out = dpm.forward(wf_in)
# wf_back = dpm.backward(wf_out)
# wf_corr = wf_in.electric_field / wf_back.electric_field
# imshow_amplitude_and_phase(wf_in, title="wf_in")
# imshow_amplitude_and_phase(wf_back, title="wf_back")
# imshow_amplitude_and_phase(wf_corr, title="wf_corr = wf_in / wf_back")
# imshow_amplitude_and_phase(wf_back.electric_field * wf_corr, title="wf_back * wf_corr")

# ref_in = referencewavefront(dpm, shape='circle')
# ref_out = dpm.forward(ref_in)
# ref_back = dpm.backward(ref_out)
# ref_corr = ref_in.electric_field / ref_back.electric_field
# imshow_amplitude_and_phase(ref_in, title="ref_in")
# imshow_amplitude_and_phase(ref_back, title="ref_back")
# imshow_amplitude_and_phase(ref_corr, title="ref_corr = ref_in / ref_back")
# imshow_amplitude_and_phase(ref_back.electric_field * ref_corr, title="ref_back * ref_corr")

# imshow_amplitude_and_phase(wf_back.electric_field * ref_corr, title="wf_back * ref_corr")



# def nonlinear_reconstruction_scalar_zelfgemaakt(initial_guess, measurement, dpm, n_iter, method='steepest', mode='wholefield'):
#     ''' 
#     Reconstruct an incoming electric field on a Diffraction Phase Microscope, using backpropagation
#     Two possible methods: steepest descent, or conjugate gradient
#     Can reconstruct either the entire electric field, or only the phase while keeping the input intensity constant
#     In:
#         initial_guess : Field
#         measurement : intensity
#         dpm : ScalarDPM
#     Out: 
#         guess: Field
#         errors: value of the loss function at each step
#     '''
#     ref_in = referencewavefront(dpm, shape='circle')
#     ref_out = dpm.forward(ref_in)
#     ref_back = dpm.backward(ref_out)
#     ref_corr = ref_in.electric_field / ref_back.electric_field
#     # imshow_amplitude_and_phase(ref_corr, title="ref_corr")
#     ref_corr = complex_to_real(ref_corr)

#     guess = complex_to_real(initial_guess)
#     weights = np.ones_like(measurement)
#     # imshow_amplitude_and_phase(initial_guess, title='Guess 0')

#     def costfunction(guess):
#         guess = real_to_complex(guess)
#         Eout = dpm.forward(hc.Wavefront(hc.Field(guess, dpm.pupil_grid), dpm.wavelength)).electric_field
#         I = np.abs(Eout)**2
#         J = weights * (measurement - I)**2
#         return np.sum(J)
    
#     def gradient(guess):
#         guess = real_to_complex(guess)
#         Eout = dpm.forward(hc.Wavefront(hc.Field(guess, dpm.pupil_grid), dpm.wavelength)).electric_field
#         # imshow_amplitude_and_phase(Eout, title="Eout")

#         I = np.abs(Eout)**2    
#         dI = -2 * weights * (measurement - I) # Gradient of cost function
#         dEout = 2 * dI * Eout # Gradient of output electric field
#         # imshow_amplitude_and_phase(dEout, title="dEout")
#         dEin = dpm.backward(hc.Wavefront(dEout, dpm.wavelength)).electric_field # Gradient of input electric field
#         # imshow_amplitude_and_phase(dEin, title="dEin")
#         return complex_to_real(dEin)
    
#     errors = []
#     learning_rate = 1
#     # gamma = 0

#     # grad_prev = gradient(guess)
#     # step_direction_prev = grad_prev


#     for i in tqdm(range(1,n_iter+1)):
#         J = costfunction(guess)
#         errors.append(J)


#         grad = gradient(guess)
#         # imshow_amplitude_and_phase(hc.Field(real_to_complex(grad), dpm.pupil_grid), title="grad")
#         if method=='conjugate':
#             gamma = np.dot((grad - grad_prev), grad) / np.dot(grad_prev, grad_prev)
#             step_direction = grad + gamma * step_direction_prev
#         else:
#             step_direction = grad
        
#         learning_rate = minimize(fun=lambda x: costfunction(guess - x * step_direction), x0=learning_rate).x  # noqa: B023
        
#         diff = real_to_complex(grad) * learning_rate * real_to_complex(ref_corr)
#         guess = guess - complex_to_real(diff)
#         # imshow_amplitude_and_phase(hc.Field(real_to_complex(ref_corr), dpm.pupil_grid), "ref_corr")
#         # imshow_amplitude_and_phase(hc.Field(real_to_complex(grad), dpm.pupil_grid), "grad")
#         # if mode == 'wholefield':
#         #     guess = guess - grad * learning_rate * ref_corr
#         # elif mode == 'phaseonly':
#         #     dPh = np.imag(grad * np.conjugate(guess))
#         #     phase = np.angle(guess) - learning_rate * dPh
#         #     guess = np.abs(guess) * np.exp(1j * phase)
#     return hc.Field(real_to_complex(guess), dpm.pupil_grid), errors


wf_in = testwavefront(dpm) 
wf_in = letterwavefront(dpm, polarized=polarized)
imshow_real_imaginary(wf_in, title="wf_in")
imshow_amplitude_and_phase(wf_in, title="wf_in")

wf_out = dpm.forward(wf_in)

# offset = (dpm.pupil_grid.delta*dpm.pupil_grid.dims)[0] / dpm.grating.period 
# measurement = wf_out.intensity
# reference = dpm.forward(referencewavefront(dpm, polarized)).intensity
# #fourier_reconstruction_with_phase_correction(measurement, reference, offset*0.6, offset, polarized=False)

# ref_reconstructed = fourier_reconstruction(np.asarray(measurement), 
#                                     offset*0.6, offset, 
#                                     polarization=polarized, show=False)


first_guess = referencewavefront(dpm, polarized).electric_field
n_iter = 10
result_steep_field, errors_steep_field = nonlinear_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='steepest', mode='wholefield')

imshow_real_imaginary(result_steep_field, title='steepest descent, whole field')
imshow_amplitude_and_phase(result_steep_field, title='steepest descent, whole field')
# result_conj_field, errors_conj_field = nonlinear_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='conjugate', mode='wholefield')
# imshow_real_imaginary(result_conj_field, title='conjugate gradient, whole field')
# result_conj_phase, errors_conj_phase = wavefront_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='conjugate', mode='phaseonly')
# imshow_real_imaginary(result_conj_phase)
# result_steep_phase, errors_steep_phase = wavefront_reconstruction_scalar_zelfgemaakt(first_guess, wf_out.intensity, dpm, n_iter, method='steepest', mode='phaseonly')
# imshow_real_imaginary(result_steep_phase)


plt.plot(errors_steep_field, label='steepest descent, whole field')
# plt.plot(errors_conj_field, label='conjugate gradient, whole field')
# plt.plot(errors_steep_phase, label='steepest descent, phase only')
# plt.plot(errors_conj_phase, label='conjugate gradient, phase only')
plt.yscale('log')
plt.xlabel('iterations')
plt.ylabel('loss function')
plt.legend()
plt.show()

# test = nonlinear_reconstruction_scalar(first_guess, wf_out.intensity, dpm, method='CG', maxiter=10)
# imshow_amplitude_and_phase(test)



