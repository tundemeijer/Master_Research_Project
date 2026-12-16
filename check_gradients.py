#%%
import hcipy as hc
import numpy as np

from diffractionphasemicroscope import *
from functions import *
from plotting_functions import *
from wavefront_reconstruction import *


def calc_dpm(wavelength=1e-6, grating_period=42e-6, grating_amplitude=1, grating_profile='sine',
            focal_length=.05, extent_pupilgrid=3000e-6,
            factor_spatialfilter_diameter=0.6,
            gamma=4, factor_period_pixelpitch=5.88,
            polarization=False,
            pinhole_location='center'
            ):
    '''
    Returns a PolarizationDPM or ScalarDPM object
        factor_period_pixelpitch = 5.88 -- lower values cause aliasing in the focal plane
        factor_spatialfilter_diameter = 0.6 -- higher values cause overlap in the fourier transform of the interferogram
    '''
    f1, f2 = focal_length, focal_length
    pixelpitch = grating_period / factor_period_pixelpitch

    camera_diagonal = np.sqrt(2*extent_pupilgrid**2)
    pinhole_diameter = 2.44 * wavelength * f2 / (gamma * camera_diagonal)
    
    hole_spacing = wavelength * f1 / grating_period
    spatialfilter_diameter = hole_spacing * factor_spatialfilter_diameter

    extent_focalgrid_y = 2*hole_spacing + 1.5*spatialfilter_diameter
    extent_focalgrid_x = extent_focalgrid_y #spatialfilter_diameter*1.5
    extent_focalgrid = np.array([extent_focalgrid_x, extent_focalgrid_y])
    dims_focalgrid = extent_focalgrid/pixelpitch
    dims_pupilgrid = np.array([extent_pupilgrid / pixelpitch, extent_pupilgrid / pixelpitch])
    
    if pinhole_location=='center':
        hole_diameter_center = pinhole_diameter # put pinhole in the middle
        hole_diameter_side = spatialfilter_diameter
    elif pinhole_location=='side':
        hole_diameter_center = spatialfilter_diameter # put pinhole in the middle
        hole_diameter_side = pinhole_diameter
    else:
        raise ValueError (
            "pinhole_location should be either \'center\' or \'side\'"
        )
    return (dims_pupilgrid, extent_pupilgrid,
                            dims_focalgrid, extent_focalgrid, f1, f2,
                            grating_period, grating_amplitude, grating_profile,
                            hole_diameter_side, hole_diameter_center, 
                            hole_spacing, wavelength)
params = calc_dpm(grating_period=50e-6)
dims_pupilgrid, extent_pupilgrid, dims_focalgrid, extent_focalgrid, f1, f2, grating_period, grating_amplitude, grating_profile, hole_diameter_side, hole_diameter_center, hole_spacing, wavelength = params

dim, apodization = 2, np.array([[1,0],[1,1]])
# dim, apodization = 3, np.array([[1,1,0],[1,1,1],[1,1,1]])
# dim, apodization = 4, np.array([[1,1,0,0],[1,1,0,0],[1,1,1,1],[1,1,1,1]])
# dim, apodization = 5, np.array([[1,1,1,0,0],[1,1,1,0,0],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1]])


dpm = ScalarDPM([dim,dim], extent_pupilgrid,
                [dim,dim], extent_focalgrid, f1, f2,
                grating_period, grating_amplitude, grating_profile,
                hole_diameter_side, hole_diameter_center, 
                hole_spacing, wavelength,
                oversampling=1)
dpm.holes = hc.Apodizer(apodization.flatten())



use_reference = False
if use_reference:
    ref_in = referencewavefront(dpm)
    ref_back = dpm.backward(dpm.forward(ref_in))
    ref_corr = ref_in.electric_field / ref_back.electric_field
    ref_corr = make_mean_phase_0(ref_corr, dpm) # !!!
else:
    ref_corr = 1

fun_real_to_complex = real_to_complex
fun_complex_to_real = complex_to_real

def costfunction_phase(guess):
    phase_est = guess

    wf_est = hc.Wavefront(amplitude * np.exp(1j * phase_est), dpm.wavelength)
    # wf_est = make_mean_phase_0(wf_est, dpm) # !!!
    wf_est_out = dpm.forward(wf_est)
    # wf_est_out = make_mean_phase_0(wf_est_out, dpm) # !!!

    J = np.sum( weights * (measurement - wf_est_out.intensity)**2)
    return J

def gradient_phase(guess):
    phase_est = guess

    wf_est = hc.Wavefront(amplitude * np.exp(1j * phase_est), dpm.wavelength)
    # wf_est = make_mean_phase_0(wf_est, dpm) # !!!
    wf_est_out = dpm.forward(wf_est)
    # wf_est_out = make_mean_phase_0(wf_est_out, dpm) # !!!

    dI = 2 * weights * (wf_est_out.intensity - measurement)
    dEout = hc.Wavefront(2 * dI * wf_est_out.electric_field, dpm.wavelength)
    dEin = dpm.backward(dEout)
    # dEin.electric_field *= dpm.aperture
    # dEin = make_mean_phase_0(dEin, dpm) # !!!
    dEin.electric_field *= ref_corr

    dphase = np.imag(dEin.electric_field * np.conj(wf_est.electric_field)) 
    return dphase

def centraldifference(fun, theta0, dtheta):
    return (fun(theta0 + dtheta) - fun(theta0 - dtheta)) / (2 * np.max(dtheta))


amplitude = dpm.aperture
weights = 1

ptv = 0.01
theta = hc.Field((np.random.rand(dim*dim) - .5)*ptv, dpm.pupil_grid)
theta = hc.Field(np.zeros(dim*dim), dpm.pupil_grid)
# theta = hc.Field([.7, .1, -.2, -.5], dpm.pupil_grid)

wf_in = hc.Wavefront(amplitude * np.exp(1j*theta), dpm.wavelength)
wf_out = dpm.forward(wf_in)
# imshow_amplitude_and_phase(wf_in, "wf_in")
# imshow_amplitude_and_phase(wf_out, "wf_out")
measurement = wf_out.intensity


costfunction = costfunction_phase
gradient = gradient_phase

dtheta = 1e-4

differences = np.empty((0,dim*dim))
grads_num = np.empty((0,dim*dim))
grads_ana = np.empty((0,dim*dim))
nsamples = 10000
for j in tqdm(range(nsamples)):
    theta0 = hc.Field(np.random.rand(dim*dim), dpm.pupil_grid)

    grad_num = np.zeros(dim*dim)
    for i in range(dim*dim):
        arr = np.zeros(dim*dim)
        arr[i] = dtheta
        grad_num[i] = centraldifference(costfunction, theta0, arr)
    grads_ana = np.append(grads_ana, [gradient(theta0)], axis=0)
    grads_num = np.append(grads_num, [grad_num], axis=0)

differences = grads_num - grads_ana

# nplot = 50
# for i in range(dim*dim):
#     plt.plot(differences[:nplot,i], '.')
# plt.show()

print("grads_ana:", np.mean(grads_ana),"+/-", np.std(grads_ana))
print("grads_num:", np.mean(grads_num),"+/-", np.std(grads_num))
print("differences:", np.mean(differences),"+/-", np.std(differences))








#%%

gratingpattern = dpm.grating.forward(hc.Wavefront(hc.Field(np.identity(dim).flatten(), dpm.pupil_grid), dpm.wavelength)).electric_field.shaped

D = dpm.forward(wf_in).intensity # measurement


norm_factor = 1 / (1j * dpm.lens1.focal_length * dpm.wavelength)
uv_grid1 = dpm.focal_grid.scaled(2 * np.pi / (dpm.lens1.focal_length * dpm.wavelength))
uv_grid2 = dpm.pupil_grid.scaled(2 * np.pi / (dpm.lens2.focal_length * dpm.wavelength))
mat_DFT1 = hc.NaiveFourierTransform(dpm.pupil_grid, uv_grid1).matrix_forward * norm_factor
mat_IDFT1 = hc.NaiveFourierTransform(dpm.pupil_grid, uv_grid1).matrix_backward / norm_factor

mat_DFT2 = hc.NaiveFourierTransform(dpm.focal_grid, uv_grid2).matrix_forward * norm_factor
mat_IDFT2 = hc.NaiveFourierTransform(dpm.focal_grid, uv_grid2).matrix_backward / norm_factor


wf_in = zernikewavefront(dpm)
wf_in = aberratedwavefront(dpm)

G1p = wf_in
G2p = dpm.grating.forward(G1p)
G3p = dpm.lens1.forward(G2p)
G4p = dpm.holes.forward(G3p)
G5p = dpm.lens2.forward(G4p)
Ip = G5p.intensity

w = np.ones_like(D)
# E = np.sum(w * (I-D)**2)

dIp = 2 * w * (Ip-D)

# print("G1 (forward propagation):\n",G1p.electric_field)
# print("G2 (forward propagation):\n",G2p.electric_field)
# print("G3 (forward propagation):\n",G3p.electric_field)
# print("G4 (forward propagation):\n",G4p.electric_field)
# print("G5 (forward propagation):\n",G5p.electric_field)

print()

G1a = wf_in.electric_field
G2a = np.matmul(gratingpattern, G1a.shaped)
G3a = np.matmul(mat_DFT1, G2a.flatten())
G4a = apodization * G3a.shaped
G5a = np.matmul(mat_DFT2, G4a.flatten()) #np.matmul(mat_DFT2, G4a.flatten()) # !!!
Ia = G5p.intensity

dIa = dIp #2 * w * (Ia-D)
# print("G1 (analytical):\n",G1a)
# print("G2 (analytical):\n",G2a)
# print("G3 (analytical):\n",G3a)
# print("G4 (analytical):\n",G4a)
# print("G5 (analytical):\n",G5a)

print()
print("Forward propagation:")
print(np.max(np.abs((G1a.flatten() - G1p.electric_field.flatten()) / np.mean(G1p.electric_field))))# < 1e-15, np.min(G1a.flatten()==G1p.electric_field.flatten()))
print(np.max(np.abs((G2a.flatten() - G2p.electric_field) / np.mean(G2p.electric_field))))# < 1e-15, np.min(G2a.flatten()==G2p.electric_field))
print(np.max(np.abs((G3a.flatten() - G3p.electric_field) / np.mean(G3p.electric_field))) )#< 1e-15, np.min(G3a.flatten() == G3p.electric_field))
print(np.max(np.abs((G4a.flatten() - G4p.electric_field) / np.mean(G4p.electric_field))) )#< 1e-15, np.min(G4a.flatten() == G4p.electric_field))
print(np.max(np.abs((G5a.flatten() - G5p.electric_field) / np.mean(G5p.electric_field))) )#< 1e-15, np.min(G5a.flatten() == G5p.electric_field))



# Backpropagation
dG5p = hc.Wavefront(2 * G5p.electric_field * dIp, dpm.wavelength)
dG4p = dpm.lens2.backward(dG5p)
dG3p = dpm.holes.backward(dG4p)
dG2p = dpm.lens1.backward(dG3p)
dG1p = dpm.grating.backward(dG2p)
# print("dG5 (backpropagation):\n",dG5p.electric_field)
# print("dG4 (backpropagation):\n",dG4p.electric_field)
# print("dG3 (backpropagation):\n",dG3p.electric_field)
# print("dG2 (backpropagation):\n",dG2p.electric_field)
# print("dG1 (backpropagation):\n",dG1p.electric_field)

print()
# Analytically 
# dG5a = 2 * G5a.shaped * dIa.shaped
dG5a = 2 * G5p.electric_field.shaped * dIa.shaped
dG4a = np.matmul(np.conj(mat_DFT1.T), dG5a.flatten()).shaped
dG3a = np.conj(apodization) * dG4a
dG2a = np.matmul(np.conj(mat_DFT2.T), dG3a.flatten()).shaped
dG1a = np.matmul(np.conj(gratingpattern.T), dG2a)
# print("dG5 (analytical):\n", dG5a)
# print("dG4 (analytical):\n", dG4a)
# print("dG3 (analytical):\n", dG3a)
# print("dG2 (analytical):\n", dG2a)
# print("dG1 (analytical):\n", dG1a)

print("Gradients:")
print(np.max(np.abs((dG5a.flatten() - dG5p.electric_field) / dG5p.electric_field)) )#< 1e-15, np.min(dG5a.flatten() == dG5p.electric_field))
print(np.max(np.abs((dG4a.flatten() - dG4p.electric_field) / np.mean(dG4p.electric_field))) )#< 1e-15, np.min(dG4a.flatten() == dG4p.electric_field))
print(np.max(np.abs((dG3a.flatten() - dG3p.electric_field) / np.mean(dG3p.electric_field))) )#< 1e-15, np.min(dG3a.flatten() == dG3p.electric_field))
print(np.max(np.abs((dG2a.flatten() - dG2p.electric_field) / dG2p.electric_field)) )#< 1e-15, np.min(dG2a.flatten() == dG2p.electric_field))
print(np.max(np.abs((dG1a.flatten() - dG1p.electric_field) / dG1p.electric_field)) )#< 1e-15, np.min(dG1a.flatten() == dG1p.electric_field))




#%%

G1p = wf_in
# G2p = dpm.grating.forward(G1p)
G2p = G1p
G3p = dpm.lens1.forward(G2p)
# G4p = dpm.holes.forward(G3p)
G4p = G3p

G5p = dpm.lens1.backward(G4p) 
G5p = dpm.lens2.forward(G4p) # !!!

I = G5p.intensity

imshow_real_imaginary(G5p)
# imshow_amplitude_and_phase(G5p)
#%%
prop1 = hc.NaiveFourierTransform(dpm.pupil_grid, uv_grid1)
prop2 = hc.NaiveFourierTransform(dpm.focal_grid, uv_grid2)

G1p = wf_in
# G2p = dpm.grating.forward(G1p)
G2p = G1p
G3p = prop1.forward(G2p.electric_field) * norm_factor
# G4p = dpm.holes.forward(G3p)
G4p = G3p

G5p = prop1.backward(G4p) / norm_factor
G5p = prop2.forward(G4p) / norm_factor # !!!

I = np.abs(G5p)**2#.intensity

imshow_real_imaginary(G5p)
# imshow_amplitude_and_phase(G5p)
