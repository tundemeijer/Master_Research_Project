#%%
import numpy as np

from diffractionphasemicroscope import *
from functions import *
from plotting_functions import *
from wavefront_reconstruction import *

dpm = make_dpm(grating_period=42e-6)

exponent = -5
ptvs = np.linspace(.0, .3, 6)
errors_phase_fo = np.zeros((0,2))
errors_field_fo = np.zeros((0,2))
errors_phase_nl = np.zeros((0,2))
errors_field_nl = np.zeros((0,2))
errors_phase_nl_zgm_f = np.zeros((0,2))
errors_phase_nl_zgm_p = np.zeros((0,2))

for ptv in tqdm(np.repeat(ptvs[1:],5)):
    wf_in = aberratedwavefront(dpm, ptv=ptv, exponent=exponent)
    wf_out = dpm.forward(wf_in)

    wf_rec_fo = fourier_reconstruction_with_phase_correction(wf_out.intensity, dpm)
    initial_guess = referencewavefront(dpm) # wf_rec_fo#
    wf_rec_nl, losshistory = nonlinear_reconstruction(initial_guess, wf_out.intensity, dpm, method='L-BFGS-B', show=False)#, options={'maxiter':50})
    # wf_rec_nl_zgm_f, losshistory = nonlinear_reconstruction_zelfgemaakt(initial_guess, wf_out.intensity, dpm, mode='wholefield', n_iter=50)
    # wf_rec_nl_zgm_p, losshistory = nonlinear_reconstruction_zelfgemaakt(initial_guess, wf_out.intensity, dpm, mode='phaseonly', n_iter=50)
    
    # imshow_before_after(wf_in, wf_rec_fo, title="Fourier reconstruction")
    # imshow_before_after(wf_in, wf_rec_nl, title="Nonlinear reconstruction")
    # diff_fo = hc.Wavefront(hc.Field(dpm.aperture * np.exp(1j * (wf_in.phase - np.angle(wf_rec_fo))), dpm.pupil_grid), dpm.wavelength)
    # diff_nl = hc.Wavefront(hc.Field(dpm.aperture * np.exp(1j * (wf_in.phase - np.angle(wf_rec_nl))), dpm.pupil_grid), dpm.wavelength)
    # imshow_before_after(diff_fo, diff_nl, title=f"Fourier reconstruction error {110*" "} Nonlinear reconstruction error")
    
    # errors_field_fo = np.append(errors_field_fo, [[ptv, np.abs(rms(wf_rec_fo           - wf_in.electric_field          ))]], axis=0)
    # errors_field_nl = np.append(errors_field_nl, [[ptv, np.abs(rms(wf_rec_nl           - wf_in.electric_field          ))]], axis=0)
    errors_phase_fo = np.append(errors_phase_fo, [[ptv, np.abs(rms(np.angle(wf_rec_fo) - np.angle(wf_in.electric_field)))]], axis=0)
    errors_phase_nl = np.append(errors_phase_nl, [[ptv, np.abs(rms(np.angle(wf_rec_nl) - np.angle(wf_in.electric_field)))]], axis=0)
    # errors_phase_nl_zgm_f = np.append(errors_phase_nl_zgm_f, [[ptv, np.abs(rms(np.angle(wf_rec_nl_zgm_f) - np.angle(wf_in.electric_field)))]], axis=0)
    # errors_phase_nl_zgm_p = np.append(errors_phase_nl_zgm_p, [[ptv, np.abs(rms(np.angle(wf_rec_nl_zgm_p) - np.angle(wf_in.electric_field)))]], axis=0)

#%%
plt.plot(errors_phase_fo[:,0], errors_phase_fo[:,1], '.', label="fourier phase")
plt.plot(errors_phase_nl[:,0], errors_phase_nl[:,1], '.', label="nonlinear phase")
plt.legend()
# plt.axis('scaled')
plt.xlabel("input rms [rad]")
plt.ylabel("reconstruction error rms [rad]")
plt.title(f"exp = {exponent}")
plt.savefig(f"images/{today()}_inputrms_errorrms_exp={exponent}_{filename}.png")
plt.show()

suptitle, filename = get_suptitle_filename(dpm)
np.savetxt(f"data/{today()}_inputrms_errorrms_exp={exponent}_fourier_reconstructed_phase__{filename}.txt", errors_phase_fo)
np.savetxt(f"data/{today()}_inputrms_errorrms_exp={exponent}_nonlinear_reconstructed_phase__{filename}.txt", errors_phase_nl)



#%%
# Reconstruction accuracy with different DPM parameters

def plot_errors(x, y1, y2, xlabel, ylabel1, ylabel2, title=None, filename=None):
    _fig, ax1 = plt.subplots()

    color = 'tab:blue'
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel1, color = color) 
    ax1.plot(x, y1, color = color) 
    ax1.tick_params(axis ='y', labelcolor = color)

    ax2 = ax1.twinx()
    color = 'tab:orange'
    ax2.set_ylabel(ylabel2, color = color) 
    ax2.plot(x, y2, color = color) 
    ax2.tick_params(axis ='y', labelcolor = color)
    
    plt.title(title)
    if filename:
        plt.savefig(filename)
    plt.show()

# extent_pupilgrids = [2000e-6, 2500e-6, 3500e-6, 4000e-6]
# for var in tqdm(extent_pupilgrids):
#     print(var)
#     dpm = make_dpm(grating_period=80e-6, extent_pupilgrid=var)
#     suptitle, filename = get_suptitle_filename(dpm)

#     errors_phase_fo = []
#     errors_field_fo = []
#     errors_phase_nl = []
#     errors_field_nl = []
#     method = 'L-BFGS-B'
#     nrs = np.arange(15, 20)
#     for num_modes in nrs:
#         wf_in = zernikewavefront(dpm, num_modes, a=np.pi)
#         wf_out = dpm.forward(wf_in)
#         interferogram = wf_out.intensity

#         wf_rec_fo = fourier_reconstruction_with_phase_correction(interferogram, dpm)
#         wf_rec_nl, losshistory = nonlinear_reconstruction(referencewavefront(dpm), interferogram, dpm, method=method, show=False)

#         errors_field_fo.append(rms(wf_rec_fo - wf_in.electric_field))
#         errors_phase_fo.append(rms(np.angle(wf_rec_fo) - wf_in.phase))
#         errors_field_nl.append(rms(wf_rec_nl - wf_in.electric_field))
#         errors_phase_nl.append(rms(np.angle(wf_rec_nl) - wf_in.phase))
#         np.savetxt(f"data/{today()}_wf_in_{num_modes}_zernike_modes__{filename}.txt", complex_to_real(wf_in.electric_field))
#         np.savetxt(f"data/{today()}_fourier_reconstruction_{num_modes}_zernike_modes__{filename}.txt", complex_to_real(wf_rec_fo))
#         np.savetxt(f"data/{today()}_nonlinear_reconstruction_{method}_{num_modes}_zernike_modes__{filename}.txt", complex_to_real(wf_rec_nl))
#         np.savetxt(f"data/{today()}_losshistory_nonlinear_reconstruction_{method}_{num_modes}_zernike_modes__{filename}.txt", losshistory)


# Plot from saved data
nrs = np.arange(15, 20)

grating_periods = [42e-6, 80e-6, 100e-6]
factors = [0.4, 0.5, 0.6, 0.7, 0.8]
focal_lengths = [.01, .03, .05, .07, .09]
extent_pupilgrids = [2000e-6, 2500e-6, 3000e-6, 3500e-6, 4000e-6]

N = len(grating_periods) * len(nrs)
errors_phase_fo = np.zeros((N,3))
errors_field_fo = np.zeros((N,3))
errors_phase_nl = np.zeros((N,3))
errors_field_nl = np.zeros((N,3))

i = 0
for var in grating_periods:
    dpm = make_dpm(grating_period=var)
    suptitle, filename = get_suptitle_filename(dpm)
    method = 'L-BFGS-B'

    for num_modes in nrs:
        wf_in = real_to_complex(np.loadtxt(f"data/{today()}_wf_in_{num_modes}_zernike_modes__{filename}.txt"))
        wf_rec_fo = real_to_complex(np.loadtxt(f"data/{today()}_fourier_reconstruction_{num_modes}_zernike_modes__{filename}.txt"))
        wf_rec_nl = real_to_complex(np.loadtxt(f"data/{today()}_nonlinear_reconstruction_{method}_{num_modes}_zernike_modes__{filename}.txt"))

        rms_field_fo = rms(wf_rec_fo - wf_in)
        rms_phase_fo = rms(np.angle(wf_rec_fo) - np.angle(wf_in))
        rms_field_nl = rms(wf_rec_nl - wf_in)
        rms_phase_nl = rms(np.angle(wf_rec_nl) - np.angle(wf_in))
        errors_field_fo[i] = [var, np.abs(rms_field_fo), num_modes]
        errors_phase_fo[i] = [var, rms_phase_fo, num_modes]
        errors_field_nl[i] = [var, np.abs(rms_field_nl), num_modes]
        errors_phase_nl[i] = [var, rms_phase_nl, num_modes]
        i += 1

xlabel = "extent pupilgrid"
cmap = "winter"

fig = plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.scatter(errors_field_fo[:,0], errors_field_fo[:,1], c=errors_field_fo[:,2], cmap=cmap)
cbar = plt.colorbar()
cbar.set_label("nr of zernike modes")
plt.xlabel(xlabel)
plt.ylabel("reconstruction error rms [rad]")
plt.title("Fourier reconstruction (field)")

plt.subplot(1,2,2)
plt.scatter(errors_phase_fo[:,0], errors_phase_fo[:,1], c=errors_phase_fo[:,2], cmap=cmap)
cbar = plt.colorbar()
cbar.set_label("nr of zernike modes")
plt.xlabel(xlabel)
plt.ylabel("reconstruction error rms [rad]")
plt.title("Fourier reconstruction (phase)")
fig.suptitle(xlabel)
plt.show()

fig = plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.scatter(errors_field_nl[:,0], errors_field_nl[:,1], c=errors_field_nl[:,2], cmap=cmap)
cbar = plt.colorbar()
cbar.set_label("nr of zernike modes")
plt.xlabel(xlabel)
plt.ylabel("reconstruction error rms [rad]")
plt.title("Nonlinear reconstruction (field)")

plt.subplot(1,2,2)
plt.scatter(errors_phase_nl[:,0], errors_phase_nl[:,1], c=errors_phase_nl[:,2], cmap=cmap)
cbar = plt.colorbar()
cbar.set_label("nr of zernike modes")
plt.xlabel(xlabel)
plt.ylabel("reconstruction error rms [rad]")
plt.title("Nonlinear reconstruction (phase)")
fig.suptitle(xlabel)
plt.show()