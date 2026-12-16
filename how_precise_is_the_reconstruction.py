#%%
import numpy as np

from diffractionphasemicroscope import *
from functions import *
from plotting_functions import *
from wavefront_reconstruction import *

dpm = make_dpm(grating_period=100e-6)
suptitle, filename = get_suptitle_filename(dpm)
exponent = -5

# ptvs = np.linspace(.0, .3, 6)
# errors_phase_fo = np.zeros((0,2))
# errors_field_fo = np.zeros((0,2))
# errors_phase_nl = np.zeros((0,2))
# errors_field_nl = np.zeros((0,2))
# errors_phase_nl_zgm_f = np.zeros((0,2))
# errors_phase_nl_zgm_p = np.zeros((0,2))

# for ptv in tqdm(ptvs[1:]):
#     wf_in = scale_phase(txt_to_wf(f"wf_in_aberrated_exp={int(exponent)}", dpm), ptv)
#     wf_out = dpm.forward(wf_in)

#     wf_rec_fo = fourier_reconstruction(wf_out.intensity, dpm)
#     initial_guess = referencewavefront(dpm).electric_field # wf_rec_fo#
#     # wf_rec_nl, losshistory = nonlinear_reconstruction(initial_guess, wf_out.intensity, dpm, method='L-BFGS-B', show=False)
#     wf_rec_nl, losshistory = nonlinear_reconstruction_zelfgemaakt(initial_guess, wf_out.intensity, dpm, n_iter=100, phaseonly=True, show=False)

#     # errors_phase_fo = np.append(errors_phase_fo, [[ptv, np.abs(rms(np.angle(wf_rec_fo) - np.angle(wf_in.electric_field)))]], axis=0)
#     errors_phase_nl = np.append(errors_phase_nl, [[ptv, np.abs(rms(np.angle(wf_rec_nl) - np.angle(wf_in.electric_field)))]], axis=0)

#     imshow_amplitude_and_phase(wf_rec_nl)

# np.savetxt(f"data/{today()}_inputrms_errorrms_exp={exponent}_fourier_reconstructed_phase__{filename}.txt", errors_phase_fo)
# np.savetxt(f"data/{today()}_inputrms_errorrms_exp={exponent}_nonlinear_reconstructed_phase_zelfgemaakt_phaseonly_oud_N=100__{filename}.txt", errors_phase_nl)

# Plot from saved data
errors_phase_fo = np.loadtxt(f"data/20261123_inputrms_errorrms_exp={exponent}_fourier_reconstructed_phase__{filename}.txt")
errors_phase_nl = np.loadtxt(f"data/20261123_inputrms_errorrms_exp={exponent}_nonlinear_reconstructed_phase__{filename}.txt")
errors_phase_nl_fo = np.loadtxt(f"data/20261123_inputrms_errorrms_exp={exponent}_nonlinear_reconstructed_phase_fourier_rec_as_initial_guess__{filename}.txt")
errors_phase_nl_uncorr = np.loadtxt(f"data/20261123_inputrms_errorrms_exp={exponent}_nonlinear_reconstructed_phase_without_correction__{filename}.txt")
errors_phase_nl_10 = np.loadtxt(f"data/20261123_inputrms_errorrms_exp={exponent}_nonlinear_reconstructed_phase_N=10__{filename}.txt")
errors_phase_nl_100 = np.loadtxt(f"data/20261123_inputrms_errorrms_exp={exponent}_nonlinear_reconstructed_phase_N=100__{filename}.txt")
errors_phase_nl_zgm_f_100 = np.loadtxt(f"data/20261123_inputrms_errorrms_exp={exponent}_nonlinear_reconstructed_phase_zelfgemaakt_wholefield_N=100__{filename}.txt")
errors_phase_nl_zgm_ph_100 = np.loadtxt(f"data/20261123_inputrms_errorrms_exp={exponent}_nonlinear_reconstructed_phase_zelfgemaakt_phaseonly_N=100__{filename}.txt")
errors_phase_nl_zgm_ph_oud_100 = np.loadtxt(f"data/20261123_inputrms_errorrms_exp={exponent}_nonlinear_reconstructed_phase_zelfgemaakt_phaseonly_oud_N=100__{filename}.txt")

plt.plot(errors_phase_fo[:,0], errors_phase_fo[:,1], '.', markersize=20, label="fourier", c='lightgray')
plt.plot(errors_phase_nl[:,0], errors_phase_nl[:,1], '.', markersize=15, label="nonlinear")
plt.plot(errors_phase_nl_10[:,0], errors_phase_nl_10[:,1], '.', label="nonlinear (10 iterations)")
plt.plot(errors_phase_nl_100[:,0], errors_phase_nl_100[:,1], '.', label="nonlinear (100 iterations)")
plt.plot(errors_phase_nl_fo[:,0], errors_phase_nl_fo[:,1], '.', label="nonlinear (fourier as initial guess)")
# plt.plot(errors_phase_nl_zgm_ph_100[:,0], errors_phase_nl_zgm_ph_100[:,1], '.', label="nonlinear zelfgemaakt phase only (100 it.)")
# plt.plot(errors_phase_nl_zgm_ph_oud_100[:,0], errors_phase_nl_zgm_ph_oud_100[:,1], '.', label="nonlinear zelfgemaakt phase only oud (100 it.)")
# plt.plot(errors_phase_nl_zgm_f_100[:,0], errors_phase_nl_zgm_f_100[:,1], '.', label="nonlinear zelfgemaakt whole field (100 it.)")
# plt.plot(errors_phase_nl_uncorr[:,0], errors_phase_nl_uncorr[:,1], '.', label="nonlinear phase (no correction)")
plt.legend()
# plt.axis('scaled')
plt.xlabel("input rms [rad]")
plt.ylabel("phase reconstruction error rms [rad]")
plt.title("Accuracy of different reconstructions for an aberrated\nwavefront with various ptv and exp=-5")
# plt.ylim(0.028, 0.03)
plt.savefig(f"images/{today()}_inputrms_errorrms_exp={exponent}_{filename}.png")
plt.show()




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

rms_values = [.01, .02, .03, .04, .05]
num_modes = 7
use_reference=False

#%%
grating_periods = [20e-6, 40e-6, 60e-6]
grating_periods = [40e-6]
for var in tqdm(grating_periods):
    print(var)
    dpm = make_dpm(grating_period=var)
    scan_dpm(dpm)
    suptitle, filename = get_suptitle_filename(dpm)

    errors_phase_fo = []
    errors_field_fo = []
    errors_phase_nl = []
    errors_field_nl = []
    method = 'L-BFGS-B'
    for rms_value in rms_values:
        print(rms_value)
        wf_in = scale_phase(zernikewavefront(dpm, num_modes), rms_value)
        wf_out = dpm.forward(wf_in)
        imshow_amplitude_and_phase(wf_in, "wf_in")
        
        imshow_before_after(wf_in, wf_out, title="wf_in   |   wf_out")
        interferogram = wf_out.intensity

        wf_rec_fo = fourier_reconstruction(interferogram, dpm, show=False)
        imshow_amplitude_and_phase(wf_rec_fo, "fourier reconstruction")
        
        use_reference = True
        wf_rec_nl, losshistory = nonlinear_reconstruction(referencewavefront(dpm).electric_field, interferogram, dpm, method=method, show=True, use_reference=use_reference)
        imshow_amplitude_and_phase(wf_rec_nl, "nonlinear reconstruction")
        np.savetxt(f"data/{today()}_nonlinear_reconstruction{"_noref"*(not use_reference)}{"_useref"*(use_reference)}_{method}_{num_modes}_zernike_modes_rms={rms_value}__{filename}.txt", complex_to_real(wf_rec_nl))
        np.savetxt(f"data/{today()}_losshistory_nonlinear_reconstruction{"_noref"*(not use_reference)}{"_useref"*(use_reference)}_{method}_{num_modes}_zernike_modes_rms={rms_value}__{filename}.txt", losshistory)
        
        use_reference = False
        wf_rec_nl, losshistory = nonlinear_reconstruction(referencewavefront(dpm).electric_field, interferogram, dpm, method=method, show=True, use_reference=use_reference)
        imshow_amplitude_and_phase(wf_rec_nl, "nonlinear reconstruction")
        np.savetxt(f"data/{today()}_nonlinear_reconstruction{"_noref"*(not use_reference)}{"_useref"*(use_reference)}_{method}_{num_modes}_zernike_modes_rms={rms_value}__{filename}.txt", complex_to_real(wf_rec_nl))
        np.savetxt(f"data/{today()}_losshistory_nonlinear_reconstruction{"_noref"*(not use_reference)}{"_useref"*(use_reference)}_{method}_{num_modes}_zernike_modes_rms={rms_value}__{filename}.txt", losshistory)

        errors_field_fo.append(rms(wf_rec_fo.electric_field - wf_in.electric_field))
        errors_phase_fo.append(rms(wf_rec_fo.phase - wf_in.phase))
        errors_field_nl.append(rms(wf_rec_nl.electric_field - wf_in.electric_field))
        errors_phase_nl.append(rms(wf_rec_nl.phase - wf_in.phase))

        np.savetxt(f"data/{today()}_wf_in_{num_modes}_zernike_modes_rms={rms_value}__{filename}.txt", complex_to_real(wf_in.electric_field))
        np.savetxt(f"data/{today()}_fourier_reconstruction_{num_modes}_zernike_modes_rms={rms_value}__{filename}.txt", complex_to_real(wf_rec_fo))
        # np.savetxt(f"data/{today()}_nonlinear_reconstruction{"_noref"*(not use_reference)}_{method}_{num_modes}_zernike_modes_rms={rms_value}__{filename}.txt", complex_to_real(wf_rec_nl))
        # np.savetxt(f"data/{today()}_losshistory_nonlinear_reconstruction{"_noref"*(not use_reference)}_{method}_{num_modes}_zernike_modes_rms={rms_value}__{filename}.txt", losshistory)
    # plot_errors(rms_values, errors_phase_fo, errors_phase_nl, "rms of input phase", "rms error of phase", "rms error of field")

#%%
# Plot from saved data
grating_periods = [20e-6, 42e-6, 60e-6, 80e-6, 100e-6, 110e-6]
grating_periods = [40e-6, 60e-6, 80e-6, 100e-6, 110e-6]
factors = [0.4, 0.5, 0.6, 0.7, 0.8]
focal_lengths = [.01, .03, .05, .07, .09]
extent_pupilgrids = [2000e-6, 2500e-6, 3000e-6, 3500e-6, 4000e-6]
gammas = [2, 3, 4, 5, 6]
grating_amplitudes = [0.5, 1, 1.5, 2]
fpps = [1.88, 3.81, 5.88, 7.66, 9.88]
grating_profiles = ['sine', 'binary']

errors_phase_fo = np.zeros((0,3))
errors_field_fo = np.zeros((0,3))
errors_phase_nl = np.zeros((0,3))
errors_field_nl = np.zeros((0,3))
date = today()
rms_values = [.01, .02, .03, .04, .05]
i = 0 
fn = "grating_period"
xlabel = "grating period"
for use_reference in [False]:
    for var in grating_periods:
        dpm = make_dpm(grating_period=var) 
        suptitle, filename = get_suptitle_filename(dpm)
        method = 'L-BFGS-B'

        for rms_value in rms_values: 
            wf_in = txt_to_wf(f"{date}_wf_in_{num_modes}_zernike_modes_rms={rms_value}", dpm).electric_field
            wf_rec_fo = txt_to_wf(f"{date}_fourier_reconstruction_{num_modes}_zernike_modes_rms={rms_value}", dpm).electric_field
            wf_rec_nl = txt_to_wf(f"{date}_nonlinear_reconstruction{"_noref"*(not use_reference)}{"_useref"*(use_reference)}_{method}_{num_modes}_zernike_modes_rms={rms_value}", dpm).electric_field
            # imshow_before_after(wf_rec_fo, wf_rec_nl)

            rms_field_fo = rms(wf_rec_fo - wf_in)
            rms_phase_fo = rms(np.angle(wf_rec_fo) - np.angle(wf_in))
            rms_field_nl = rms(wf_rec_nl - wf_in)
            rms_phase_nl = rms(np.angle(wf_rec_nl) - np.angle(wf_in))
            errors_phase_fo = np.append(errors_phase_fo, [[var, np.abs(rms(np.angle(wf_rec_fo) - np.angle(wf_in))), rms_value]], axis=0)
            errors_phase_nl = np.append(errors_phase_nl, [[var, np.abs(rms(np.angle(wf_rec_nl) - np.angle(wf_in))), rms_value]], axis=0)
            errors_field_fo = np.append(errors_field_fo, [[var, np.abs(rms((wf_rec_fo) - (wf_in))), rms_value]], axis=0)
            errors_field_nl = np.append(errors_field_nl, [[var, np.abs(rms((wf_rec_nl) - (wf_in))), rms_value]], axis=0)

            i += 1

    cmap = "winter"

    fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(10,4), sharey=True)
    plt.subplot(1,2,1)
    plt.scatter(errors_phase_fo[:,0], errors_phase_fo[:,1], c=errors_phase_fo[:,2], cmap=cmap)
    cbar = plt.colorbar()
    cbar.set_label("rms of input phase")
    plt.xlabel(xlabel)
    plt.ylabel("reconstruction error rms [rad]")
    plt.title("Fourier reconstruction (phase)")

    plt.subplot(1,2,2)
    plt.scatter(errors_phase_nl[:,0], errors_phase_nl[:,1], c=errors_phase_nl[:,2], cmap=cmap)
    cbar = plt.colorbar()
    cbar.set_label("rms of input phase")
    plt.xlabel(xlabel)
    plt.ylabel("reconstruction error rms [rad]")
    plt.title("Nonlinear reconstruction (phase)")
    fig.suptitle(xlabel)
    plt.savefig(f"images/{today()}_reconstruction_accuracy_different_{fn}{"_noref"*(not use_reference)}{"_useref"*(use_reference)}.png")
    plt.show()
    plt.close()


# fig = plt.figure(figsize=(10,4))
# plt.subplot(1,2,1)
# plt.scatter(errors_field_fo[:,0], errors_field_fo[:,1], c=errors_field_fo[:,2], cmap=cmap)
# cbar = plt.colorbar()
# cbar.set_label("rms of input phase")
# plt.xlabel(xlabel)
# plt.ylabel("reconstruction error rms [rad]")
# plt.title("Fourier reconstruction (field)")

# plt.subplot(1,2,2)
# plt.scatter(errors_field_nl[:,0], errors_field_nl[:,1], c=errors_field_nl[:,2], cmap=cmap)
# cbar = plt.colorbar()
# cbar.set_label("rms of input phase")
# plt.xlabel(xlabel)
# plt.ylabel("reconstruction error rms [rad]")
# plt.title("Nonlinear reconstruction (field)")
# fig.suptitle(xlabel+"\nreconstruction error rms of phase")
# plt.show()