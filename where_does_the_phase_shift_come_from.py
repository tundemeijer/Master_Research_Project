#%%
import numpy as np

from diffractionphasemicroscope import *
from functions import *
from plotting_functions import *
from wavefront_reconstruction import *

## De DPM is niet gevoelig voor platte phase shifts:
dpm = make_dpm(grating_period=20e-6)
mask = (dpm.aperture != 0)
for shift in np.arange(-.4, .41, .2):
    wf_in = shift_phase(zernikewavefront(dpm), shift)
    wf_out = dpm.forward(wf_in)
    wf_rec = fourier_reconstruction_with_phase_correction(wf_out.intensity, dpm)
    imshow_before_after(wf_in, wf_rec, title=f"Input phase shifted by {shift:.1f} rad", filename=f"images/{today()}_show_phaseshift_{shift:.1f}_rad.png")
    print("Mean original phase:",np.mean(wf_in.phase[mask]))
    print("Mean measured phase:",np.mean(np.angle(wf_rec[mask])))


#%%
## See whether any of the properties of the DPM affect the phase shift:

def find_best_phaseshift(wf_in, wf_out, dpm):
    phaseshift = 0
    wf_rec = fourier_reconstruction_with_phase_correction(wf_out.intensity, dpm, phaseshift=phaseshift, show=False)
    phasediff = wrap_phase(wf_in.phase - np.angle(wf_rec))
    err = 1.
    err_prev = 0.
    i = 0
    while np.abs(err-err_prev) > 0.001:
        wf_rec = fourier_reconstruction_with_phase_correction(wf_out.intensity, dpm, phaseshift=phaseshift, show=False)
        phasediff = wrap_phase(wf_in.phase - np.angle(wf_rec))
        phaseshift += np.mean(phasediff)
        err_prev = err
        err = rms(wf_in.phase, np.angle(wf_rec))
        i += 1
        if i > 100:
            raise RuntimeError ("Did not find a low enough value fast enough")
    return phaseshift

def show_reconstruction(wf_in, wf_out, phaseshift, dpm, title=""):
    wf_rec = fourier_reconstruction_with_phase_correction(wf_out.intensity, dpm, phaseshift=phaseshift, show=False)
    phasediff = wrap_phase(wf_in.phase - np.angle(wf_rec))
    imshow_before_after(wf_in, wf_rec, title=f'fourier, {title}\nphase difference with input={np.mean(phasediff)}', vmaxp=np.pi)
    imshow_before_after(wf_in, wf_rec, imshow_real_imaginary, title=f'fourier, {title}\nphase difference with input={np.mean(phasediff)}', vmaxp=np.pi)

def show_difference(dpm, title=""):
    wf_in = zernikewavefront(dpm, num_modes=1)
    wf_out = dpm.forward(wf_in)
    phaseshift = find_best_phaseshift(wf_in, wf_out, dpm)
    print("Best phaseshift found:", phaseshift, f"({title})")
    if abs(phaseshift-default_phaseshift) > 0.01:
        show_reconstruction(wf_in, wf_out, phaseshift, dpm, title)
    return phaseshift

# Default case
dpm = make_dpm()
wf_in = letterwavefront(dpm)
wf_out = dpm.forward(wf_in)
default_phaseshift = find_best_phaseshift(wf_in, wf_out, dpm)
print("Best phaseshift found:", default_phaseshift, "(default)")
show_reconstruction(wf_in, wf_out, default_phaseshift, dpm, "default")


#%%
### The grating amplitude makes a very small difference
amps = np.concatenate((np.linspace(.1, 2, 8), np.linspace(2, 3, 8)))
ps = []
for i, grating_amplitude in enumerate(amps):
    dpm = make_dpm(polarization=False, grating_amplitude=grating_amplitude)
    p = show_difference(dpm, f"grating_amplitude={grating_amplitude}")
    ps.append(p)
plt.plot(amps, ps)
plt.ylabel("best phase shift")
plt.xlabel("grating amplitude [rad]")
plt.show()

#%%
### Deze dingen maken allemaal geen verschil voor de phase shift
for wavelength in [.4e-6, 4e-6]:
    dpm = make_dpm(polarization=False, wavelength=wavelength)
    show_difference(dpm, f"wavelength={wavelength}")

for grating_period in [20e-6, 70e-6]:
    dpm = make_dpm(polarization=False, grating_period=grating_period)
    show_difference(dpm, f"grating_period={grating_period}")

for focal_length in [.02, .1]:
    dpm = make_dpm(polarization=False, focal_length=focal_length)
    show_difference(dpm, f"focal_length={focal_length}")

for extent_pupilgrid in [2000e-6, 4000e-6]:
    dpm = make_dpm(polarization=False, extent_pupilgrid=extent_pupilgrid)
    show_difference(dpm, f"extent_pupilgrid={extent_pupilgrid}")

for fac in [.2, .4]:
    dpm = make_dpm(polarization=False, factor_spatialfilter_diameter=fac)
    show_difference(dpm, f"factor_spatialfilter_diameter={fac}")

for gamma in [2, 6]:
    dpm = make_dpm(polarization=False, gamma=gamma)
    show_difference(dpm, f"gamma={gamma}")

for fac in [3.63, 8.13]:
    dpm = make_dpm(polarization=False, factor_period_pixelpitch=fac)
    show_difference(dpm, f"factor_period_pixelpitch={fac}")

# %%
# Afhankelijk van waar de pinhole zit, moet ik de bovenste
# of juist onderste blob in de Fourier transform kiezen
for loc in ['side', 'center']:
    for offset_sign in [-1, 1]:
        dpm = make_dpm(polarization=False, pinhole_location=loc)
        show_difference(dpm, f"pinhole in {loc}, offset_sign={offset_sign}")
## Als de pinhole aan de zijkant zit, moet offset_sign +1 zijn
## Als de pinhole in het midden zit, moet offset_sign -1 zijn
