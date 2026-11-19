#%%
import pytest

from diffractionphasemicroscope import *
from functions import letterwavefront
from plotting_functions import (
    imshow_amplitude_and_phase,
    imshow_jones_vector,
    imshow_real_imaginary,
)


def test_polarizationdpm(show=False):
    grating_period = 40e-6 # aantal pixels in fourier domein, maar niet de 'zoom'
    dpm = make_dpm(grating_period=grating_period, polarization=True)
    
    with pytest.raises(TypeError):
        dpm.forward(hc.Wavefront(hc.Field(dpm.aperture, dpm.pupil_grid), dpm.wavelength))

    wf_in = letterwavefront(dpm, type='APh')
    wf_out = dpm.forward(wf_in)
    wf_back = dpm.forward(wf_out)

    if show:
        imshow_jones_vector(wf_in, title="wf_in")
        imshow_amplitude_and_phase(wf_in, title="wf_in")

        imshow_jones_vector(wf_out, title=f"wf_out\nPolarizationDPM, grating_period={grating_period}")
        imshow_amplitude_and_phase(wf_out, title=f"wf_out\nPolarizationDPM, grating_period={grating_period}")

        imshow_jones_vector(wf_back, title=f"wf_back\nPolarizationDPM, grating_period={grating_period}")
        imshow_amplitude_and_phase(wf_back, title=f"wf_back\nPolarizationDPM, grating_period={grating_period}")


def test_scalardpm(show=False):
    grating_period = 20e-6 # aantal pixels in fourier domein, maar niet de 'zoom'
    dpm = make_dpm(grating_period=grating_period)
    
    with pytest.raises(TypeError):
        dpm.forward(hc.Wavefront(hc.Field([dpm.aperture, dpm.aperture], dpm.pupil_grid), dpm.wavelength))
    
    wf_in = letterwavefront(dpm, type='APh')
    wf_out = dpm.forward(wf_in)
    wf_back = dpm.forward(wf_out)
    
    if show:
        imshow_real_imaginary(wf_in, title="wf_in")
        imshow_amplitude_and_phase(wf_in, title="wf_in")
        
        imshow_real_imaginary(wf_out, title=f"wf_out\nScalarDPM, grating_period={grating_period}")
        imshow_amplitude_and_phase(wf_out, title=f"wf_out\nScalarDPM, grating_period={grating_period}")

        imshow_real_imaginary(wf_back, title=f"wf_back\nScalarDPM, grating_period={grating_period}")
        imshow_amplitude_and_phase(wf_back, title=f"wf_back\nScalarDPM, grating_period={grating_period}")

def test_hele_dpm_doorlichten(show=False):
    dpm = make_dpm()
    hele_dpm_doorlichten(dpm)


def test_scan_dpm(show=False):
    for polarization in [True, False]:
        dpm = make_dpm(polarization=polarization, pinhole_location='side')
        scan_dpm(dpm)

if __name__ == "__main__":
    # test_polarizationdpm(show=True)
    # test_scalardpm(show=True)
    # test_scan_dpm(show=True)
    test_hele_dpm_doorlichten(show=True)
