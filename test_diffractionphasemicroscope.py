#%%
from diffractionphasemicroscope import *
from functions import letterwavefront
from plotting_functions import (
    imshow_amplitude_and_phase,
    imshow_jones_vector,
    imshow_real_imaginary,
)


def test_4f_system():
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
                    factor_spatialfilter_diameter=0.6,
                    polarization=False)

    wf_in = letterwavefront(dpm, polarized=False, type="RI")
    imshow_real_imaginary(wf_in, title="wf_in")
    wf_out = dpm.lens2.forward(dpm.lens1.forward(wf_in))
    imshow_real_imaginary(wf_out.electric_field, title="wf_out\n4f-system")

    wf_in = letterwavefront(dpm, polarized=False, type="APh")
    imshow_amplitude_and_phase(wf_in, title="wf_in")
    wf_out = dpm.lens2.forward(dpm.lens1.forward(wf_in))
    imshow_amplitude_and_phase(wf_out.electric_field, title="wf_out\n4f-system")


def test_polarizationdpm():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 40e-6 # aantal pixels in fourier domein, maar niet de 'zoom'
    factor_spatialfilter_diameter=.5

    dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                                        f, extent_pupilgrid, 
                                        gamma=gamma, 
                                        factor_period_pixelpitch=factor_period_pixelpitch,
                                        factor_spatialfilter_diameter=factor_spatialfilter_diameter)
    
    # Try putting an unpolarized wavefront through the PolarizationDPM
    try:
        dpm.forward(letterwavefront(dpm, polarized=False))
    except TypeError:
        pass
    else:
        raise Exception ("Hé die hoorde niet goed te gaan")
    
    wf_in = letterwavefront(dpm, polarized=True, type='APh')
    imshow_jones_vector(wf_in, title="wf_in")
    imshow_amplitude_and_phase(wf_in, title="wf_in")

    wf_out = dpm.forward(wf_in)
    imshow_jones_vector(wf_out, title=f"wf_out\nPolarizationDPM, grating_period={grating_period}")
    imshow_amplitude_and_phase(wf_out, title=f"wf_out\nPolarizationDPM, grating_period={grating_period}")

    wf_back = dpm.forward(wf_out)
    imshow_jones_vector(wf_back, title=f"wf_back\nPolarizationDPM, grating_period={grating_period}")
    imshow_amplitude_and_phase(wf_back, title=f"wf_back\nPolarizationDPM, grating_period={grating_period}")


def test_scalardpm():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 20e-6 # aantal pixels in fourier domein, maar niet de 'zoom'
    factor_spatialfilter_diameter=.5

    dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                                        f, extent_pupilgrid, 
                                        gamma=gamma, 
                                        factor_period_pixelpitch=factor_period_pixelpitch,
                                        factor_spatialfilter_diameter=factor_spatialfilter_diameter,
                                        polarization=False)
    
    # Try putting a polarized wavefront through the ScalarDPM
    try:
        dpm.forward(letterwavefront(dpm, polarized=True))
    except TypeError:
        pass
    else:
        raise Exception ("Hé die hoorde niet goed te gaan")

    wf_in = letterwavefront(dpm, polarized=False, type='APh')
    imshow_real_imaginary(wf_in, title="wf_in")
    imshow_amplitude_and_phase(wf_in, title="wf_in")
    
    wf_out = dpm.forward(wf_in)
    imshow_real_imaginary(wf_out, title=f"wf_out\nScalarDPM, grating_period={grating_period}")
    imshow_amplitude_and_phase(wf_out, title=f"wf_out\nScalarDPM, grating_period={grating_period}")

    wf_back = dpm.forward(wf_out)
    imshow_real_imaginary(wf_back, title=f"wf_back\nScalarDPM, grating_period={grating_period}")
    imshow_amplitude_and_phase(wf_back, title=f"wf_back\nScalarDPM, grating_period={grating_period}")


def test_scan_dpm():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6 
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 42e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

    for polarization in [True, False]:
        dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                        f, extent_pupilgrid, 
                        gamma=gamma, 
                        factor_period_pixelpitch=factor_period_pixelpitch,
                        factor_spatialfilter_diameter=0.6, polarization=polarization, 
                        pinhole_location='side')
        scan_dpm(dpm)

if __name__ == "__main__":
    # test_4f_system()
    # test_polarizationdpm()
    test_scalardpm()
    # test_scan_dpm()
