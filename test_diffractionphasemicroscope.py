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

    dpm = make_scalar_dpm(wavelength, grating_period, grating_amplitude, 
                    f, extent_pupilgrid, 
                    gamma=gamma, 
                    factor_period_pixelpitch=factor_period_pixelpitch,
                    factor_spatialfilter_diameter=0.6)

    wf_in = letterwavefront(dpm, polarized=False, type="RI")
    imshow_real_imaginary(wf_in, title="wf_in")
    wf_out = dpm.lens2.forward(dpm.lens1.forward(wf_in))
    imshow_real_imaginary(wf_out.electric_field, title="wf_out")

    wf_in = letterwavefront(dpm, polarized=False, type="APh")
    imshow_amplitude_and_phase(wf_in, title="wf_in")
    wf_out = dpm.lens2.forward(dpm.lens1.forward(wf_in))
    imshow_amplitude_and_phase(wf_out.electric_field, title="wf_out")

# test_4f_system()

def test_polarizationdpm():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 50e-6 # aantal pixels in fourier domein, maar niet de 'zoom'
    factor_spatialfilter_diameter=.5

    dpm = make_dpm(wavelength, grating_period, grating_amplitude, 
                                        f, extent_pupilgrid, 
                                        gamma=gamma, 
                                        factor_period_pixelpitch=factor_period_pixelpitch,
                                        factor_spatialfilter_diameter=factor_spatialfilter_diameter)

    wf_in = letterwavefront(dpm, polarized=True, type='APh')
    imshow_jones_vector(wf_in, title="wf_in")
    imshow_amplitude_and_phase(wf_in, title="wf_in")

    wf_out = dpm.forward(wf_in)
    imshow_jones_vector(wf_out, title="wf_out")
    imshow_amplitude_and_phase(wf_out, title="wf_out")

    wf_back = dpm.forward(wf_out)
    imshow_jones_vector(wf_back, title="wf_back")
    imshow_amplitude_and_phase(wf_back, title="wf_back")

# test_polarizationdpm()

def test_scalardpm():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 20e-6 # aantal pixels in fourier domein, maar niet de 'zoom'
    factor_spatialfilter_diameter=.5

    dpm = make_scalar_dpm(wavelength, grating_period, grating_amplitude, 
                                        f, extent_pupilgrid, 
                                        gamma=gamma, 
                                        factor_period_pixelpitch=factor_period_pixelpitch,
                                        factor_spatialfilter_diameter=factor_spatialfilter_diameter)
    
    wf_in = letterwavefront(dpm, polarized=False, type='APh')
    imshow_real_imaginary(wf_in, title="wf_in")
    imshow_amplitude_and_phase(wf_in, title="wf_in")
    
    wf_out = dpm.forward(wf_in)
    imshow_real_imaginary(wf_out, title="wf_out")
    imshow_amplitude_and_phase(wf_out, title="wf_out")

    wf_back = dpm.forward(wf_out)
    imshow_real_imaginary(wf_back, title="wf_back")
    imshow_amplitude_and_phase(wf_back, title="wf_back")

# test_scalardpm()

def test_scan_scalar_dpm():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6 
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 42e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

    dpm = make_scalar_dpm(wavelength, grating_period, grating_amplitude, 
                    f, extent_pupilgrid, 
                    gamma=gamma, 
                    factor_period_pixelpitch=factor_period_pixelpitch,
                    factor_spatialfilter_diameter=0.6)
    scan_scalar_dpm(dpm)

# test_scan_scalar_dpm()




def test_scan_polarization_dpm():
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6 
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 42e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

    dpm = make_polarization_dpm(wavelength, grating_period, grating_amplitude, 
                    f, extent_pupilgrid, 
                    gamma=gamma, 
                    factor_period_pixelpitch=factor_period_pixelpitch,
                    factor_spatialfilter_diameter=0.6)
    scan_polarization_dpm(dpm)

# test_scan_polarization_dpm()
