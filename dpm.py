#%%
import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

from diffractionphasemicroscope import ScalarDPM, scan_dpm
from functions import (
    complex_to_real,
    real_to_complex,
    referencewavefront,
    testwavefront,
    zernike_mode_field,
)
from plotting_functions import get_suptitle_filename, imshow_intensity_and_phase, imshow_stokes_vector, imshow_waveplate_effect, imshow_jones_vector, imshow_real_imaginary
from wavefront_reconstruction import (
    wavefront_reconstruction_scalar,
    phase_reconstruction_fourier_fringe_analysis
)

def make_dpm(wavelength, grating_period, grating_amplitude, 
            focal_length, extent_pupilgrid: float,
            factor_spatialfilter_diameter=0.6,
            gamma=4, factor_period_pixelpitch=5.88 
            ):
    '''
    Returns a PolarizationDPM object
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

    hole_diameter_center = pinhole_diameter # put pinhole in the middle
    hole_diameter_side = spatialfilter_diameter
    
    dpm = PolarizationDPM(dims_pupilgrid, extent_pupilgrid,
                          dims_focalgrid, extent_focalgrid, f1, f2,
                          grating_period, grating_amplitude,
                          hole_diameter_side, hole_diameter_center, 
                          hole_spacing, wavelength)
    return dpm
    

class PolarizationDPM:
    '''
    - [ ] If input field is unpolarized, should give the same output as ScalarDPM
    '''

    def __init__(self, dims_pupilgrid, extent_pupilgrid,
                          dims_focalgrid, extent_focalgrid, f1, f2,
                          grating_period, grating_amplitude,
                          hole_diameter_side, hole_diameter_center, 
                          hole_spacing, wavelength,
                          oversampling=4):
        self.wavelength = wavelength
        self.oversampling = oversampling
        self.make_optical_elements(dims_pupilgrid, extent_pupilgrid,
                          dims_focalgrid, extent_focalgrid, f1, f2,
                          grating_period, grating_amplitude,
                          hole_diameter_side, hole_diameter_center, 
                          hole_spacing)

    def make_optical_elements(self, dims_pupilgrid, extent_pupilgrid,
                          dims_focalgrid, extent_focalgrid, f1, f2,
                          grating_period, grating_amplitude,
                          hole_diameter_side, hole_diameter_center, 
                          hole_spacing):

        # Make aperture and grids
        self.pupil_grid = hc.make_uniform_grid(dims_pupilgrid, extent_pupilgrid) # dims --> aantal pixels x en y // # diameter # diameter x en y
        self.focal_grid = hc.make_uniform_grid(dims_focalgrid, extent_focalgrid) # extent in m
        # These should not be changed, hangen te veel andere dingen van af, beter een nieuw object maken
        
        # Make a circular aperture
        self.aperture = hc.evaluate_supersampled(hc.make_circular_aperture(np.min(extent_pupilgrid)*.8), #field_gerenator
                                        self.pupil_grid, self.oversampling)
        # Heeft geen zin om deze later te veranderen want hangt van de grids af

        self.lens1 = hc.FraunhoferPropagator(self.pupil_grid, self.focal_grid, f1)
        self.lens2 = hc.FraunhoferPropagator(self.focal_grid, self.pupil_grid, f2)
        # Deze kunnen veranderd worden

        # To separate the left and right circular polarization
        self.circsplit = hc.CircularPolarizingBeamSplitter(wavelength=self.wavelength)

        # Maak de grating
        self.grating_L = hc.PhaseGrating(grating_period, grating_amplitude, orientation=0)
        self.grating_R = hc.PhaseGrating(grating_period, grating_amplitude, orientation=np.pi*.5)
        # Deze kan veranderd worden

        # Pinhole and spatial filter
        self.make_holes(hole_diameter_side, hole_diameter_center, hole_spacing)
        # These can be changed with make_holes()

    def make_holes(self, hole_diameter_side, hole_diameter_center, hole_spacing):
        self.center_hole_diameter = hole_diameter_center
        self.side_hole_diameter = hole_diameter_side
        self.hole_spacing = hole_spacing
        hole_L = hc.evaluate_supersampled(hc.make_circular_aperture(hole_diameter_side, [0, hole_spacing]), self.focal_grid, self.oversampling)
        hole_R = hc.evaluate_supersampled(hc.make_circular_aperture(hole_diameter_side, [hole_spacing,0]), self.focal_grid, self.oversampling)
        hole_0 = hc.evaluate_supersampled(hc.make_circular_aperture(hole_diameter_center), self.focal_grid, self.oversampling)
        self.holes = hc.Apodizer(hole_0+hole_L+hole_R)
        self.holes_L = hc.Apodizer(hole_0+hole_L)
        self.holes_R = hc.Apodizer(hole_0+hole_R)

    def forward(self, wf_in):
        '''
        Propagate a wavefront forward through the DPM
        '''
        wf_out = self.lens2.forward(self.holes.forward(self.lens1.forward(self.grating_L.forward(wf_in))))
        wf_in_L, wf_in_R = self.circsplit.forward(wf_in)
        # imshow_jones_vector(wf_in_L, title="wf_in_L")
        # imshow_jones_vector(wf_in_R, title="wf_in_R")

        after_grating_L = self.grating_L.forward(wf_in_L)
        after_grating_R = self.grating_R.forward(wf_in_R)
        # imshow_jones_vector(after_grating_L, title="after_grating_L")
        # imshow_jones_vector(after_grating_R, title="after_grating_R")
        after_grating = hc.Wavefront(after_grating_L.electric_field + after_grating_R.electric_field, dpm.wavelength)
        # imshow_jones_vector(after_grating, title="after_grating")

        before_holes = self.lens1.forward(after_grating)
        # imshow_jones_vector(before_holes, title="before_holes") 

        after_holes = self.holes.forward(before_holes)
        # imshow_jones_vector(after_holes, title="after_holes")

        wf_out = self.lens2.forward(after_holes)
        # imshow_jones_vector(wf_out, title="wf_out")

        return wf_out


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

Rx = zernike_mode_field(dpm, 7, .1)
Ry = zernike_mode_field(dpm, 5, .2)
Ix = zernike_mode_field(dpm, 3, .3)
Iy = zernike_mode_field(dpm, 9, .1)
wf_in = hc.Wavefront(hc.Field([Rx+1j*Ix, Ry+1j*Iy], dpm.pupil_grid), dpm.wavelength)
#imshow_intensity_and_phase(wf_in)
wf_out = dpm.forward(wf_in)

