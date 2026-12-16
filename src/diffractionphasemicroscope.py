import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec

from functions import is_dpm_polarized, referencewavefront
from plotting_functions import (
    get_suptitle_filename,
)


class PolarizationDPM:
    '''
    Input Field should be fully polarized
    '''

    def __init__(self, dims_pupilgrid, extent_pupilgrid,
                          dims_focalgrid, extent_focalgrid, f1, f2,
                          grating_period, grating_amplitude, grating_profile,
                          hole_diameter_side, hole_diameter_center, 
                          hole_spacing, wavelength,
                          oversampling=4):
        valid_grating_profiles = {"sine", "binary"}
        if grating_profile not in valid_grating_profiles:
            raise ValueError (f"grating_profile must be one of {valid_grating_profiles}, not {grating_profile}")

        self.wavelength = wavelength
        self.oversampling = oversampling
        self.make_optical_elements(dims_pupilgrid, extent_pupilgrid,
                          dims_focalgrid, extent_focalgrid, f1, f2,
                          grating_period, grating_amplitude, grating_profile,
                          hole_diameter_side, hole_diameter_center, 
                          hole_spacing)
        self.pixelpitch_pupil = self.pupil_grid.delta
        self.pixelpitch_focal = self.focal_grid.delta

    def make_optical_elements(self, dims_pupilgrid, extent_pupilgrid,
                          dims_focalgrid, extent_focalgrid, f1, f2,
                          grating_period, grating_amplitude, grating_profile,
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
        if grating_profile == 'sine':
            self.grating_L = hc.PhaseGrating(grating_period, grating_amplitude, orientation=0)
            self.grating_R = hc.PhaseGrating(grating_period, grating_amplitude, orientation=np.pi*.5)
            self.grating = self.grating_L
        elif grating_profile == 'binary':
            grating_phase_L = hc.Field(grating_amplitude * np.sin(np.sin(2 * np.pi * 1/grating_period * self.pupil_grid.y)), self.pupil_grid)
            self.grating_L = hc.PhaseApodizer(grating_phase_L)
            self.grating_L.period = grating_period
            self.grating_L._grating_amplitude = grating_amplitude
            grating_phase_R = hc.Field(grating_amplitude * np.sin(np.sin(2 * np.pi * 1/grating_period * self.pupil_grid.x)), self.pupil_grid)
            self.grating_R = hc.PhaseApodizer(grating_phase_R)
            self.grating_R.period = grating_period
            self.grating_R._grating_amplitude = grating_amplitude
        self.grating_profile = grating_profile
        # Deze kan veranderd worden

        # Pinhole and spatial filter
        self.make_holes(hole_diameter_side, hole_diameter_center, hole_spacing)
        # These can be changed with make_holes()

        # To separate the horizontal and vertical polarization
        self.linsplit = hc.LinearPolarizingBeamSplitter(0, wavelength=self.wavelength)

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
        if not wf_in.is_polarized:
            raise TypeError ( "Input Wavefront should be polarized" )
        wf_in_L, wf_in_R = self.circsplit.forward(wf_in)
        after_grating_L = self.grating_L.forward(wf_in_L)
        after_grating_R = self.grating_R.forward(wf_in_R)
        after_grating = hc.Wavefront(after_grating_L.electric_field + after_grating_R.electric_field, self.wavelength)
        
        before_holes = self.lens1.forward(after_grating)
        after_holes = self.holes.forward(before_holes)
        wf_out = self.lens2.forward(after_holes)

        return wf_out

    def backward(self, wf_out):
        '''
        Propagate a wavefront backward through the DPM
        '''
        if not wf_out.is_polarized:
            raise TypeError ( "Input Wavefront should be polarized" )
        after_holes = self.lens2.backward(wf_out)
        before_holes = self.holes.backward(after_holes)
        after_grating = self.lens1.backward(before_holes)

        split = hc.LinearPolarizingBeamSplitter(0)
        after_grating_L, after_grating_R = split(after_grating)
        qwp = hc.QuarterWavePlate(-np.pi*.25)
        after_grating_L = qwp(after_grating_L)
        after_grating_R = qwp(after_grating_R)

        before_grating_L = self.grating_L.backward(after_grating_L)
        before_grating_R = self.grating_R.backward(after_grating_R)
        before_grating = hc.Wavefront(before_grating_L.electric_field + before_grating_R.electric_field, self.wavelength)
        
        _gat = hc.Apodizer(self.aperture) # Chop off stuff that should be out of view
        
        return before_grating


class ScalarDPM:

    def __init__(self, dims_pupilgrid, extent_pupilgrid,
                          dims_focalgrid, extent_focalgrid, f1, f2,
                          grating_period, grating_amplitude, grating_profile,
                          hole_diameter_side, hole_diameter_center, 
                          hole_spacing, wavelength,
                          oversampling=4):
        valid_grating_profiles = {"sine", "binary"}
        if grating_profile not in valid_grating_profiles:
            raise ValueError (f"grating_profile must be one of {valid_grating_profiles}, not {grating_profile}")

        self.wavelength = wavelength
        self.oversampling = oversampling
        self.make_optical_elements(dims_pupilgrid, extent_pupilgrid,
                          dims_focalgrid, extent_focalgrid, f1, f2,
                          grating_period, grating_amplitude, grating_profile,
                          hole_diameter_side, hole_diameter_center, 
                          hole_spacing)
        
    def make_optical_elements(self, dims_pupilgrid, extent_pupilgrid,
                          dims_focalgrid, extent_focalgrid, f1, f2,
                          grating_period, grating_amplitude, grating_profile,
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

        # Maak de grating
        if grating_profile == 'sine':
            self.grating = hc.PhaseGrating(grating_period, grating_amplitude, orientation=0)
        elif grating_profile == 'binary':
            grating_phase = hc.Field(grating_amplitude * np.sin(np.sin(2 * np.pi * 1/grating_period * self.pupil_grid.y)), self.pupil_grid)
            self.grating = hc.PhaseApodizer(grating_phase)
            self.grating.period = grating_period
            self.grating._grating_amplitude = grating_amplitude
        self.grating_profile = grating_profile
        # Deze kan veranderd worden

        # Pinhole and spatial filter
        self.make_holes(hole_diameter_side, hole_diameter_center, hole_spacing)
        # These can be changed with make_holes()

    def make_holes(self, hole_diameter_side, hole_diameter_center, hole_spacing):
        self.center_hole_diameter = hole_diameter_center
        self.side_hole_diameter = hole_diameter_side
        self.hole_spacing = hole_spacing
        hole_1 = hc.evaluate_supersampled(hc.make_circular_aperture(hole_diameter_side, [0,hole_spacing]), self.focal_grid, self.oversampling)
        hole_0 = hc.evaluate_supersampled(hc.make_circular_aperture(hole_diameter_center), self.focal_grid, self.oversampling)
        self.holes = hc.Apodizer(hole_0+hole_1)

    def forward(self, wf_in):
        '''
        Propagate a wavefront forward through the DPM
        '''
        if wf_in.is_polarized:
            raise TypeError ( "Input Wavefront should be unpolarized" )
        wf_out = self.lens2.forward(self.holes.forward(self.lens1.forward(self.grating.forward(wf_in))))
        return wf_out

    def backward(self, wf_out):
        '''
        Propagate a wavefront backward through the DPM
        '''
        if wf_out.is_polarized:
            raise TypeError ( "Input Wavefront should be unpolarized" )
        wf_in = self.grating.backward(self.lens1.backward(self.holes.backward(self.lens2.backward(wf_out))))
        _gat = hc.Apodizer(self.aperture) # Chop off stuff that should be out of view
        return wf_in



def calc_dpm(wavelength=1e-6, grating_period=42e-6, grating_amplitude=1, grating_profile='sine',
            focal_length=.05, extent_pupilgrid=3000e-6,
            factor_spatialfilter_diameter=0.6,
            gamma=4, factor_period_pixelpitch=5.88,
            polarization=False,
            pinhole_location='center'
            ):
    '''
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

def make_dpm(wavelength=1e-6, grating_period=42e-6, grating_amplitude=1, grating_profile='sine',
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
    params = calc_dpm(wavelength, grating_period, grating_amplitude, grating_profile,
            focal_length, extent_pupilgrid, factor_spatialfilter_diameter,
            gamma, factor_period_pixelpitch,
            polarization,
            pinhole_location)
    dims_pupilgrid, extent_pupilgrid, dims_focalgrid, extent_focalgrid, f1, f2, grating_period, grating_amplitude, grating_profile, hole_diameter_side, hole_diameter_center, hole_spacing, wavelength = params
    if polarization==True:
        dpm = PolarizationDPM(dims_pupilgrid, extent_pupilgrid,
                            dims_focalgrid, extent_focalgrid, f1, f2,
                            grating_period, grating_amplitude, grating_profile,
                            hole_diameter_side, hole_diameter_center, 
                            hole_spacing, wavelength)
    elif polarization==False:
        dpm = ScalarDPM(dims_pupilgrid, extent_pupilgrid,
                            dims_focalgrid, extent_focalgrid, f1, f2,
                            grating_period, grating_amplitude, grating_profile,
                            hole_diameter_side, hole_diameter_center, 
                            hole_spacing, wavelength)
    dpm.pinhole_location = pinhole_location
    dpm.gamma = gamma
    return dpm


def scan_dpm(dpm, show=True, save=False):
    '''
    Show what happens inside a diffraction phase microscope, with a flat input wavefront
    In:
        dpm     ScalarDPM or PolarizationDPM object
    '''
    if is_dpm_polarized(dpm):
        # Input wavefront
        wf_in = hc.Wavefront(hc.Field([dpm.aperture,dpm.aperture], dpm.pupil_grid), dpm.wavelength)
        # Through the grating
        wf_in_L, wf_in_R = dpm.circsplit.forward(wf_in)
        after_grating_L = dpm.grating_L.forward(wf_in_L)
        after_grating_R = dpm.grating_R.forward(wf_in_R)
        after_grating = hc.Wavefront(after_grating_L.electric_field + after_grating_R.electric_field, dpm.wavelength)
    else:
        # Input wavefront
        wf_in = hc.Wavefront(hc.Field(dpm.aperture, dpm.pupil_grid), dpm.wavelength)
        # Through the grating
        after_grating = dpm.grating(wf_in)

    # Through the other components of the DPM
    before_holes = dpm.lens1(after_grating) 
    after_holes = dpm.holes(before_holes)
    wf_out = dpm.lens2(after_holes)

    interferogram = np.asarray((wf_out.intensity).shaped)
    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(interferogram)))

    # Examine center slice just before the holes
    field = before_holes.intensity
    center_slice = field.shaped[:, field.shaped.shape[1]//2]
    

    fig = plt.figure(figsize=(14,7),layout='compressed')
    gs = gridspec.GridSpec(3, 4, figure=fig, 
                           width_ratios=[1,1,2,2],
                           height_ratios=[3,1,1])

    suptitle, filename = get_suptitle_filename(dpm)

    # Hoeveel licht gaat er door beide gaten?
    hole_1 = hc.Apodizer(hc.evaluate_supersampled(hc.make_circular_aperture(dpm.side_hole_diameter, [0,dpm.hole_spacing]), dpm.focal_grid, dpm.oversampling))
    hole_0 = hc.Apodizer(hc.evaluate_supersampled(hc.make_circular_aperture(dpm.center_hole_diameter), dpm.focal_grid, dpm.oversampling))
    suptitle += f"\nintensity through holes: ({np.sum(hole_0(before_holes).intensity):.0f} , {np.sum(hole_1(before_holes).intensity):.0f})"
    
    
    fig.suptitle(suptitle)

    ax = fig.add_subplot(gs[0,0])
    ax.set_title('log10(intensity)\njust before the holes')
    img = hc.imshow_field(np.log10(before_holes.intensity), cmap='inferno', ax=ax)
    fig.colorbar(img, ax=ax)

    ax = fig.add_subplot(gs[1,0:2])
    ax.set_title("center slice")
    ymin = np.min(np.asarray(np.log10(center_slice)))
    ymax = np.max(np.asarray(np.log10(center_slice)))
    ax.axvline(-dpm.center_hole_diameter*0.5, ymin, ymax, c='gray')
    ax.axvline(+dpm.center_hole_diameter*0.5, ymin, ymax, c='gray')
    ax.axvline(dpm.hole_spacing-dpm.side_hole_diameter*0.5, ymin, ymax, c='gray')
    ax.axvline(dpm.hole_spacing+dpm.side_hole_diameter*0.5, ymin, ymax, c='gray')
    ax.plot(field.grid.y.reshape(field.shaped.shape)[:,0], np.log10(center_slice))
    
    ax = fig.add_subplot(gs[0,1])
    ax.set_title('log10(intensity)\njust after the holes')
    img = hc.imshow_field(np.log10(after_holes.intensity), cmap='inferno', ax=ax)
    fig.colorbar(img, ax=ax)

    ax = fig.add_subplot(gs[0,2])
    ax.set_title('interferogram')
    img = hc.imshow_field(wf_out.intensity, cmap="inferno", ax=ax)
    fig.colorbar(img, ax=ax)

    ax = fig.add_subplot(gs[1,2:4])
    ax.set_title("center slice (vertical)")
    centerslice_interferogram_y = wf_out.intensity.shaped[:, wf_out.intensity.shaped.shape[1]//2]
    ax.plot(wf_out.intensity.grid.y.reshape(wf_out.intensity.shaped.shape)[:,0], 
            centerslice_interferogram_y)

    ax = fig.add_subplot(gs[2,2:4])
    ax.set_title("center slice (horizontal)")
    centerslice_interferogram_x = wf_out.intensity.shaped[wf_out.intensity.shaped.shape[0]//2,:]
    ax.plot(wf_out.intensity.grid.x.reshape(wf_out.intensity.shaped.shape)[0,:], 
            centerslice_interferogram_x)

    ax = fig.add_subplot(gs[0,3])
    ax.set_title("log10(fft(interferogram))")
    img = ax.imshow(np.log10(np.abs(F)))
    fig.colorbar(img, ax=ax)

    if save:
        plt.savefig(f"images/scan_{filename}.png", dpi=450)
    if show:
        plt.show()
    plt.close()


def hele_dpm_doorlichten(dpm):
    wf_in = referencewavefront(dpm)

    after_grating = dpm.grating(wf_in)
    before_holes = dpm.lens1(after_grating) 
    after_holes = dpm.holes(before_holes)
    wf_out = dpm.lens2(after_holes)

    after_holes_back = dpm.lens2.backward(wf_out)
    before_holes_back = dpm.holes.backward(after_holes_back)
    after_grating_back = dpm.lens1.backward(before_holes_back)
    wf_in_back = dpm.grating.backward(after_grating_back)

    _fig, axes = plt.subplots(ncols=5, nrows=2, layout='compressed',figsize=(4*5,4*2))
    
    ax = axes[0,0]
    hc.imshow_field(wf_in.electric_field, ax=ax)
    ax.set_title("wf_in")
    ax = axes[0,1]
    hc.imshow_field(after_grating.electric_field, ax=ax)
    ax.set_title("after_grating")
    ax = axes[0,2]
    hc.imshow_field(before_holes.electric_field, ax=ax)
    ax.set_title("before_holes")
    ax = axes[0,3]
    hc.imshow_field(after_holes.electric_field, ax=ax)
    ax.set_title("after_holes")
    ax = axes[0,4]
    hc.imshow_field(wf_out.electric_field, ax=ax)
    ax.set_title("wf_out")

    ax = axes[1,0]
    hc.imshow_field(wf_in_back.electric_field, ax=ax)
    ax.set_title("wf_in_back")
    ax = axes[1,1]
    hc.imshow_field(after_grating_back.electric_field, ax=ax)
    ax.set_title("after_grating_back")
    ax = axes[1,2]
    hc.imshow_field(before_holes_back.electric_field, ax=ax)
    ax.set_title("before_holes_back")
    ax = axes[1,3]
    hc.imshow_field(after_holes_back.electric_field, ax=ax)
    ax.set_title("after_holes_back")
    ax = axes[1,4]
    hc.imshow_field(wf_out.electric_field, ax=ax)
    ax.set_title("wf_out")

    plt.show()

    field = (before_holes.electric_field.shaped)
    center = int(len(field)//2)
    diam = 20
    offset1 = 166
    offset2 = 0
    offset3 = -166
    field1 = np.asarray(field[offset1+center-diam+1:offset1+center+diam, center-diam+1:center+diam])
    field1 = hc.Field(field1.flatten(), hc.make_uniform_grid(field1.shape, 1))
    field2 = np.asarray(field[offset2+center-diam+1:offset2+center+diam, center-diam+1:center+diam])
    field2 = hc.Field(field2.flatten(), hc.make_uniform_grid(field2.shape, 1))
    field3 = np.asarray(field[offset3+center-diam+1:offset3+center+diam, center-diam+1:center+diam])
    field3 = hc.Field(field3.flatten(), hc.make_uniform_grid(field3.shape, 1))

    plt.figure()
    plt.subplot(1,3,1)
    hc.imshow_field(field1)
    plt.title("up")
    plt.subplot(1,3,2)
    hc.imshow_field(field2)
    plt.title("middle")
    plt.subplot(1,3,3)
    hc.imshow_field(field3)
    plt.title("down")
    plt.suptitle("The three spots just before the holes")
    plt.show()