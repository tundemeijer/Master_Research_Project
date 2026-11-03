# Simulating a diffraction phase microscope
#%% # DiffractionPhaseMicroscope class and other functions
import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from scipy.optimize import minimize
from tqdm import tqdm

from functions import imshow_intensity_and_phase, imshow_real_imaginary


class DiffractionPhaseMicroscope:

    def __init__(self, wavelength, grating_period, grating_amplitude, 
                 focal_length, extent_pupilgrid: float,
                 factor_spatialfilter_diameter=0.6,
                 gamma=4, factor_period_pixelpitch=5.88 # getal uit duim gezogen
                 ):
        self.factor_spatialfilter_diameter = factor_spatialfilter_diameter
        self.wavelength = wavelength
        self.factor_period_pixelpitch = factor_period_pixelpitch
        self.gamma = gamma
        oversampling=4
        f1, f2 = focal_length, focal_length
        pixelpitch = grating_period / self.factor_period_pixelpitch
        
        
        camera_diagonal = np.sqrt(2*extent_pupilgrid**2)
        pinhole_diameter = 2.44 * self.wavelength * f2 / (self.gamma * camera_diagonal)
        
        hole_spacing = self.wavelength * f1 / grating_period
        spatialfilter_diameter = hole_spacing * factor_spatialfilter_diameter

        extent_focalgrid_y = 2*hole_spacing + 1.5*spatialfilter_diameter
        extent_focalgrid_x = spatialfilter_diameter*1.5
        extent_focalgrid = np.array([extent_focalgrid_x, extent_focalgrid_y])
        dims_focalgrid = extent_focalgrid/pixelpitch
        dims_pupilgrid = np.array([extent_pupilgrid / pixelpitch, extent_pupilgrid / pixelpitch])
        
        # print("    Pupil grid:",dims_pupilgrid,"pixels")
        # print("    Focal grid:",dims_focalgrid,"pixels")

        hole_diameter_center = pinhole_diameter # put pinhole in the middle
        hole_diameter_side = spatialfilter_diameter
                
        self.oversampling = oversampling
        self.make_optical_elements(dims_pupilgrid, extent_pupilgrid,
                          dims_focalgrid, extent_focalgrid, f1, f2,
                          grating_period, grating_amplitude,
                          hole_diameter_side, hole_diameter_center, 
                          hole_spacing)
        
    def set_grating_period(self, grating_period):
        self.grating.period = grating_period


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

        # Maak de grating
        self.grating = hc.PhaseGrating(grating_period, grating_amplitude, orientation=0)
        # Deze kan veranderd worden

        # Pinhole and spatial filter
        self.make_holes(hole_diameter_side, hole_diameter_center, hole_spacing)
        # These can be changed with make_holes()


    def calculate_hole_spacing(self):
        return self.wavelength * self.lens1.focal_length / self.grating.period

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
        #imshow_intensity_and_phase(wf_in, title='Wavefront goes in:\n(pupil_grid)')
        
        # Propagate through the grating
        after_grating = self.grating.forward(wf_in)
        before_holes = self.lens1.forward(after_grating) 
        after_holes = self.holes.forward(before_holes)
        wf_out = self.lens2.forward(after_holes)

        #wf_out = self.lens2.forward(self.lens1.forward(wf_in))

        # imshow_intensity_and_phase(after_grating, title='After the grating:\n(pupil_grid)')
    
        # hc.imshow_field(np.log10(before_holes.intensity), cmap='inferno')
        # plt.title("log(intensity) just before the pinholes\n(focal_grid)")
        # plt.show()
        
        # hc.imshow_field(np.log10(after_holes.intensity), cmap='inferno')
        # plt.title("Immediately after the pinholes\n(focal_grid)")
        # plt.colorbar()
        # plt.show()
    
        # hc.imshow_field(wf_out.intensity, vmin=0, cmap="inferno")
        # plt.title("At the camera\n(pupil_grid)")
        # plt.show()
    
        return wf_out

    def backward(self, wf_out):
        '''
        Propagate a wavefront backward through the DPM
        '''
        after_holes = self.lens2.backward(wf_out)
        before_holes = self.holes.backward(after_holes)
        after_grating = self.lens1.backward(before_holes)
        wf_in = self.grating.backward(after_grating)

        #wf_out = self.lens1.backward(self.lens2.backward(wf_in))

        # Chop off stuff that should be out of view
        gat = hc.Apodizer(self.aperture)
        wf_in = gat(wf_in)
        
        # hc.imshow_field(np.log10(after_holes.intensity), cmap='inferno')
        # plt.title("Immediately after the pinholes\n(focal_grid)")
        # plt.colorbar()
        # plt.show()

        # hc.imshow_field(np.log10(before_holes.intensity), cmap='inferno')
        # plt.title("log(intensity) just before the pinholes\n(focal_grid)")
        # plt.show()

        # imshow_intensity_and_phase(after_grating, title='After the grating:\n(pupil_grid)')
        
        # imshow_intensity_and_phase(wf_in, title='Incoming wavefront according to backpropagation')

        return wf_in

def referencewavefront(dpm):
    # Make reference image
    wf_in_reference = hc.Wavefront(hc.Field(dpm.aperture, dpm.pupil_grid), dpm.wavelength)
    return wf_in_reference

def testwavefront(dpm, num_modes=7, a=.1): # was eerst 5 en .4
    # Image with different input phase
    zernike_basis = hc.make_zernike_basis(num_modes, D=(dpm.pupil_grid.delta * dpm.pupil_grid.dims)[0]*.8, grid=dpm.pupil_grid) # ModeBasis
    zernike_coefficients = np.ones(num_modes) * a
    phase = zernike_basis.transformation_matrix @ zernike_coefficients # ndarray
    input_phase = hc.Field(phase.flatten(), dpm.pupil_grid)

    wf_in = hc.Wavefront(dpm.aperture * np.exp(1j * input_phase), wavelength=dpm.wavelength)
    #wf_in = hc.Wavefront(dpm.aperture * np.abs(np.sqrt(input_phase+.6)), wavelength=dpm.wavelength)
    return wf_in

def get_suptitle_filename(dpm):
    str_period = f"{(dpm.grating.period*1e6):.2f}"
    str_pupil_grid = f"{(dpm.pupil_grid.delta[0]*1e6):.2f}"
    str_focal_grid = f"{(dpm.focal_grid.delta[0]*1e6):.2f}"
    str_wavelength = f"{(dpm.wavelength*1e6):.2f}"
    str_amplitude = str(np.round(dpm.grating._grating_amplitude,5))
    if len(str_amplitude) < 3:
        str_amplitude = str_amplitude[0]+'.0'
    suptitle = f"grating period: {str_period} um, grating amplitude: {str_amplitude}"
    suptitle += f"\nfocal length: {dpm.lens1.focal_length:.2f} m"
    suptitle += f"     |     extent pupil grid: {(dpm.pupil_grid.dims[0]*dpm.pupil_grid.delta[0]*1e6):.0f} um"
    suptitle += f"\nhole sizes: ({(dpm.center_hole_diameter*1e6):.2f}, {(dpm.side_hole_diameter*1e6):.0f}) um"
    suptitle += f"     |     spatialfilter_diameter = {dpm.factor_spatialfilter_diameter}*hole_spacing"
    suptitle += f"\ngamma={dpm.gamma}, factor_period_pixelpitch={dpm.factor_period_pixelpitch:.2f}"
    
    filename = f"period={str_period}_amplitude={str_amplitude}_focallength={dpm.lens1.focal_length:.2f}_extentpupilgrid={(dpm.pupil_grid.dims[0]*dpm.pupil_grid.delta[0]*1e6):.0f}_gamma={dpm.gamma}_factorpx={dpm.factor_period_pixelpitch:.2f}_factorsf={dpm.factor_spatialfilter_diameter:.2f}"
    
    return suptitle, filename

def scan(dpm, show=True):

    # Input wavefront
    wf_in = hc.Wavefront(hc.Field(dpm.aperture, dpm.pupil_grid), dpm.wavelength)

    # Through each component of the dpm
    after_grating = dpm.grating(wf_in)
    before_holes = dpm.lens1(after_grating) 
    after_holes = dpm.holes(before_holes)
    wf_out_reference = dpm.lens2(after_holes)

    # Hoeveel licht gaat er door beide gaten?
    hole_1 = hc.Apodizer(hc.evaluate_supersampled(hc.make_circular_aperture(dpm.side_hole_diameter, [0,dpm.hole_spacing]), dpm.focal_grid, dpm.oversampling))
    hole_0 = hc.Apodizer(hc.evaluate_supersampled(hc.make_circular_aperture(dpm.center_hole_diameter), dpm.focal_grid, dpm.oversampling))
    
    interferogram = np.asarray((wf_out_reference.intensity).shaped)
    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(interferogram)))

    str_period = f"{(dpm.grating.period*1e6):.2f}"
    str_pupil_grid = f"{(dpm.pupil_grid.delta[0]*1e6):.2f}"
    str_focal_grid = f"{(dpm.focal_grid.delta[0]*1e6):.2f}"
    str_wavelength = f"{(dpm.wavelength*1e6):.2f}"
    str_amplitude = str(np.round(dpm.grating._grating_amplitude,5))
    if len(str_amplitude) < 3:
        str_amplitude = str_amplitude[0]+'.0'
    suptitle = f"grating period: {str_period} um"
    suptitle += f"\npupil grid: {dpm.pupil_grid.dims[0]}px at {str_pupil_grid}um/px ({(dpm.pupil_grid.dims[0]*dpm.pupil_grid.delta[0]*1e6)} um)"# (factor {(dpm.grating.period / dpm.pupil_grid.delta[0]):.2f})"
    suptitle += f"\nfocal grid: {dpm.focal_grid.dims[1]}px at {str_focal_grid} um/px ({(dpm.focal_grid.dims[1]*dpm.focal_grid.delta[1]*1e6)} um)"
    
    # Examine center slice just before the holes
    field = before_holes.intensity
    center_slice = field.shaped[:, field.shaped.shape[1]//2]
    
    # fig, axes = plt.subplots(ncols=2, layout='compressed',figsize=(9,3), width_ratios=(1,6))
        
    # axes[0].set_title('log10(intensity)\njust before the pinholes')
    # img = hc.imshow_field(np.log10(before_holes.intensity), vmin=-15, vmax=4.2, cmap='inferno', ax=axes[0])
    # fig.colorbar(img, ax=axes[0])
    
    # axes[1].set_title("center slice")
    # axes[1].plot(field.grid.y.reshape(field.shaped.shape)[:,0], np.log10(center_slice))
    # axes[1].set_ylim(-8.2, 4.2)

    # fig.suptitle(suptitle)
    # plt.savefig(f"images/centerslice/centerslice_period={str_period}_pupilgrid={str_pupil_grid}_focalgrid={str_focal_grid}_wavelength={str_wavelength}.png", dpi=450)
#     if show:
#         plt.show()
    # plt.close()


    fig = plt.figure(figsize=(14,7),layout='compressed')
    gs = gridspec.GridSpec(3, 4, figure=fig, 
                           width_ratios=[1,1,2,2],
                           height_ratios=[3,1,1])

    suptitle, filename = get_suptitle_filename(dpm)

    suptitle += f"\nintensity through holes: ({np.sum(hole_0(before_holes).intensity):.0f} , {np.sum(hole_1(before_holes).intensity):.0f})"
    
    
    fig.suptitle(suptitle)

    ax = fig.add_subplot(gs[0,0])
    ax.set_title('log10(intensity)\njust before the holes')
    img = hc.imshow_field(np.log10(before_holes.intensity), vmin=-15, vmax=4.2, cmap='inferno', ax=ax)
    fig.colorbar(img, ax=ax)

    ax = fig.add_subplot(gs[1,0:2])
    ax.set_title("center slice")
    ax.axvline(dpm.hole_spacing-dpm.side_hole_diameter*0.5, -8.2, 4.2, c='gray')
    ax.axvline(dpm.hole_spacing+dpm.side_hole_diameter*0.5, -8.2, 4.2, c='gray')
    ax.plot(field.grid.y.reshape(field.shaped.shape)[:,0], np.log10(center_slice))
    ax.set_ylim(-8.2, 4.2)

    ax = fig.add_subplot(gs[0,1])
    ax.set_title('log10(intensity)\njust after the holes')
    img = hc.imshow_field(np.log10(after_holes.intensity), cmap='inferno', ax=ax)
    fig.colorbar(img, ax=ax)

    ax = fig.add_subplot(gs[0,2])
    ax.set_title('interferogram')
    img = hc.imshow_field(wf_out_reference.intensity, vmin=0, vmax=0.35, cmap="inferno", ax=ax)
    fig.colorbar(img, ax=ax)

    ax = fig.add_subplot(gs[1,2:4])
    ax.set_title("center slice (vertical)")
    centerslice_interferogram_y = wf_out_reference.intensity.shaped[:, wf_out_reference.intensity.shaped.shape[1]//2]
    ax.plot(wf_out_reference.intensity.grid.y.reshape(wf_out_reference.intensity.shaped.shape)[:,0], 
            centerslice_interferogram_y)
    ax.set_ylim(0, 0.35)

    ax = fig.add_subplot(gs[2,2:4])
    ax.set_title("center slice (horizontal)")
    centerslice_interferogram_x = wf_out_reference.intensity.shaped[wf_out_reference.intensity.shaped.shape[0]//2,:]
    ax.plot(wf_out_reference.intensity.grid.x.reshape(wf_out_reference.intensity.shaped.shape)[0,:], 
            centerslice_interferogram_x)
    ax.set_ylim(0, 0.35)

    ax = fig.add_subplot(gs[0,3])
    ax.set_title("log10(fft(interferogram))")
    img = ax.imshow(np.log10(np.abs(F)), vmin=-15, vmax=5)
    fig.colorbar(img, ax=ax)

    plt.savefig(f"images/scan_{filename}.png", dpi=450)
    if show:
        plt.show()
    plt.close()

gamma = 4
wavelength = 1e-6
grating_amplitude = 1 # hoogte pieken en dalen in interferogram
f = .05
extent_pupilgrid = 3000e-6 
factor_period_pixelpitch = 21.4 #5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
grating_period = 42e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
                                     f, extent_pupilgrid, 
                                     gamma=gamma, 
                                     factor_period_pixelpitch=factor_period_pixelpitch,
                                     factor_spatialfilter_diameter=0.6)


# %% # Phase reconstruction with back propagation

def phase_reconstruction_nonlinear(initial_guess, measurement, dpm, N, true_wf_in, show=True):
    ''' 
    In:
        initial_guess : OldStyleField
        measurement : 
        dpm : DiffractionPhaseMicroscope
    Out: 
        guess: Field
    '''
    guess = initial_guess
    # imshow_intensity_and_phase(guess, title='Guess 0')

    suptitle, filename = get_suptitle_filename(dpm)

    errors = []

    weights = np.ones_like(measurement)
    learning_rate = 1
    
    for i in tqdm(range(1,N+1)):
        Eout = dpm.forward(hc.Wavefront(guess, dpm.wavelength)).electric_field
        I = np.abs(Eout)**2 
        
        # Cost function
        def costfunction(guess, measurement, weights):
            Eout = dpm.forward(hc.Wavefront(guess, dpm.wavelength)).electric_field
            I = np.abs(Eout)**2
            J = weights * (measurement - I)**2
            return np.sum(J)

        J = costfunction(guess, measurement, weights)
        errors.append(J)
        if J < 1e-3:
            return guess, errors

        dI = -2 * weights * (measurement - I) # Gradient of cost function
        dEout = 2 * dI * Eout # Gradient of output electric field

        dEin = dpm.backward(hc.Wavefront(dEout, dpm.wavelength)).electric_field
        #imshow_real_imaginary(dEin, title=f"dEin ({i})")
        # hc.imshow_field(dEin, cmap='inferno')
        # plt.title(f"dEin ({i})")
        # plt.show()

        def func_lr(lr, guess, dEin):
            out = dpm.forward(hc.Wavefront(guess - lr * dEin, dpm.wavelength))
            return np.sum(out.intensity)
        
        learning_rate_test = minimize(fun=lambda x: costfunction(guess - x * dEin, measurement, weights), x0=learning_rate)
        print(learning_rate_test)
        learning_rate = learning_rate_test.x

        guess = guess - dEin * learning_rate
        # imshow_intensity_and_phase(guess, title=f'Reconstructed wavefront (guess {i})', 
        #                            vmaxp=None)
        # diff = guess - true_wf_in.electric_field 
        # imshow_intensity_and_phase(diff, title=f"Remaining difference between input wavefront and reconstructed wavefront (guess {i})",
        #                           vmaxp=None)
        
        # if i==N or (i%10 == 0):
        #     imshow_intensity_and_phase(guess, title=f'Reconstructed wavefront (guess {i})', filename=f"images/nonlinear_guess{i}_"+filename+".png",
        #                                show=show, vmaxp=None)
        #     imshow_intensity_and_phase(diff, title=f"Remaining difference between input wavefront and reconstructed wavefront (guess {i})", filename=f"images/nonlinear_difference_guess{i}_"+filename+".png",
        #                                vmaxp=None, show=show)


        # Phase gradient only
        # da = dEin
        # dPh = np.imag(da * np.conjugate(guess))
        # phase = np.angle(guess) - learning_rate * dPh
        # guess = np.abs(guess) * np.exp(1j * phase)
        # imshow_intensity_and_phase(guess, title=f'Reconstructed wavefront (guess {i})', 
        #                                 vmaxp=None)


    return guess, errors


suptitle, filename = get_suptitle_filename(dpm)

wf_in = testwavefront(dpm)#, 10, .1)
phase = np.angle(wf_in.electric_field) *0.8
wf_in = np.abs(wf_in.electric_field) * np.exp(1j * phase)
wf_in = hc.Wavefront(wf_in, dpm.wavelength)
#imshow_intensity_and_phase(wf_in, title="Input wavefront")

#%%
wf_out = dpm.forward(testwavefront(dpm))
guess = wf_in.electric_field
guess = referencewavefront(dpm).electric_field

#imshow_intensity_and_phase(wf_in.electric_field - guess, title="wf_in - first_guess")

N=10
result, errors = phase_reconstruction_nonlinear(guess, wf_out.intensity, dpm, N=N, true_wf_in=wf_in, show=True)

imshow_intensity_and_phase(result, title=f'Reconstructed wavefront (guess {N})')

plt.plot(np.log10(errors))
plt.title("Loss function(reconstruction, actual wavefront)")
#plt.savefig("images/errors_guess=correcteinput.png")
plt.ylabel("weights * (d - I)**2")
plt.xlabel("Iterations")
plt.show()
plt.close()


# %%



# %% # Parameter scan voor nonlinear reconstruction
gamma = 4
wavelength = 1e-6
grating_amplitude = 1 # hoogte pieken en dalen in interferogram
f = .05
extent_pupilgrid = 3000e-6 
factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
grating_period = 27.5e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

def test_nonlinear_reconstruction(dpm, name_variable):
    wf_in = testwavefront(dpm)
    wf_out = dpm.forward(testwavefront(dpm))
    guess = hc.Field(dpm.aperture, dpm.pupil_grid) # first guess
    scan(dpm, show=False)
    suptitle, filename = get_suptitle_filename(dpm)
    result = phase_reconstruction_nonlinear(guess, wf_out.intensity, dpm, N=10, show=False)
    imshow_intensity_and_phase(result - wf_in.electric_field, title=f"Remaining difference betweeen input wavefront and reconstructed wavefront\n{suptitle}",
                               filename="images/nonlinear_difference_"+name_variable+"_"+filename+".png", vminI=0, vmaxI=1, show=False)
    


# for grating_period_temp in np.arange(25e-6, 30.1e-6, 1e-6):
#     print("grating_period =", grating_period_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period_temp, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm)
# for f_temp in np.arange(0.02, 0.091, 0.01):
#     print("f =", f_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f_temp, extent_pupilgrid, 
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm)
# for extent_pupilgrid_temp in np.arange(1500e-6, 4000e-6, 500e-6):
#     print("extent_pupilgrid =", extent_pupilgrid_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid_temp, 
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm)

# for gamma_temp in [1,2,3,4,5,6]:
#     print("gamma =", gamma_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      gamma=gamma_temp, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm)
# for factor_period_pixelpitch_temp in np.arange(4.13, 6.13, 0.1):
#     print("factor_period_pixelpitch =", factor_period_pixelpitch_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch_temp)
#     test_nonlinear_reconstruction(dpm)
# for factor_spatialfilter_diameter_temp in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
#     variable = "factor_spatialfilter_diameter"
#     print(variable, "=", factor_spatialfilter_diameter_temp)
#     dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      factor_spatialfilter_diameter=factor_spatialfilter_diameter_temp,
#                                      gamma=gamma, factor_period_pixelpitch=factor_period_pixelpitch)
#     test_nonlinear_reconstruction(dpm, variable)


# %% # Phase reconstruction with Fourier transform

def phase_reconstruction_fourier_fringe_analysis(interferogram, diameter, offset):
    '''
    In:
        interferogram  --  Field or numpy array
        diameter  --  integer, size of the sidelobe
        offset  --  integer, distance from the center to the sidelobe
    '''

    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(interferogram)))
    mask = np.asarray(hc.evaluate_supersampled(hc.make_circular_aperture(diameter, [0, offset]),
                                               grid=hc.make_uniform_grid(F.shape, F.shape[0]), 
                                               oversampling=2).shaped)
    F_sideband = F*mask
    F_centered = np.roll(F_sideband,shift=(-offset,0),axis=(0,1))

    plt.imshow(np.log10(np.abs(F)))
    plt.title("log10(fft(interferogram))")
    plt.show()
    # Show what's happening
    # ncols = 2
    # fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(3*ncols,3))
    # axes[0].set_title('Not centered')
    # axes[0].imshow(np.log10(np.abs(F_sideband)))
    # axes[1].set_title('Centered')
    # axes[1].imshow(np.log10(np.abs(F_centered)))
    # plt.show()

    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F_centered)))


# gamma = 4
# wavelength = 1e-6
# grating_amplitude = 1 # hoogte pieken en dalen in interferogram
# f = .05
# extent_pupilgrid = 3000e-6 
# factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
# grating_period = 42e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

# dpm = DiffractionPhaseMicroscope(wavelength, grating_period, grating_amplitude, 
#                                      f, extent_pupilgrid, 
#                                      gamma=gamma, 
#                                      factor_period_pixelpitch=factor_period_pixelpitch,
#                                      factor_spatialfilter_diameter=0.6)

# imshow_intensity_and_phase(testwavefront(dpm))
# scan(dpm)

# wf_out_reference = dpm.forward(referencewavefront(dpm))
# wf_out = dpm.forward(testwavefront(dpm))
# wf_out_netjes = wf_out.intensity - wf_out_reference.intensity

# offset = (dpm.pupil_grid.delta*dpm.pupil_grid.dims)[0] / dpm.grating.period
# werkt = phase_reconstruction_fourier_fringe_analysis(np.asarray(wf_out_netjes.shaped), offset*dpm.factor_spatialfilter_diameter, offset)

# imshow_intensity_and_phase(werkt, title="Reconstructed wavefront using Fourier transform")


