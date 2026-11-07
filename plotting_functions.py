#%%
import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np


def get_suptitle_filename(dpm):
    '''
    In:
        dpm     ScalarDPM object
    '''
    str_period = f"{(dpm.grating.period*1e6):.2f}"
    str_amplitude = str(np.round(dpm.grating._grating_amplitude,5))
    if len(str_amplitude) < 3:
        str_amplitude = str_amplitude[0]+'.0'
    suptitle = f"grating period: {str_period} um, grating amplitude: {str_amplitude}"
    suptitle += f"\nfocal length: {dpm.lens1.focal_length:.2f} m"
    suptitle += f"     |     extent pupil grid: {(dpm.pupil_grid.dims[0]*dpm.pupil_grid.delta[0]*1e6):.0f} um"
    suptitle += f"\nhole sizes: ({(dpm.center_hole_diameter*1e6):.2f}, {(dpm.side_hole_diameter*1e6):.0f}) um"
    #suptitle += f"     |     spatialfilter_diameter = {dpm.factor_spatialfilter_diameter}*hole_spacing"
    #suptitle += f"\ngamma={dpm.gamma}, factor_period_pixelpitch={dpm.factor_period_pixelpitch:.2f}"
    
    #filename = f"period={str_period}_amplitude={str_amplitude}_focallength={dpm.lens1.focal_length:.2f}_extentpupilgrid={(dpm.pupil_grid.dims[0]*dpm.pupil_grid.delta[0]*1e6):.0f}_gamma={dpm.gamma}_factorpx={dpm.factor_period_pixelpitch:.2f}_factorsf={dpm.factor_spatialfilter_diameter:.2f}"
    filename = f"period={str_period}_amplitude={str_amplitude}_focallength={dpm.lens1.focal_length:.2f}_extentpupilgrid={(dpm.pupil_grid.dims[0]*dpm.pupil_grid.delta[0]*1e6):.0f}"
        
    return suptitle, filename


def imshow_waveplate_effect(wavefront_in, waveplate):
    '''
    Show the effect that a waveplate has on the Stokes vector of an incoming wavefront.
    In: 
        wavefront_in: a polarized HCIPy wavefront
        waveplate: a HCIPy LinearRetarder object, like HalfWaveplate or QuarterWaveplate
    '''
    wavefront_out = waveplate(wavefront_in)

    fig, axes = plt.subplots(2,4, figsize=(8,4))

    I_max = wavefront_in.I.max()
    for ax in axes:
        for a in ax:
            a.axis('off')
    
    axes[0,0].set_title('I')
    ax = hc.imshow_field(wavefront_in.I, cmap='inferno', ax=axes[0,0])
    fig.colorbar(ax, fraction=0.046, pad=0.04)
    
    axes[0,1].set_title('Q')
    ax = hc.imshow_field(wavefront_in.Q, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[0,1])
    fig.colorbar(ax, fraction=0.046, pad=0.04)

    axes[1,0].set_title('U')
    ax = hc.imshow_field(wavefront_in.U, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[1,0])
    fig.colorbar(ax, fraction=0.046, pad=0.04)
    
    axes[1,1].set_title('V')
    ax = hc.imshow_field(wavefront_in.V, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[1,1])
    fig.colorbar(ax, fraction=0.046, pad=0.04)


    axes[0,2].set_title('I')
    ax = hc.imshow_field(wavefront_out.I, cmap='inferno', ax=axes[0,2])
    fig.colorbar(ax, fraction=0.046, pad=0.04)
    
    axes[0,3].set_title('Q')
    ax = hc.imshow_field(wavefront_out.Q, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[0,3])
    fig.colorbar(ax, fraction=0.046, pad=0.04)
    
    axes[1,2].set_title('U')
    ax = hc.imshow_field(wavefront_out.U, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[1,2])
    fig.colorbar(ax, fraction=0.046, pad=0.04)
    
    axes[1,3].set_title('V')
    ax = hc.imshow_field(wavefront_out.V, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[1,3])
    fig.colorbar(ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"Wavefront before and after {waveplate.__class__.__name__} with fast axis orientation {np.round(waveplate.fast_axis_orientation/np.pi,3)}pi")

    plt.show()


def imshow_stokes_vector(wavefront, title="", filename="", show=True):
    '''
    In:
        wavefront : any Wavefront object, polarized or not
    '''
    if not wavefront.__class__.__name__ == "Wavefront":
        raise TypeError(
            "Input must be a Wavefront, not "+str(wavefront.__class__.__name__)
        )
    I_max = wavefront.I.max()

    plt.subplot(2, 2, 1)
    plt.title('I')
    hc.imshow_field(wavefront.I, cmap='inferno')
    plt.colorbar()

    plt.subplot(2, 2, 2)
    plt.title('Q')
    hc.imshow_field(wavefront.Q, cmap='RdBu', vmin=-I_max, vmax=I_max)
    plt.colorbar()

    plt.subplot(2, 2, 3)
    plt.title('U')
    hc.imshow_field(wavefront.U, cmap='RdBu', vmin=-I_max, vmax=I_max)
    plt.colorbar()

    plt.subplot(2, 2, 4)
    plt.title('V')
    hc.imshow_field(wavefront.V, cmap='RdBu', vmin=-I_max, vmax=I_max)
    plt.colorbar()

    plt.suptitle(title)
    if filename:
        plt.savefig(filename, dpi=450)
    if show:
        plt.show()
    plt.show()


def imshow_jones_vector_ndarray(field, title="", filename="", show=True,
                        vmin=None, vmax=None):
    '''
    field : must be fully polarized
    '''
    if len(field) != 2:
        raise TypeError(
            "Input Field must be fully polarized"
        )
    field_x, field_y = np.flip(field, axis=1)
    Rx = np.real(field_x)
    Ry = np.real(field_y)
    Ix = np.imag(field_x)
    Iy = np.imag(field_y)
    if not vmin:
        vmin = np.min([Rx, Ry, Ix, Iy])
    if not vmax:
        vmax = np.max([Rx, Ry, Ix, Iy])

    fig, axes = plt.subplots(ncols=2, nrows=2, layout='compressed',figsize=(6,6))

    axes[0,0].set_title('Real (x)')
    img = axes[0,0].imshow(Rx, cmap='inferno', vmin=vmin, vmax=vmax)
    fig.colorbar(img, ax=axes[0,0])

    axes[0,1].set_title('Imaginary (x)')
    img = axes[0,1].imshow(Ix, cmap='inferno', vmin=vmin, vmax=vmax)
    fig.colorbar(img, ax=axes[0,1])


    axes[1,0].set_title('Real (y)')
    img = axes[1,0].imshow(Ry, cmap='inferno', vmin=vmin, vmax=vmax)
    fig.colorbar(img, ax=axes[1,0])

    axes[1,1].set_title('Imaginary (y)')
    img = axes[1,1].imshow(Iy, cmap='inferno', vmin=vmin, vmax=vmax)
    fig.colorbar(img, ax=axes[1,1])

    plt.suptitle(title)
    if filename:
        plt.savefig(filename, dpi=450)
    if show:
        plt.show()
    plt.close()

def imshow_jones_vector_field(field, title="", filename="", show=True,
                        vmin=None, vmax=None):
    '''
    field : must be fully polarized
    '''
    if field.__class__.__name__ == "Wavefront":
        if field.is_partially_polarized or (not field.is_polarized):
            raise TypeError(
                "Input Field must be fully polarized"
            )
        field = field.electric_field
    if (len(field) != 2) or (not len(field.shape) == 2):
        raise TypeError(
            "Input Field must be fully polarized"
        )
    field_x, field_y = field
    Rx = np.real(field_x)
    Ry = np.real(field_y)
    Ix = np.imag(field_x)
    Iy = np.imag(field_y)
    if not vmin:
        vmin = np.min([Rx, Ry, Ix, Iy])
    if not vmax:
        vmax = np.max([Rx, Ry, Ix, Iy])

    fig, axes = plt.subplots(ncols=2, nrows=2, layout='compressed',figsize=(6,6))

    axes[0,0].set_title('Real (x)')
    img = hc.imshow_field(Rx, cmap='inferno', vmin=vmin, vmax=vmax, ax=axes[0,0])
    fig.colorbar(img, ax=axes[0,0])

    axes[0,1].set_title('Imaginary (x)')
    img = hc.imshow_field(Ix, cmap='inferno', vmin=vmin, vmax=vmax, ax=axes[0,1])
    fig.colorbar(img, ax=axes[0,1])


    axes[1,0].set_title('Real (y)')
    img = hc.imshow_field(Ry, cmap='inferno', vmin=vmin, vmax=vmax, ax=axes[1,0])
    fig.colorbar(img, ax=axes[1,0])

    axes[1,1].set_title('Imaginary (y)')
    img = hc.imshow_field(Iy, cmap='inferno', vmin=vmin, vmax=vmax, ax=axes[1,1])
    fig.colorbar(img, ax=axes[1,1])

    plt.suptitle(title)
    if filename:
        plt.savefig(filename, dpi=450)
    if show:
        plt.show()
    plt.close()

def imshow_jones_vector(field, title="", filename="", show=True, 
                               vmin=None, vmax=None):
    '''
    Plot intensity and phase of an unpolarized Wavefront or Field
    '''
    if field.__class__.__name__ in ["OldStyleField", "Wavefront"]:
        return imshow_jones_vector_field(field, title, filename, show, vmin, vmax)
    elif field.__class__.__name__ == "ndarray" and (field.dtype == "complex128"):
        return imshow_jones_vector_ndarray(field, title, filename, show, vmin, vmax)

    else:
        raise NotImplementedError(
            "This function does not currently support that type of input"
        )


def imshow_amplitude_and_phase_wavefront(wf, title="", filename="", show=True, 
                                         vminI=None, vmaxI=None, vmaxp=None):
    '''
    Plot intensity and phase of a Wavefront
    Niet echt getest voor partially polarized light
    '''    
    ncols = 2
    nrows = 1
    if wf.is_partially_polarized:
        nrows = 4
    elif wf.is_polarized:
        nrows = 2
    
    if not vmaxp:
        vmaxp = np.max(np.abs(wf.phase))
    vminp = -vmaxp

    fig, axes = plt.subplots(ncols=ncols, nrows=nrows, layout='compressed',figsize=(4*ncols,4*nrows))
        
    if wf.is_partially_polarized:
        axes[0,0].set_title('Amplitude (1)')
        img = hc.imshow_field(wf.amplitude[0,0], vmin=vminI, vmax=vmaxI, cmap='inferno', ax=axes[0,0])
        fig.colorbar(img, ax=axes[0,0])
        axes[1,0].set_title('Amplitude (2)')
        img = hc.imshow_field(wf.amplitude[1,0], vmin=vminI, vmax=vmaxI, cmap='inferno', ax=axes[1,0])
        fig.colorbar(img, ax=axes[1,0])
        axes[2,0].set_title('Amplitude (3)')
        img = hc.imshow_field(wf.amplitude[0,1], vmin=vminI, vmax=vmaxI, cmap='inferno', ax=axes[2,0])
        fig.colorbar(img, ax=axes[2,0])
        axes[3,0].set_title('Amplitude (4)')
        img = hc.imshow_field(wf.amplitude[1,1], vmin=vminI, vmax=vmaxI, cmap='inferno', ax=axes[3,0])
        fig.colorbar(img, ax=axes[3,0])

        axes[0,1].set_title('Phase (1)')
        img = hc.imshow_field(wf.phase[0,0], vmin=vminp, vmax=vmaxp, cmap='RdBu', ax=axes[0,1])
        fig.colorbar(img, ax=axes[0,1])
        axes[1,1].set_title('Phase (2)')
        img = hc.imshow_field(wf.phase[0,1], vmin=vminp, vmax=vmaxp, cmap='RdBu', ax=axes[1,1])
        fig.colorbar(img, ax=axes[1,1])
        axes[2,1].set_title('Phase (3)')
        img = hc.imshow_field(wf.phase[1,0], vmin=vminp, vmax=vmaxp, cmap='RdBu', ax=axes[2,1])
        fig.colorbar(img, ax=axes[2,1])
        axes[3,1].set_title('Phase (4)')
        img = hc.imshow_field(wf.phase[1,1], vmin=vminp, vmax=vmaxp, cmap='RdBu', ax=axes[3,1])
        fig.colorbar(img, ax=axes[3,1])

    elif wf.is_polarized:
        axes[0,0].set_title('Amplitude (x)')
        img = hc.imshow_field(wf.amplitude[0], vmin=vminI, vmax=vmaxI, cmap='inferno', ax=axes[0,0])
        fig.colorbar(img, ax=axes[0,0])
        axes[1,0].set_title('Amplitude (y)')
        img = hc.imshow_field(wf.amplitude[1], vmin=vminI, vmax=vmaxI, cmap='inferno', ax=axes[1,0])
        fig.colorbar(img, ax=axes[1,0])

        axes[0,1].set_title('Phase (x)')
        img = hc.imshow_field(wf.phase[0], vmin=vminp, vmax=vmaxp, cmap='RdBu', ax=axes[0,1])
        fig.colorbar(img, ax=axes[0,1])
        axes[1,1].set_title('Phase (y)')
        img = hc.imshow_field(wf.phase[1], vmin=vminp, vmax=vmaxp, cmap='RdBu', ax=axes[1,1])
        fig.colorbar(img, ax=axes[1,1])
    else:
        axes[0].set_title('Amplitude')
        img = hc.imshow_field((wf.amplitude), vmin=vminI, vmax=vmaxI, cmap='inferno', ax=axes[0])
        fig.colorbar(img, ax=axes[0])
        phase = wf.phase
        axes[1].set_title('Phase')
        img = hc.imshow_field(phase, vmin=vminp, vmax=vmaxp, cmap='RdBu', ax=axes[1])
        fig.colorbar(img, ax=axes[1])

    plt.suptitle(title)
    if filename:
        plt.savefig(filename, dpi=450)
    if show:
        plt.show()
    plt.close()

def imshow_amplitude_and_phase_field(field, title="", filename="", show=True, 
                                              vminI=None, vmaxI=None, vmaxp=None):
    '''
    Plot intensity and phase of an electric field, given as an OldStyleField object
    '''
    if field.__class__.__name__ == "Wavefront":
        if field.is_polarized:
            raise NotImplementedError (
                "Deze werkt vooralsnog alleen voor niet-gepolariseerde velden"
            )
        field = field.electric_field
    if len(field.shape) != 1:
        raise NotImplementedError (
            "Deze werkt vooralsnog alleen voor niet-gepolariseerde velden"
        )
    ncols = 2
    fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(4*ncols,4))

    axes[0].set_title('Intensity')
    img = hc.imshow_field(np.abs(field)**2, vmin=vminI, vmax=vmaxI, cmap='inferno', ax=axes[0])
    fig.colorbar(img, ax=axes[0])

    phase = np.angle(field)
    if not vmaxp:
        vmaxp = np.max(np.abs(phase))
    vminp = -vmaxp

    axes[1].set_title('Phase')
    img = hc.imshow_field(phase, vmin=vminp, vmax=vmaxp, cmap='RdBu', ax=axes[1])
    fig.colorbar(img, ax=axes[1])

    plt.suptitle(title)
    if filename:
        plt.savefig(filename, dpi=450)
    if show:
        plt.show()
    plt.close()

def imshow_amplitude_and_phase_ndarray(field, title="", filename="", show=True, 
                                                  vminI=None, vmaxI=None, vmaxp=None):
    '''
    Plot intensity and phase of an electric field, given as a complex numpy array
    '''
    if len(field.shape) != 2:
        raise NotImplementedError (
            "Deze werkt vooralsnog alleen voor niet-gepolariseerde velden"
        )
    field = np.flip(field, axis=0)
    ncols = 2
    fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(4*ncols,4))

    axes[0].set_title('Intensity')
    img = axes[0].imshow(np.abs(field)**2, vmin=vminI, vmax=vmaxI, cmap='inferno')
    fig.colorbar(img, ax=axes[0])

    phase = np.angle(field)
    if not vmaxp:
        vmaxp = np.max(np.abs(phase))
    vminp = -vmaxp
    
    axes[1].set_title('Phase')
    if field.dtype == "complex128":
        img = axes[1].imshow(phase, vmin=vminp, vmax=vmaxp, cmap='RdBu')
        fig.colorbar(img, ax=axes[1])

    plt.suptitle(title)
    if filename:
        plt.savefig(filename, dpi=450)
    if show:
        plt.show()
    plt.close()

def imshow_amplitude_and_phase(field, title="", filename="", show=True, 
                               vminI=None, vmaxI=None, vmaxp=None):
    '''
    Plot intensity and phase of a Wavefront or Field
    '''
    if field.__class__.__name__ == "Wavefront":
        return imshow_amplitude_and_phase_wavefront(field, title, filename, show, vminI, vmaxI, vmaxp)
    elif field.__class__.__name__ == "OldStyleField":
        return imshow_amplitude_and_phase_field(field, title, filename, show, vminI, vmaxI, vmaxp)
    elif field.__class__.__name__ == "ndarray" and (field.dtype == "complex128" or field.dtype == "float64"):
        return imshow_amplitude_and_phase_ndarray(field, title, filename, show, vminI, vmaxI, vmaxp)

    else:
        raise NotImplementedError(
            "This function does not currently support that type of input"
        )

def imshow_intensity_and_phase(field, title="", filename="", show=True, 
                               vminI=None, vmaxI=None, vmaxp=None):
    return imshow_amplitude_and_phase(field, title="", filename="", show=True, 
                               vminI=None, vmaxI=None, vmaxp=None)

def imshow_real_imaginary_ndarray(field, title="", filename="", show=True,
                          vminI=None, vmaxI=None, vmaxp=None):
    '''
    Plot the real and imaginary parts of a complex numpy array
    '''
    if (not len(field.shape) == 2):
        raise TypeError(
            "Input Field must be unpolarized"
        )
    field = np.flip(field, axis=0)
    ncols = 2
    fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(4*ncols,4))

    axes[0].set_title('Real')
    img = axes[0].imshow(np.real(field), cmap='inferno', vmin=vminI, vmax=vmaxI)
    fig.colorbar(img, ax=axes[0])

    axes[1].set_title('Imaginary')
    img = axes[1].imshow(np.imag(field), cmap='inferno')
    fig.colorbar(img, ax=axes[1])

    plt.suptitle(title)
    if filename:
        plt.savefig(filename, dpi=450)
    if show:
        plt.show()
    plt.close()

def imshow_real_imaginary_field(field, title="", filename="", show=True,
                          vmin=None, vmax=None):
    '''
    Plot the real and imaginary parts of an unpolarized Field or Wavefront
    '''
    if field.__class__.__name__ == "Wavefront":
        if field.is_polarized:
            raise TypeError(
                "Input Field must be unpolarized"
            )
        field = field.electric_field
    field = field.shaped
    if (len(field) != 2) or (not len(field.shape) == 2):
        raise TypeError(
            "Input Field must be unpolarized"
        )
    ncols = 2
    fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(4*ncols,4))

    axes[0].set_title('Real')
    img = hc.imshow_field(np.real(field), cmap='inferno', vmin=vmin, vmax=vmax, ax=axes[0])
    fig.colorbar(img, ax=axes[0])

    axes[1].set_title('Imaginary')
    img = hc.imshow_field(np.imag(field), cmap='inferno', ax=axes[1])
    fig.colorbar(img, ax=axes[1])

    plt.suptitle(title)
    if filename:
        plt.savefig(filename, dpi=450)
    if show:
        plt.show()
    plt.close()

def imshow_real_imaginary(field, title="", filename="", show=True, 
                               vmin=None, vmax=None):
    '''
    Plot intensity and phase of an unpolarized Wavefront or Field
    '''
    if field.__class__.__name__ in ["Wavefront", "OldStyleField"]:
        return imshow_real_imaginary_field(field, title, filename, show, vmin, vmax)
    elif field.__class__.__name__ == "ndarray" and (field.dtype == "complex128"):
        return imshow_real_imaginary_ndarray(field, title, filename, show, vmin, vmax)

    else:
        raise NotImplementedError(
            "This function does not currently support that type of input"
        )



if __name__ == '__main__':
    from diffractionphasemicroscope import make_scalar_dpm
    from functions import letterwavefront
    gamma = 4
    wavelength = 1e-6
    grating_amplitude = 1 # hoogte pieken en dalen in interferogram
    f = .05
    extent_pupilgrid = 3000e-6 
    factor_period_pixelpitch = 5.88 # aantal pixels in fourier domein, daarmee ook 'zoom'
    grating_period = 100e-6 # aantal pixels in fourier domein, maar niet de 'zoom'

    dpm = make_scalar_dpm(wavelength, grating_period, grating_amplitude, 
                    f, extent_pupilgrid, 
                    gamma=gamma, 
                    factor_period_pixelpitch=factor_period_pixelpitch,
                    factor_spatialfilter_diameter=0.6)

    # Volledig gepolariseerd wavefront
    wf_pol = letterwavefront(dpm, polarized=True)
    field_pol = wf_pol.electric_field
    arr_pol = np.asarray(field_pol.shaped)

    # Ongepolariseerd wavefront
    wf_scalar = letterwavefront(dpm, polarized=False)
    field_scalar = wf_scalar.electric_field
    arr_scalar = np.asarray(field_scalar.shaped)

    from functions import img_to_arr
    Rx = img_to_arr('Rx.png', dpm.pupil_grid.dims)
    Ry = img_to_arr('Ry.png', dpm.pupil_grid.dims)
    Ix = img_to_arr('Ix.png', dpm.pupil_grid.dims)
    Iy = img_to_arr('Iy.png', dpm.pupil_grid.dims)
    wf_parpol = hc.Wavefront(hc.Field(dpm.aperture, dpm.pupil_grid), dpm.wavelength, input_stokes_vector=[Rx, Ix, Ry, Iy])
    field_parpol = wf_parpol.electric_field
    arr_parpol = np.asarray(field_parpol)

    # imshow_stokes_vector(wf_scalar) # runs
    # imshow_stokes_vector(wf_pol) # runs
    # imshow_stokes_vector(wf_parpol) # runs
    # imshow_stokes_vector(field_scalar) # TypeError: Input must be a Wavefront, not OldStyleField
    # imshow_stokes_vector(field_pol) # TypeError: Input must be a Wavefront, not OldStyleField
    # imshow_stokes_vector(field_parpol) # TypeError: Input must be a Wavefront, not OldStyleField
    # imshow_stokes_vector(arr_scalar) # TypeError: Input must be a Wavefront, not OldStyleField
    # imshow_stokes_vector(arr_pol) # TypeError: Input must be a Wavefront, not OldStyleField
    # imshow_stokes_vector(arr_parpol) # TypeError: Input must be a Wavefront, not OldStyleField

    # imshow_jones_vector(wf_scalar) # TypeError: Input Field must be fully polarized
    # imshow_jones_vector(wf_pol) # runs
    # imshow_jones_vector(wf_parpol) # TypeError: Input Field must be fully polarized
    # imshow_jones_vector(field_scalar) # TypeError: Input Field must be fully polarized
    # imshow_jones_vector(field_pol) # runs
    # imshow_jones_vector(field_parpol) # TypeError: Input Field must be fully polarized
    # imshow_jones_vector(arr_scalar) # TypeError: Input Field must be fully polarized
    # imshow_jones_vector(arr_pol) # runs
    # imshow_jones_vector(arr_parpol) # runs, but shouldn't

    # imshow_real_imaginary(wf_scalar) # runs
    # imshow_real_imaginary(wf_pol) # TypeError: Input Field must be unpolarized
    # imshow_real_imaginary(wf_parpol) # TypeError: Input Field must be unpolarized
    # imshow_real_imaginary(field_scalar) # runs
    # imshow_real_imaginary(field_pol) # TypeError: Input Field must be unpolarized
    # imshow_real_imaginary(field_parpol) # TypeError: Input Field must be unpolarized
    # imshow_real_imaginary(arr_scalar) # runs
    # imshow_real_imaginary(arr_pol) # TypeError: Input Field must be unpolarized
    # imshow_real_imaginary(arr_parpol) # TypeError: Input Field must be unpolarized

    # imshow_intensity_and_phase(wf_scalar) # runs
    # imshow_intensity_and_phase(wf_pol) # runs
    # imshow_intensity_and_phase(wf_parpol) # runs maar geen idee of het klopt
    # imshow_intensity_and_phase(field_scalar) # runs
    # imshow_intensity_and_phase(field_pol) # NotImplementedError: Deze werkt vooralsnog alleen voor niet-gepolariseerde velden
    # imshow_intensity_and_phase(field_parpol) # NotImplementedError: Deze werkt vooralsnog alleen voor niet-gepolariseerde velden
    # imshow_intensity_and_phase(arr_scalar) # runs
    # imshow_intensity_and_phase(arr_pol) # NotImplementedError: Deze werkt vooralsnog alleen voor niet-gepolariseerde velden
    # imshow_intensity_and_phase(arr_parpol) # NotImplementedError: Deze werkt vooralsnog alleen voor niet-gepolariseerde velden
    


# %%
