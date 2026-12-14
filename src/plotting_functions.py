# import warnings
from pathlib import Path

import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np

from functions import complex_to_real, is_dpm_polarized, real_to_complex


def get_suptitle_filename(dpm):
    '''
    In:
        dpm     ScalarDPM or PolarizationDPM object
    '''
    suptitle = ""
    filename = ""

    str_polarized = str(is_dpm_polarized(dpm))
    suptitle += f"polarized={str_polarized}"
    filename += f"pol={str_polarized}_"

    str_wavelength = f"{(dpm.wavelength*1e6):.1f}"
    suptitle += f"     |     wavelength={str_wavelength} um"
    filename += f"wav={str_wavelength}_"

    str_period = f"{(dpm.grating.period*1e6):.1f}"
    suptitle += f"\ngrating period={str_period} um"
    filename += f"pr={str_period}_"

    str_amplitude = f"{(dpm.grating._grating_amplitude):.1f}"
    suptitle += f"     |     grating amplitude={str_amplitude} um"
    filename += f"amp={str_amplitude}_"

    str_profile = f"{dpm.grating_profile}"
    suptitle += f"     |     grating profile={str_profile}"
    filename += f"pf={str_profile}_"

    str_focallength = f"{(dpm.lens1.focal_length):.2f}"
    suptitle += f"\nfocal length={str_focallength} um"
    filename += f"f={str_focallength}_"

    str_extent_pupilgrid = f"{(dpm.pupil_grid.dims[0]*dpm.pupil_grid.delta[0]*1e6):.0f}"
    suptitle += f"     |     extent pupil grid={str_extent_pupilgrid} um"
    filename += f"xpg={str_extent_pupilgrid}_"

    str_factor_spatialfilter_diameter = f"{(max(dpm.center_hole_diameter, dpm.side_hole_diameter)/dpm.hole_spacing):.2f}"
    suptitle += f"\nspatialfilter_diameter = {str_factor_spatialfilter_diameter}*hole_spacing"
    filename += f"fsd={str_factor_spatialfilter_diameter}_"

    str_factor_period_pixelpitch = f"{(dpm.grating.period/dpm.pupil_grid.delta[0]):.2f}"
    filename += f"fpp={str_factor_period_pixelpitch}_"

    str_pinhole_location = dpm.pinhole_location
    filename += f"pinhole_location={str_pinhole_location}_"

    str_gamma = f"{dpm.gamma:.1f}"
    suptitle += f"     |     gamma={str_gamma}"
    filename += f"gamma={str_gamma}_"
    
    suptitle += f"\nfactor_period_pixelpitch={str_factor_period_pixelpitch}"
    suptitle += f"     |     pinhole location={str_pinhole_location}"
    
    return suptitle, filename

def txt_to_wf(filename, dpm):
    _suptitle, filename_dpm = get_suptitle_filename(dpm)
    full_path = Path(f"data/{filename}__{filename_dpm}.txt")
    if full_path.exists():
        file = real_to_complex(np.loadtxt(full_path))
        wf = hc.Wavefront(hc.Field(file, dpm.pupil_grid), dpm.wavelength)
        return wf
    else:
        print(f"File {full_path} not found.")
        # print("Folder 'data' contains the following files for this DPM:")
        # files = Path.cwd().rglob(f'data/*{filename_dpm[:-10]}*') # de [:-10] is tijdelijk! want voor de oude data zit er geen gamma in de naam
        # for f in files:
        #     print(f.name)
        print()
        print("Folder 'data' contains the following matching files for different DPMs:")
        files = Path.cwd().rglob(f'data/*{filename[9:]}*')
        for f in files:
            print(f.name)
        raise ValueError ("File not found")
        

def wf_to_txt(wf, filename, dpm):
    _suptitle, filename_dpm = get_suptitle_filename(dpm)
    np.savetxt(f"data/{filename}__{filename_dpm}.txt", complex_to_real(wf.electric_field))


def deduce_polarization_from_array(arr):
    # Partially polarized: (2, 2, N) or (2, 2, N, N)
    shape = arr.shape
    if (len(shape) in [3,4]) and shape[0]==2 and shape[1]==2:
        polarized=True
        partially_polarized=True
        if len(shape)==4:
            shaped=True
        elif len(shape)==3:
            shaped=False
    # Fully polarized: (2, N) or (2, N, N)
    elif (len(shape) in [2,3]) and shape[0]==2:
        polarized=True
        partially_polarized=False
        if len(shape)==3:
            shaped=True
        elif len(shape)==2:
            shaped=False
    # Unpolarized: (N,) or (N, N)
    elif len(shape) in [1,2]:
        polarized=False
        partially_polarized=False
        if len(shape)==2:
            shaped=True
        elif len(shape)==1:
            shaped=False
    return polarized, partially_polarized, shaped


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


def imshow_stokes_vector(wavefront, title="", filename="", show=True, fig=None, ax=None, vmin=None, vmax=None):
    '''
    In:
        wavefront : any Wavefront object, polarized or not
        vmin and vmax don't do anything
    '''
    if not wavefront.__class__.__name__ == "Wavefront":
        raise TypeError(
            "Input must be a Wavefront, not "+str(wavefront.__class__.__name__)
        )
    I_max = wavefront.I.max()
    if ax is None:
        fig, axes = plt.subplots(ncols=2, nrows=2, layout='compressed',figsize=(6,6))
    else:
        axes = ax

    axes[0,0].set_title('I')
    img = hc.imshow_field(wavefront.I, cmap='inferno', ax=axes[0,0])
    fig.colorbar(img, ax=axes[0,0])

    axes[0,1].set_title('Q')
    img = hc.imshow_field(wavefront.Q, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[0,1])
    fig.colorbar(img, ax=axes[0,1])

    axes[1,0].set_title('U')
    img = hc.imshow_field(wavefront.U, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[1,0])
    fig.colorbar(img, ax=axes[1,0])

    axes[1,1].set_title('V')
    img = hc.imshow_field(wavefront.V, cmap='RdBu', vmin=-I_max, vmax=I_max, ax=axes[1,1])
    fig.colorbar(img, ax=axes[1,1])

    plt.suptitle(title)
    if filename:
        plt.savefig(filename, dpi=450)
    if not (ax is None):
        return fig, axes
    if show:
        plt.show()
    plt.show()

def _imshow_jones_vector_field(field, title="", filename="", show=True, fig=None, ax=None,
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
    polarized, partially_polarized, shaped = deduce_polarization_from_array(field)
    if (polarized, partially_polarized) != (True, False):
        raise TypeError(
            "Input Field must be fully polarized"
        )
    if shaped:
        raise NotImplementedError(
            "Input Field should not be shaped"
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

    if ax is None:
        fig, axes = plt.subplots(ncols=2, nrows=2, layout='compressed',figsize=(6,6))
    else:
        axes = ax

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
    if not (ax is None):
        return fig, axes
    if show:
        plt.show()
    plt.close()

def _imshow_jones_vector_ndarray(field, title="", filename="", show=True, fig=None, ax=None,
                        vmin=None, vmax=None):
    '''
    field : must be fully polarized
    '''
    polarized, partially_polarized, shaped = deduce_polarization_from_array(field)
    if (polarized, partially_polarized) != (True, False):
        raise TypeError(
            "Input field must be fully polarized"
        )
    if not shaped:
        raise NotImplementedError(
            "Input field should be shaped"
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

    if ax is None:
        fig, axes = plt.subplots(ncols=2, nrows=2, layout='compressed',figsize=(6,6))
    else:
        axes = ax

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
    if not (ax is None):
        return fig, axes
    if show:
        plt.show()
    plt.close()

def imshow_jones_vector(field, title="", filename="", show=True, fig=None, ax=None, 
                               vmin=None, vmax=None):
    '''
    Plot the Jones vector of a fully polarized Wavefront or Field
    '''
    if field.__class__.__name__ in ["OldStyleField", "Wavefront"]:
        return _imshow_jones_vector_field(field, title, filename, show, fig, ax, vmin, vmax)
    elif field.__class__.__name__ == "ndarray" and (field.dtype == "complex128"):
        return _imshow_jones_vector_ndarray(field, title, filename, show, fig, ax, vmin, vmax)

    else:
        raise NotImplementedError(
            "This function does not currently support that type of input"
        )


def _imshow_amplitude_and_phase_wavefront(wf, title="", filename="", show=True, fig=None, ax=None,
                                         vminI=None, vmaxI=None, vmaxp=None):
    '''
    Plot amplitude and phase of a Wavefront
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
    if ax is None:
        fig, axes = plt.subplots(ncols=ncols, nrows=nrows, layout='compressed',figsize=(4*ncols,4*nrows))
    else:
        axes = ax
    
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
    if not (ax is None):
        return fig, axes
    if show:
        plt.show()
    plt.close()

def _imshow_amplitude_and_phase_field(field, title="", filename="", show=True, fig=None, ax=None,
                                              vminI=None, vmaxI=None, vmaxp=None):
    '''
    Plot amplitude and phase of an electric field, given as an OldStyleField object
    '''
    polarized, partially_polarized, shaped = deduce_polarization_from_array(field)
    if partially_polarized:
        raise NotImplementedError (
            "Deze werkt vooralsnog alleen voor niet-gepolariseerde en volledig gepolariseerde velden"
        )
    if shaped:
        raise NotImplementedError(
            "Input Field should not be shaped"
        )
    if polarized:
        # warnings.warn("Calling _imshow_amplitude_and_phase_wavefront() instead")
        return _imshow_amplitude_and_phase_wavefront(hc.Wavefront(field), title, filename, show, fig, ax, vminI, vmaxI, vmaxp)

    ncols = 2
    if ax is None:
        fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(4*ncols,4))
    else:
        axes = ax

    axes[0].set_title('Amplitude')
    img = hc.imshow_field(np.abs(field), vmin=vminI, vmax=vmaxI, cmap='inferno', ax=axes[0])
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
    if not (ax is None):
        return fig, axes
    if show:
        plt.show()
    plt.close()

def _imshow_amplitude_and_phase_ndarray(field, title="", filename="", show=True, fig=None, ax=None,
                                                  vminI=None, vmaxI=None, vmaxp=None):
    '''
    Plot amplitude and phase of an electric field, given as a complex numpy array
    '''
    polarized, _partially_polarized, shaped = deduce_polarization_from_array(field)
    if polarized:
        raise NotImplementedError (
            "Deze werkt vooralsnog alleen voor niet-gepolariseerde velden"
        )
    if not shaped:
        raise NotImplementedError(
            "Input Field should be shaped"
        )
    field = np.flip(field, axis=0)
    ncols = 2
    if ax is None:
        fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(4*ncols,4))
    else:
        axes = ax

    axes[0].set_title('Amplitude')
    img = axes[0].imshow(np.abs(field), vmin=vminI, vmax=vmaxI, cmap='inferno')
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
    if not (ax is None):
        return fig, axes
    if show:
        plt.show()
    plt.close()

def imshow_amplitude_and_phase(field, title="", filename="", show=True, fig=None, ax=None,
                               vminI=None, vmaxI=None, vmaxp=None):
    '''
    Plot amplitude and phase of a Wavefront or Field
    '''
    if field.__class__.__name__ == "Wavefront":
        return _imshow_amplitude_and_phase_wavefront(field, title, filename, show, fig, ax, vminI, vmaxI, vmaxp)
    elif field.__class__.__name__ == "OldStyleField":
        return _imshow_amplitude_and_phase_field(field, title, filename, show, fig, ax, vminI, vmaxI, vmaxp)
    elif field.__class__.__name__ == "ndarray" and (field.dtype == "complex128" or field.dtype == "float64"):
        return _imshow_amplitude_and_phase_ndarray(field, title, filename, show, fig, ax, vminI, vmaxI, vmaxp)

    else:
        raise NotImplementedError(
            "This function does not currently support that type of input"
        )

def _imshow_real_imaginary_field(field, title="", filename="", show=True, fig=None, ax=None,
                          vmin=None, vmax=None):
    '''
    Plot the real and imaginary parts of an unpolarized Field or Wavefront
    '''
    if field.__class__.__name__ == "Wavefront":
        field = field.electric_field
    polarized, partially_polarized, shaped = deduce_polarization_from_array(field)
    if partially_polarized:
        raise TypeError(
            "Input Field must be unpolarized or fully polarized"
        )
    if polarized:
        # warnings.warn("Input Field must be unpolarized, calling imshow_jones_vector() instead")
        imshow_jones_vector(field, title, filename, show, fig, ax,
                          vmin, vmax)
        return
    if shaped:
        raise NotImplementedError(
            "Input Field should not be shaped"
        )
    ncols = 2
    if ax is None:
        fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(4*ncols,4))
    else:
        axes = ax
    
    if not vmax:
        vmax = max(np.max(np.real(field)), np.max(np.imag(field)))
    if not vmin:
        vmin = min(np.min(np.real(field)), np.min(np.imag(field)))
    
    axes[0].set_title('Real')
    img = hc.imshow_field(np.real(field), cmap='inferno', vmin=vmin, vmax=vmax, ax=axes[0])
    fig.colorbar(img, ax=axes[0])

    axes[1].set_title('Imaginary')
    img = hc.imshow_field(np.imag(field), cmap='inferno', vmin=vmin, vmax=vmax, ax=axes[1])
    fig.colorbar(img, ax=axes[1])

    plt.suptitle(title)
    if filename:
        plt.savefig(filename, dpi=450)
    if not (ax is None):
        return fig, axes
    if show:
        plt.show()
    plt.close()

def _imshow_real_imaginary_ndarray(field, title="", filename="", show=True, fig=None, ax=None,
                          vmin=None, vmax=None):
    '''
    Plot the real and imaginary parts of a complex numpy array
    '''
    polarized, partially_polarized, shaped = deduce_polarization_from_array(field)
    if partially_polarized:
        raise TypeError(
            "Input Field must be unpolarized or fully polarized"
        )
    if polarized:
        # warnings.warn("Input Field must be unpolarized, calling imshow_jones_vector() instead")
        imshow_jones_vector(field, title, filename, show, fig, ax,
                          vmin, vmax)
        return
    if not shaped:
        raise NotImplementedError(
            "Input Field should be shaped"
        )
    field = np.flip(field, axis=0)
    ncols = 2
    if ax is None:
        fig, axes = plt.subplots(ncols=ncols, layout='compressed',figsize=(4*ncols,4))
    else:
        axes = ax
    
    if not vmax:
        vmax = max(np.max(np.real(field)), np.max(np.imag(field)))
    if not vmin:
        vmin = min(np.min(np.real(field)), np.min(np.imag(field)))

    axes[0].set_title('Real')
    img = axes[0].imshow(np.real(field), cmap='inferno', vmin=vmin, vmax=vmax)
    fig.colorbar(img, ax=axes[0])

    axes[1].set_title('Imaginary')
    img = axes[1].imshow(np.imag(field), cmap='inferno', vmin=vmin, vmax=vmax)
    fig.colorbar(img, ax=axes[1])

    plt.suptitle(title)
    if filename:
        plt.savefig(filename, dpi=450)
    if not (ax is None):
        return fig, axes
    if show:
        plt.show()
    plt.close()

def imshow_real_imaginary(field, title="", filename="", show=True, fig=None, ax=None, 
                               vmin=None, vmax=None):
    '''
    Plot the real and imaginary components of an unpolarized Wavefront or Field
    '''
    if field.__class__.__name__ in ["Wavefront", "OldStyleField"]:
        return _imshow_real_imaginary_field(field, title, filename, show, fig, ax, vmin, vmax)
    elif field.__class__.__name__ == "ndarray" and (field.dtype == "complex128"):
        return _imshow_real_imaginary_ndarray(field, title, filename, show, fig, ax, vmin, vmax)

    else:
        raise NotImplementedError(
            "This function does not currently support that type of input"
        )


def imshow_before_after(before, after, fun=imshow_amplitude_and_phase, title="", filename="", vmin=None, vmax=None, vmaxp=None):
    '''
    TODO: calculate vmin/vmax from data while having them the same for both wavefronts
    '''
    if before.__class__.__name__ == "Wavefront":
        polarized1, partially_polarized1 = before.is_polarized, before.is_partially_polarized
    else:
        polarized1, partially_polarized1, _shaped1 = deduce_polarization_from_array(before)
    if after.__class__.__name__ == "Wavefront":
        polarized2, partially_polarized2 = after.is_polarized, after.is_partially_polarized
    else:
        polarized2, partially_polarized2, _shaped1 = deduce_polarization_from_array(after)
    if (polarized1, partially_polarized1) != (polarized2, partially_polarized2):
        raise TypeError ( "The two input fields must have the same polarization" )
    
    if partially_polarized1 and (fun==imshow_amplitude_and_phase):
        nrows = 4
    elif polarized1 or (fun==imshow_stokes_vector):
        nrows = 2
    else:
        nrows = 1
    ncols = 4
    fig, axes = plt.subplots(ncols=ncols, nrows=nrows, layout='compressed',figsize=(4*ncols,4*nrows))
    
    if polarized1 or (fun==imshow_stokes_vector):
        axes1 = axes[:,:2]
        axes2 = axes[:,2:]
    else:
        axes1 = axes[:2]
        axes2 = axes[2:]
    
    if fun == imshow_amplitude_and_phase:
        fun(before, fig=fig, ax=axes1, vminI=vmin, vmaxI=vmax, vmaxp=vmaxp)
        fun(after, fig=fig, ax=axes2, vminI=vmin, vmaxI=vmax, vmaxp=vmaxp)
    else:
        fun(before, fig=fig, ax=axes1, vmin=vmin, vmax=vmax)
        fun(after, fig=fig, ax=axes2, vmin=vmin, vmax=vmax)


    plt.suptitle(title)
    if filename:
        plt.savefig(filename, dpi=450)
    plt.show()
