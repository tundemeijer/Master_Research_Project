from datetime import datetime

import hcipy as hc
import numpy as np
from PIL import Image


def today():
    now = datetime.today()  # noqa: DTZ002
    return str(now.year)+str(now.month)+str(now.day)

def complex_to_real(field):
    '''
    Takes a complex ndarray of size N, and returns a real ndarray of size 2N
    (all the real values first, then all the imaginary values)
    Reverse of real_to_complex
    '''
    return np.concatenate((np.real(field), np.imag(field)))

def real_to_complex(arr):
    '''
    Takes a real ndarray of size 2N, and returns a complex ndarray of size N
    The first half of arr is used for the real values, the second half for the imaginary values
    Reverse of complex_to_real
    '''
    real = arr[:len(arr)//2]
    imag = arr[len(arr)//2:]
    return real + 1j * imag


def jones_to_real(field):
    '''
    Input: 
        field : fully polarized Field
    Takes a complex ndarray of size (2,N), and returns a real ndarray of size 4N:
        - real values of the x-component
        - imaginary values of the x-component
        - real values of the y-component
        - imaginary values of the y-component
    Reverse of real_to_jones
    '''
    return np.concatenate((np.real(field[0]), np.imag(field[0]), np.real(field[1]), np.imag(field[1])))

def real_to_jones(arr):
    '''
    Input: 
        field : fully polarized Field
    Takes a complex ndarray of size (2,N), and returns a real ndarray of size 4N:
        - real values of the x-component
        - imaginary values of the x-component
        - real values of the y-component
        - imaginary values of the y-component
    Reverse of real_to_jones
    '''
    Rx, Ix, Ry, Iy = np.split(arr, 4)
    return np.array([Rx + 1j*Ix , Ry + 1j*Iy])

def wrap_phase(arr):
    mask1 = arr>np.pi
    arr -= mask1*2*np.pi
    mask2 = arr<-np.pi
    arr += mask2*2*np.pi
    return arr

def is_dpm_polarized(dpm):
    if dpm.__class__.__name__ == "PolarizationDPM":
        return True
    elif (dpm.__class__.__name__ == "ScalarDPM"):
        return False
    else:
        raise ValueError ( "Unable to tell whether this DPM is polarized" )

def referencewavefront(dpm, shape="circle"):
    # Make a flat wavefront
    if shape=="circle":
        aperture = dpm.aperture
    elif shape=="rectangle":
        aperture = hc.evaluate_supersampled(hc.make_rectangular_aperture(dpm.pupil_grid.delta*dpm.pupil_grid.dims), #field_gerenator
                                            dpm.pupil_grid, dpm.oversampling)
    else:
        raise ValueError ( f"shape should be either \'circle\' or \'rectangle\', not {shape}" )
    input_field = aperture
    if is_dpm_polarized(dpm):
        input_field = [aperture, aperture]
    wf_reference = hc.Wavefront(hc.Field(input_field, dpm.pupil_grid), dpm.wavelength)
    return wf_reference

def testwavefront(dpm, num_modes=7, a=.1): # was eerst 5 en .4
    # Image with different input phase
    input_phase = zernike_mode_field(dpm, num_modes, a)
    field = hc.Field(dpm.aperture * np.exp(1j * input_phase), dpm.pupil_grid)
    wf = hc.Wavefront(field, wavelength=dpm.wavelength)
    return wf

def zernike_mode_field(dpm, num_modes, a):
    # Image with different input phase
    zernike_basis = hc.make_zernike_basis(num_modes, D=(dpm.pupil_grid.delta * dpm.pupil_grid.dims)[0]*.8, grid=dpm.pupil_grid) # ModeBasis
    zernike_coefficients = np.ones(num_modes) * a
    phase = zernike_basis.transformation_matrix @ zernike_coefficients # type: ignore
    return phase.flatten()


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


def img_to_arr(filename, dims):
    '''
    Resamples an images to fit in the given dimensions
    Returns a flattened numpy array
    '''
    img = Image.open(filename)
    img = img.resize(dims, resample=Image.NEAREST)
    arr = np.flip(np.mean(np.asarray(img.split()), axis=0), axis=0)
    return arr.flatten()/255

def letterwavefront(dpm, type="RI", size="klein"):
    '''
    RI = real and imaginary
    APh = amplitude and phase
    '''
    polarized = is_dpm_polarized()
    if polarized:
        if type == "RI":
            Rx = img_to_arr(f'letters/Rx-{size}.png', dpm.pupil_grid.dims)
            Ix = img_to_arr(f'letters/Ix-{size}.png', dpm.pupil_grid.dims)
            if polarized:
                Ry = img_to_arr(f'letters/Ry-{size}.png', dpm.pupil_grid.dims)
                Iy = img_to_arr(f'letters/Iy-{size}.png', dpm.pupil_grid.dims)
                x = (Rx+1j*Ix).flatten()
                y = (Ry+1j*Iy).flatten()
                field = np.array([x, y])
            else:
                field = Rx+1j*Ix
        elif type == "APh":
            Ax = img_to_arr(f'letters/Ax-{size}.png', dpm.pupil_grid.dims)
            Phx = img_to_arr(f'letters/fx-{size}.png', dpm.pupil_grid.dims)
            if polarized:
                Ay = img_to_arr(f'letters/Ay-{size}.png', dpm.pupil_grid.dims)
                Phy = img_to_arr(f'letters/fy-{size}.png', dpm.pupil_grid.dims)
                x = (Ax * np.exp(1j * Phx)).flatten()
                y = (Ay * np.exp(1j * Phy)).flatten()
                field = np.array([x, y])
            else:
                field = (Ax * np.exp(1j * Phx)).flatten()
    else: # unpolarized
        if size == 'klein':
            R = img_to_arr('letters/R-klein.png', dpm.pupil_grid.dims)
            I = img_to_arr('letters/I-klein.png', dpm.pupil_grid.dims)
            A = img_to_arr('letters/A-klein.png', dpm.pupil_grid.dims)
            f = img_to_arr('letters/f-klein.png', dpm.pupil_grid.dims)
            field_APh = (A * np.exp(1j * f)).flatten()
            field_RI = ( R + 1j*I ).flatten()
            field = np.concatenate((field_APh[:len(field_APh)//2], field_RI[len(field_RI)//2:]))
        elif size == 'groot':
            if type == 'RI':
                R = img_to_arr('letters/R-groot.png', dpm.pupil_grid.dims)
                I = img_to_arr('letters/I-groot.png', dpm.pupil_grid.dims)
                field = ( R + 1j*I ).flatten()
            elif type == 'APh':
                A = img_to_arr('letters/A-groot.png', dpm.pupil_grid.dims)
                f = img_to_arr('letters/f-groot.png', dpm.pupil_grid.dims)
                field = (A * np.exp(1j * f)).flatten()

    wf = hc.Wavefront(hc.Field(dpm.aperture * field, dpm.pupil_grid), dpm.wavelength)
    return wf
