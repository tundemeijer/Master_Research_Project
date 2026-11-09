import hcipy as hc
import numpy as np
from PIL import Image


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


def referencewavefront(dpm, polarized=False):
    # Make a flat wavefront
    input_field = dpm.aperture
    if polarized:
        input_field = [dpm.aperture, dpm.aperture]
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
    # Unpolarized: (N,) or (N, N)
    # Fully polarized: (2, N) or (2, N, N)
    # Partially polarized: (2, 2, N) or (2, 2, N, N)
    shape = arr.shape
    if (len(shape) in [3,4]) and shape[0]==2 and shape[1]==2:
        polarized=True
        partially_polarized=True
        if len(shape)==4:
            shaped=True
        elif len(shape)==3:
            shaped=False
    elif (len(shape) in [2,3]) and shape[0]==2:
        polarized=True
        partially_polarized=False
        if len(shape)==3:
            shaped=True
        elif len(shape)==2:
            shaped=False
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
    return arr.flatten()

def letterwavefront(dpm, polarized=True, type="RI", size="klein"):
    '''
    RI = real and imaginary
    APh = amplitude and phase
    '''
    path = "letters/"
    if size=="klein":
        path += "letters_klein/"
    elif size=="groot":
        path += "letters_groot/"

    if type == "RI":
        Rx = img_to_arr(path+'Rx.png', dpm.pupil_grid.dims)
        Ix = img_to_arr(path+'Ix.png', dpm.pupil_grid.dims)
        if polarized:
            Ry = img_to_arr(path+'Ry.png', dpm.pupil_grid.dims)
            Iy = img_to_arr(path+'Iy.png', dpm.pupil_grid.dims)
            x = (Rx+1j*Ix).flatten()
            y = (Ry+1j*Iy).flatten()
            field = np.array([x, y])
        else:
            field = Rx+1j*Ix
    elif type == "APh":
        Ax = img_to_arr(path+'Ax.png', dpm.pupil_grid.dims)
        Phx = img_to_arr(path+'fx.png', dpm.pupil_grid.dims)
        if polarized:
            Ay = img_to_arr(path+'Ay.png', dpm.pupil_grid.dims)
            Phy = img_to_arr(path+'fy.png', dpm.pupil_grid.dims)
            x = (Ax * np.exp(1j * Phx)).flatten()
            y = (Ay * np.exp(1j * Phy)).flatten()
            field = np.array([x, y])
        else:
            field = (Ax * np.exp(1j * Phx)).flatten()
    wf = hc.Wavefront(hc.Field(field, dpm.pupil_grid), dpm.wavelength)
    return wf
