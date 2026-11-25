from datetime import datetime
from pathlib import Path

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

def rms(arr):
    return np.sqrt(np.mean(arr**2))

def shift_phase(field, phaseshift):
    '''
    In:
        field: Field or Wavefront
    '''
    if field.__class__.__name__ == "OldStyleField":
        return np.abs(field) * np.exp(1j*(np.angle(field)+phaseshift))
    elif field.__class__.__name__ == "Wavefront":
        return hc.Wavefront(field.amplitude * np.exp(1j*(field.phase+phaseshift)), field.wavelength)

def make_mean_phase_0(field, dpm=None):
    '''
    In:
        field : Field or Wavefront
        dpm : ScalarDPM or PolarizationDPM object, optional, to only take into account values inside the aperture
    '''
    if field.__class__.__name__ == "OldStyleField":
        phase = np.angle(field)
        if dpm==None:
            return shift_phase(field, -np.mean(phase))
        else:
            mask = (dpm.aperture != 0)
            corr = np.mean(phase[mask])
            return shift_phase(field, -corr)
    elif field.__class__.__name__ == "Wavefront":
        phase = field.phase
        if dpm==None:
            field.electric_field = shift_phase(field.electric_field, -np.mean(phase))
            return field
        else:
            mask = (dpm.aperture != 0)
            corr = np.mean(phase[mask])
            field.electric_field = shift_phase(field.electric_field, -corr)
            return field
    else:
        raise TypeError ("Input must be either OldStyleField or Wavefront")


def scale_phase(wf, desired_rms):
    '''
    In:
        field: Field or Wavefront
    '''
    if wf.__class__.__name__ == "OldStyleField":
        return np.abs(wf) * np.exp(1j*(np.angle(wf) * desired_rms/rms(np.angle(wf))))
    elif wf.__class__.__name__ == "Wavefront":
        return hc.Wavefront(wf.amplitude * np.exp(1j*(wf.phase * desired_rms/rms(wf.phase))), wf.wavelength)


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

def aberratedwavefront(dpm, ptv=0.02, exponent=-3):
    '''
    Hoge ptv is groter bereik in fase
    Grote exponent is minder detail in fasepatroon
    '''
    pupil_diameter = (dpm.pupil_grid.dims*dpm.pupil_grid.delta)[0]*.8
    aberration_ptv = ptv * dpm.wavelength
    aberration = hc.SurfaceAberration(dpm.pupil_grid, aberration_ptv, pupil_diameter, exponent=exponent)
    wf = aberration(referencewavefront(dpm))
    return make_mean_phase_0(wf, dpm)

def zernikewavefront(dpm, num_modes=7, a=1):
    # Image with different input phase
    input_phase = zernike_mode_field(dpm, num_modes, a).flatten()
    field = hc.Field(dpm.aperture * np.exp(1j * input_phase), dpm.pupil_grid)
    wf = hc.Wavefront(field, wavelength=dpm.wavelength)
    return make_mean_phase_0(wf, dpm)

def zernike_mode_field(dpm, num_modes, a=1):
    zernike_basis = hc.make_zernike_basis(num_modes, D=(dpm.pupil_grid.delta * dpm.pupil_grid.dims)[0]*.8, grid=dpm.pupil_grid) # ModeBasis
    zernike_coefficients = np.ones(num_modes)
    field = zernike_basis.transformation_matrix @ zernike_coefficients # type: ignore
    field /= np.max(field)
    return field * a

def img_to_arr(filename, dims):
    '''
    Resamples an image to fit in the given dimensions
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
    polarized = is_dpm_polarized(dpm)
    module_dir = Path(__file__).parent
    if polarized:
        if type == "RI":
            Rx = img_to_arr(module_dir / 'letters' / f'Rx-{size}.png', dpm.pupil_grid.dims)
            Ix = img_to_arr(module_dir / 'letters' / f'Ix-{size}.png', dpm.pupil_grid.dims)
            if polarized:
                Ry = img_to_arr(module_dir / 'letters' / f'Ry-{size}.png', dpm.pupil_grid.dims)
                Iy = img_to_arr(module_dir / 'letters' / f'Iy-{size}.png', dpm.pupil_grid.dims)
                x = (Rx+1j*Ix).flatten()
                y = (Ry+1j*Iy).flatten()
                field = np.array([x, y])
            else:
                field = Rx+1j*Ix
        elif type == "APh":
            Ax = img_to_arr(module_dir / 'letters' / f'Ax-{size}.png', dpm.pupil_grid.dims)
            Phx = img_to_arr(module_dir / 'letters' / f'fx-{size}.png', dpm.pupil_grid.dims)
            if polarized:
                Ay = img_to_arr(module_dir / 'letters' / f'Ay-{size}.png', dpm.pupil_grid.dims)
                Phy = img_to_arr(module_dir / 'letters' / f'fy-{size}.png', dpm.pupil_grid.dims)
                x = (Ax * np.exp(1j * Phx)).flatten()
                y = (Ay * np.exp(1j * Phy)).flatten()
                field = np.array([x, y])
            else:
                field = (Ax * np.exp(1j * Phx)).flatten()
    else: # unpolarized
        if size == 'klein':
            R = img_to_arr(module_dir / 'letters' / 'R-klein.png', dpm.pupil_grid.dims)
            I = img_to_arr(module_dir / 'letters' / 'I-klein.png', dpm.pupil_grid.dims)
            A = img_to_arr(module_dir / 'letters' / 'A-klein.png', dpm.pupil_grid.dims)
            f = img_to_arr(module_dir / 'letters' / 'f-klein.png', dpm.pupil_grid.dims)
            field_APh = (A * np.exp(1j * f)).flatten()
            field_RI = ( R + 1j*I ).flatten()
            field = np.concatenate((field_APh[:len(field_APh)//2], field_RI[len(field_RI)//2:]))
        elif size == 'groot':
            if type == 'RI':
                R = img_to_arr(module_dir / 'letters' / 'R-groot.png', dpm.pupil_grid.dims)
                I = img_to_arr(module_dir / 'letters' / 'I-groot.png', dpm.pupil_grid.dims)
                field = ( R + 1j*I ).flatten()
            elif type == 'APh':
                A = img_to_arr(module_dir / 'letters' / 'A-groot.png', dpm.pupil_grid.dims)
                f = img_to_arr(module_dir / 'letters' / 'f-groot.png', dpm.pupil_grid.dims)
                field = (A * np.exp(1j * f)).flatten()

    wf = hc.Wavefront(hc.Field(dpm.aperture * field, dpm.pupil_grid), dpm.wavelength)
    return wf
