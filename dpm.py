#%%
import hcipy as hc
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

from diffractionphasemicroscope import make_scalar_dpm, make_polarization_dpm
from functions import (
    referencewavefront,
    letterwavefront,
    jones_to_real,
    real_to_jones,
)
from plotting_functions import imshow_amplitude_and_phase, imshow_stokes_vector, imshow_jones_vector, imshow_real_imaginary
from wavefront_reconstruction import (
    fourier_reconstruction_polarization,
    nonlinear_reconstruction_polarization
)



