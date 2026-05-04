import numpy as np 
from scipy.interpolate import interp1d

def apply_offset(xprof, yprof, xoffset):
    r""" 
    Compute the spherically-averaged profile of a spherically symmetric profile, with a given centre offset.

    This corresponds to computing the integral 

    f_offset(r; Delta_r) = 1 / (2 r Delta_r) \int_{|r-Delta_r|}^{r+Delta_r} f(s) s ds

    where f(r) is the original profile, and Delta_r is the offset.
    
    Arguments:
        - xprof: 1D array of the original profile x-coordinates (radii)
        - yprof: 1D array of the original profile y-coordinates (densities)
        - xoffset: the centre offset to apply

    Returns:
        - yprof_offset, the profile after applying the offset, evaluated at the same xprof coordinates.
    """
    yprof_offset = np.zeros_like(yprof)
    interpolant = interp1d(xprof, yprof, kind='cubic', fill_value=(yprof[0], yprof[-1]), bounds_error=False)
    for i in range(len(xprof)):
        xi = xprof[i]
        xmin = abs(xi - xoffset)
        xmax = xi + xoffset

        xint = np.linspace(xmin, xmax, 100)
        yint = interpolant(xint)
        integrand = yint * xint
        yprof_offset[i] = np.trapz(integrand, xint)

    yprof_offset /= (2 * xprof * xoffset)
    return yprof_offset