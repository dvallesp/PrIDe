import numpy as np 
from scipy.interpolate import interp1d
from tqdm import tqdm
from . import model_z2


def apply_offset(xprof, yprof, xoffset, Nint=100):
    r""" 
    Compute the spherically-averaged profile of a spherically symmetric profile, with a given centre offset.

    This corresponds to computing the integral 

    f_offset(r; Delta_r) = 1 / (2 r Delta_r) \int_{|r-Delta_r|}^{r+Delta_r} f(s) s ds

    where f(r) is the original profile, and Delta_r is the offset.
    
    Arguments:
        - xprof: 1D array of the original profile x-coordinates (radii)
        - yprof: 1D array of the original profile y-coordinates (densities)
        - xoffset: the centre offset to apply
        - Nint: the number of points to use for the numerical integration (default: 100)

    Returns:
        - yprof_offset, the profile after applying the offset, evaluated at the same xprof coordinates.
    """
    yprof_offset = np.zeros_like(yprof)
    interpolant = interp1d(xprof, yprof, kind='cubic', fill_value=(yprof[0], yprof[-1]), bounds_error=False)
    for i in range(len(xprof)):
        xi = xprof[i]
        xmin = abs(xi - xoffset)
        xmax = xi + xoffset

        xint = np.linspace(xmin, xmax, Nint)
        yint = interpolant(xint)
        integrand = yint * xint
        yprof_offset[i] = np.trapz(integrand, xint)

    yprof_offset /= (2 * xprof * xoffset)
    return yprof_offset


def f_model_with_offset(r, M500c, m12, fEdd, percentiles=[16, 50, 84], Nsamples=1000, Nint=100, use_tqdm=True):
    r""" 
    Computes the best-fitting profile given M500c, M12 and fEdd, and applies the centre offset to it, also 
    given by its best-fitting mu and sigma.

    Arguments:
        - r: 1D array of radii at which to evaluate the profile
        - M500c, m12, fEdd: the parameters to evaluate the profile at
        - percentiles: the percentiles to compute for the offset profiles
        - Nsamples: the number of samples to use for the averaging over the offset distribution (default: 1000)
        - Nint: the number of points to use for the numerical integration (default: 100)
        - tqdm: whether to use tqdm for the loop over samples (default: True)

    Returns:
        - yprof_offset, the profile after applying the offset, evaluated at the same r coordinates.
        - yprof_offset_percentiles, the profiles corresponding to the given percentiles after applying the offset 
            
    """
    xxx = r.copy()
    yyy = model_z2.f_model(xxx, M500c, m12, fEdd)

    mulog, sigmalog = model_z2.variables_offset_model(M500c, m12, fEdd)

    logdeltar_distro = np.random.normal(loc=mulog, scale=sigmalog, size=Nsamples)
    deltar = 10**logdeltar_distro

    proflist = []
    for i in tqdm(range(Nsamples), desc="Applying offsets", disable=not use_tqdm):
        proflist.append(apply_offset(xxx, yyy, deltar[i], Nint=Nint))
    proflist = np.array(proflist)

    profmean = apply_offset(xxx, yyy, 10**mulog, Nint=Nint)
    profpercentiles = np.percentile(proflist, percentiles, axis=0)

    return profmean, profpercentiles


def comoving_to_physical_density(n, z):
    """ 
    Convert a comoving density to a physical density at redshift z.
    """
    return n * (1 + z)**3


def physical_to_comoving_density(n, z):
    """ 
    Convert a physical density at redshift z to a comoving density.
    """
    return n / (1 + z)**3   


def comoving_to_physical_radius(r, z):
    """ 
    Convert a comoving radius to a physical radius at redshift z.
    """
    return r / (1 + z)


def physical_to_comoving_radius(r, z):
    """ 
    Convert a physical radius at redshift z to a comoving radius.
    """
    return r * (1 + z)
