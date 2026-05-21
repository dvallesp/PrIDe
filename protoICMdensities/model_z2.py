""" 
This file implements the 110-parameter model of Paper II.

The 8 model parameters, as well as the 3 parameters for the log-parabola for the uncertainty,
are all computed as a quadratic function of the 3 global parameters (mass, 1st to 2nd galaxy mass 
ratio, average Eddington ratio of the central SMBH).
"""

import numpy as np
from . import density_model
from . import fitdata

params = fitdata.fitparams_z2.copy()
params_offset = fitdata.fit_offsets_BCGgas_z2.copy()

### Density model
def variables_f_to_densitymodel(M500c, m12, fEdd):
    r""" 
    This function takes the global parameters (M500c, m12, fEdd) and computes the 11 parameters of the density model 
        and its uncertainty, using the quadratic functions defined by the fit parameters in fitdata.py.

    Arguments:
        - M500c: the mass of the halo
        - m12: the 1st to 2nd galaxy mass ratio
        - fEdd: the average Eddington ratio of the central SMBH

    Returns:
        - n0, rc, alpha, beta, n02, rc2, beta2, nout, sigma0, sigma1, rsigma0: the parameters of the density model 
            and its uncertainty, computed from the global parameters.
    """
    logn0_0, logn0_M1, logn0_M2, logn0_D1, logn0_D2, logn0_f1, logn0_f2, logn0_MD, logn0_Mf, logn0_Df, \
    logrc_0, logrc_M1, logrc_M2, logrc_D1, logrc_D2, logrc_f1, logrc_f2, logrc_MD, logrc_Mf, logrc_Df, \
    alpha_0, alpha_M1, alpha_M2, alpha_D1, alpha_D2, alpha_f1, alpha_f2, alpha_MD, alpha_Mf, alpha_Df, \
    beta_0, beta_M1, beta_M2, beta_D1, beta_D2, beta_f1, beta_f2, beta_MD, beta_Mf, beta_Df, \
    logn02_0, logn02_M1, logn02_M2, logn02_D1, logn02_D2, logn02_f1, logn02_f2, logn02_MD, logn02_Mf, logn02_Df, \
    logrc2_0, logrc2_M1, logrc2_M2, logrc2_D1, logrc2_D2, logrc2_f1, logrc2_f2, logrc2_MD, logrc2_Mf, logrc2_Df, \
    beta2_0, beta2_M1, beta2_M2, beta2_D1, beta2_D2, beta2_f1, beta2_f2, beta2_MD, beta2_Mf, beta2_Df, \
    lognout_0, lognout_M1, lognout_M2, lognout_D1, lognout_D2, lognout_f1, lognout_f2, lognout_MD, lognout_Mf, lognout_Df, \
    sigma0_0, sigma0_M1, sigma0_M2, sigma0_D1, sigma0_D2, sigma0_f1, sigma0_f2, sigma0_MD, sigma0_Mf, sigma0_Df, \
    sigma1_0, sigma1_M1, sigma1_M2, sigma1_D1, sigma1_D2, sigma1_f1, sigma1_f2, sigma1_MD, sigma1_Mf, sigma1_Df, \
    logrsigma0_0, logrsigma0_M1, logrsigma0_M2, logrsigma0_D1, logrsigma0_D2, logrsigma0_f1, logrsigma0_f2, logrsigma0_MD, logrsigma0_Mf, logrsigma0_Df = params

    logM = np.log10(M500c/1e13)

    logn0 = logn0_0 + logn0_M1 * logM + logn0_M2 * logM**2 + logn0_D1 * m12 + logn0_D2 * m12**2 + logn0_f1 * fEdd + logn0_f2 * fEdd**2 + logn0_MD*logM*m12 + logn0_Mf*logM*fEdd + logn0_Df*m12*fEdd
    logrc = logrc_0 + logrc_M1 * logM + logrc_M2 * logM**2 + logrc_D1 * m12 + logrc_D2 * m12**2 + logrc_f1 * fEdd + logrc_f2 * fEdd**2 + logrc_MD*logM*m12 + logrc_Mf*logM*fEdd + logrc_Df*m12*fEdd
    alpha = alpha_0 + alpha_M1 * logM + alpha_M2 * logM**2 + alpha_D1 * m12 + alpha_D2 * m12**2 + alpha_f1 * fEdd + alpha_f2 * fEdd**2 + alpha_MD*logM*m12 + alpha_Mf*logM*fEdd + alpha_Df*m12*fEdd
    beta = beta_0 + beta_M1 * logM + beta_M2 * logM**2 + beta_D1 * m12 + beta_D2 * m12**2 + beta_f1 * fEdd + beta_f2 * fEdd**2 + beta_MD*logM*m12 + beta_Mf*logM*fEdd + beta_Df*m12*fEdd
    logn02 = logn02_0 + logn02_M1 * logM + logn02_M2 * logM**2 + logn02_D1 * m12 + logn02_D2 * m12**2 + logn02_f1 * fEdd + logn02_f2 * fEdd**2 + logn02_MD*logM*m12 + logn02_Mf*logM*fEdd + logn02_Df*m12*fEdd
    logrc2 = logrc2_0 + logrc2_M1 * logM + logrc2_M2 * logM**2 + logrc2_D1 * m12 + logrc2_D2 * m12**2 + logrc2_f1 * fEdd + logrc2_f2 * fEdd**2 + logrc2_MD*logM*m12 + logrc2_Mf*logM*fEdd + logrc2_Df*m12*fEdd
    beta2 = beta2_0 + beta2_M1 * logM + beta2_M2 * logM**2 + beta2_D1 * m12 + beta2_D2 * m12**2 + beta2_f1 * fEdd + beta2_f2 * fEdd**2 + beta2_MD*logM*m12 + beta2_Mf*logM*fEdd + beta2_Df*m12*fEdd
    lognout = lognout_0 + lognout_M1 * logM + lognout_M2 * logM**2 + lognout_D1 * m12 + lognout_D2 * m12**2 + lognout_f1 * fEdd + lognout_f2 * fEdd**2 + lognout_MD*logM*m12 + lognout_Mf*logM*fEdd + lognout_Df*m12*fEdd
    sigma0 = sigma0_0 + sigma0_M1 * logM + sigma0_M2 * logM**2 + sigma0_D1 * m12 + sigma0_D2 * m12**2 + sigma0_f1 * fEdd + sigma0_f2 * fEdd**2 + sigma0_MD*logM*m12 + sigma0_Mf*logM*fEdd + sigma0_Df*m12*fEdd
    sigma1 = sigma1_0 + sigma1_M1 * logM + sigma1_M2 * logM**2 + sigma1_D1 * m12 + sigma1_D2 * m12**2 + sigma1_f1 * fEdd + sigma1_f2 * fEdd**2 + sigma1_MD*logM*m12 + sigma1_Mf*logM*fEdd + sigma1_Df*m12*fEdd
    logrsigma0 = logrsigma0_0 + logrsigma0_M1 * logM + logrsigma0_M2 * logM**2 + logrsigma0_D1 * m12 + logrsigma0_D2 * m12**2 + logrsigma0_f1 * fEdd + logrsigma0_f2 * fEdd**2 + logrsigma0_MD*logM*m12 + logrsigma0_Mf*logM*fEdd + logrsigma0_Df*m12*fEdd

    n0 = 10**logn0 
    n02 = 10**logn02
    nout = 10**lognout
    rc = 10**logrc
    rc2 = 10**logrc2
    rsigma0 = 10**logrsigma0
    return n0, rc, alpha, beta, n02, rc2, beta2, nout, sigma0, sigma1, rsigma0 ### I stop here after just including the variables here; I should add them to all functions below, initial, bounds, ...

def f_model(r, M500c, m12, fEdd):
    r"""
    Compute the comoving electron number density at a given radius using the density model at z=2.

    Arguments:
        - r: the radius at which to compute the density (scalar or array)
        - M500c: the mass of the halo
        - m12: the 1st to 2nd galaxy mass ratio
        - fEdd: the average Eddington ratio of the central SMBH

    Returns:
        - the density at radius r
    """
    variables_densitymodel = variables_f_to_densitymodel(M500c, m12, fEdd)
    return density_model.densitymodel(r, *variables_densitymodel[:-3])

def f_sigma(r, M500c, m12, fEdd):
    r""" 
    Compute the uncertainty (in dex) on the comoving electron number density at a given radius using the density model at z=2, 
        given by a log-parabola with parameters sigma0, sigma1, rsigma0, which are computed from the global parameters 

    Args:
        - r: the radius at which to compute the uncertainty (scalar or array)
        - M500c: the mass of the halo
        - m12: the 1st to 2nd galaxy mass ratio
        - fEdd: the average Eddington ratio of the central SMBH

    Returns:
        - the uncertainty on the density at radius r, in dex
    """
    variables_densitymodel = variables_f_to_densitymodel(M500c, m12, fEdd)
    n0, rc, alpha, beta, n02, rc2, beta2, nout, sigma0, sigma1, rsigma0 = variables_densitymodel
    sigma = sigma0 + sigma1 * np.log10(r/rsigma0)**2
    return sigma


### Centre offset model
def variables_offset_model(M500c, m12, fEdd):
    """
    Compute the parameters of the log-normal distribution for the centre offsets, given the global parameters, 
        using the quadratic functions defined by the fit parameters in fitdata.py.

    Arguments:
        - M500c: the mass of the halo
        - m12: the 1st to 2nd galaxy mass ratio
        - fEdd: the average Eddington ratio of the central SMBH

    Returns:
        - mulog, sigmalog: the parameters of the log-normal distribution for the centre offsets, 
            computed from the global parameters.
    """
    mulog_0, mulog_M1, mulog_M2, mulog_D1, mulog_D2, mulog_f1, mulog_f2, mulog_MD, mulog_Mf, mulog_Df, \
    sigmalog_0, sigmalog_M1, sigmalog_M2, sigmalog_D1, sigmalog_D2, sigmalog_f1, sigmalog_f2, sigmalog_MD, sigmalog_Mf, sigmalog_Df = \
        params_offset
    
    logM = np.log10(M500c/1e13)

    mulog = mulog_0 + mulog_M1*logM + mulog_M2*logM**2 + mulog_D1*m12 + mulog_D2*m12**2 + mulog_f1*fEdd + mulog_f2*fEdd**2 + \
            mulog_MD*logM*m12 + mulog_Mf*logM*fEdd + mulog_Df*m12*fEdd
    sigmalog = sigmalog_0 + sigmalog_M1*logM + sigmalog_M2*logM**2 + sigmalog_D1*m12 + sigmalog_D2*m12**2 + sigmalog_f1*fEdd + sigmalog_f2*fEdd**2 + \
            sigmalog_MD*logM*m12 + sigmalog_Mf*logM*fEdd + sigmalog_Df*m12*fEdd

    return mulog, sigmalog