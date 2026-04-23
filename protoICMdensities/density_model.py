import numpy as np

def density_term1(r, n0, rc, alpha, beta, n02, rc2, beta2, nout):
    """ 
    Outer beta component: amplitude n0, core radius rc, inner slope alpha/2, outer slope 3*beta.

    r is the radius at which to evaluate the density; it can be a scalar or an array.
    """
    term1 = n0**2 * (r/rc)**(-alpha) / (1 + (r/rc)**2)**(3*beta - alpha/2) 
    term1 *= 2**(3*beta - alpha/2) # to remove covariance with n0
    return np.sqrt(term1)

def density_term2(r, n0, rc, alpha, beta, n02, rc2, beta2, nout):
    """ 
    Inner beta component: amplitude n02, core radius rc2, inner slope 0, outer slope 3*beta2.

    r is the radius at which to evaluate the density; it can be a scalar or an array.
    """
    term2 = n02**2 * (1 + (r/rc2)**2)**(-3*beta2)
    term2 *= 2**(3*beta2) # to remove covariance with n02
    return np.sqrt(term2)

def density_constant(r, n0, rc, alpha, beta, n02, rc2, beta2, nout):
    """ 
    Constant density term, with amplitude nout.

    r is the radius at which to evaluate the density; it can be a scalar or an array.
    """
    return nout * np.ones_like(r)

def densitymodel(r, n0, rc, alpha, beta, n02, rc2, beta2, nout):
    """ 
    Basic, 8-parameter model for the protoICM density profile.
    It consists of two beta components (the outer one with a non-zero inner slope) and a constant term.
    The three components are added in quadrature to smoothly transition between them, and for analogy with emission measures.

    r is the radius at which to evaluate the density; it can be a scalar or an array.

    The parameters are:
    - n0: amplitude of the outer beta component
    - rc: core radius of the outer beta component
    - alpha: inner slope of the outer beta component (alpha/2)
    - beta: outer slope of the outer beta component (3*beta)
    - n02: amplitude of the inner beta component
    - rc2: core radius of the inner beta component
    - beta2: outer slope of the inner beta component (3*beta2)
    - nout: amplitude of the constant density term

    Returns:
    - density: the value of the density profile at radius r, given the parameters.
    """
    term1 = density_term1(r, n0, rc, alpha, beta, n02, rc2, beta2, nout)**2
    term2 = density_term2(r, n0, rc, alpha, beta, n02, rc2, beta2, nout)**2
    nout = density_constant(r, n0, rc, alpha, beta, n02, rc2, beta2, nout)**2
    return np.sqrt(term1 + term2 + nout)