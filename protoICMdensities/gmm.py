import numpy as np 

gmm = None 

""" 
These functions are used to model the PDF of the three global parameters (logM500c, M12, fEdd).
The GMM is fitted in a transformed space (x, y, z) to reduce the skewness of the data.
The transformations are:
- x = logM500c (no transformation)
- y = sqrt(M12)
- z = sqrt(fEdd)

These functions serve the purpose of transforming these input parameters to the GMM latent parameters.

The function score_sample takes as input the three global parameters, applies the transformations, 
evaluates the GMM PDF in the transformed space, and then applies the Jacobian of the transformation 
to return the PDF in the original space.
"""

def load_gmm(gmmfunction):
    global gmm
    gmm = gmmfunction

def transform_x(x):
    """
    From logM500c to x (no transformation)
    """
    return x

def transform_y(y):
    """
    From M12 to y (sqrt transformation)
    """
    return np.sqrt(y)

def transform_z(z):
    """ 
    From fEdd to z (sqrt transformation)
    """
    return np.sqrt(z)

def inverse_transform_x(x):
    """ 
    From x to logM500c (no transformation)
    """
    return x

def inverse_transform_y(y):
    """
    From y to M12 (inverse of sqrt transformation)
    """
    return y**2

def inverse_transform_z(z):
    """ 
    From z to fEdd (inverse of sqrt transformation)
    """
    return z**2

def transform_derivative_x(x):
    """
    d x / d logM500c (derivative of the transformation)
    """
    return 1

def transform_derivative_y(y):
    """
    d y / d M12 (derivative of the transformation)
    """
    return np.nan_to_num(1/(2*np.sqrt(y)), posinf=0., neginf=0.)

def transform_derivative_z(z):
    """
    d z / d fEdd (derivative of the transformation)
    """
    return np.nan_to_num(1/(2*np.sqrt(z)), posinf=0., neginf=0.)

def score_sample(logM500c, M12, fEdd, do_meshgrid=False):
    """ 
    Returns the PDF value at the given input parameters.

    The input can either be:
    - scalars: in this case, the output is a scalar PDF value at the given input parameters
    - 1d arrays: in this case, the output is a 1d array of PDF values at the given input parameters
    - if do_meshgrid=True, the input can be 1d arrays of different lengths, in which case the output is a 
        3d array of PDF values at the meshgrid of input parameters; the output is reshaped to have dimensions 
        (len(logM500c), len(M12), len(fEdd)).
    """
    reshape_array=False
    if np.isscalar(logM500c):
        logM500c = np.array([logM500c])
        M12 = np.array([M12])
        fEdd = np.array([fEdd])
    if do_meshgrid:
        n1, n2, n3 = len(logM500c), len(M12), len(fEdd)
        #XVARS = np.array(np.meshgrid(logM500c, M12, fEdd, indexing='ij')).T.reshape(-1, 3)
        XVARS = np.stack(np.meshgrid(logM500c, M12, fEdd, indexing='ij'), axis=-1).reshape(-1, 3)
        logM500c = XVARS[:, 0]
        M12 = XVARS[:, 1]
        fEdd = XVARS[:, 2]
        reshape_array = True

    x = np.array([[transform_x(logM500c), transform_y(M12), transform_z(fEdd)]])[0].T
    prob = np.exp(gmm.score_samples(x))
    prob *= transform_derivative_x(inverse_transform_x(x[:, 0])) * transform_derivative_y(inverse_transform_y(x[:, 1])) * transform_derivative_z(inverse_transform_z(x[:, 2]))
    
    if reshape_array:
        prob = prob.reshape(n1, n2, n3).T
    return prob