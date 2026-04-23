import numpy as np 

gmm = None 

def load_gmm(gmmfunction):
    global gmm
    gmm = gmmfunction

def transform_x(x):
    return x

def transform_y(y):
    return np.sqrt(y)

def transform_z(z):
    return np.sqrt(z)

def inverse_transform_x(x):
    return x

def inverse_transform_y(y):
    return y**2

def inverse_transform_z(z):
    return z**2

def transform_derivative_x(x):
    return 1

def transform_derivative_y(y):
    return np.nan_to_num(1/(2*np.sqrt(y)), posinf=0., neginf=0.)

def transform_derivative_z(z):
    return np.nan_to_num(1/(2*np.sqrt(z)), posinf=0., neginf=0.)

def score_sample(logM500c, M12, fEdd, do_meshgrid=False):
    reshape_array=False
    if np.isscalar(logM500c):
        logM500c = np.array([logM500c])
        M12 = np.array([M12])
        fEdd = np.array([fEdd])
    if do_meshgrid:
        n1, n2, n3 = len(logM500c), len(M12), len(fEdd)
        XVARS = np.array(np.meshgrid(logM500c, M12, fEdd, indexing='ij')).T.reshape(-1, 3)
        logM500c = XVARS[:, 0]
        M12 = XVARS[:, 1]
        fEdd = XVARS[:, 2]
        reshape_array = True

    x = np.array([[transform_x(logM500c), transform_y(M12), transform_z(fEdd)]])[0].T
    prob = np.exp(gmm.score_samples(x))
    prob *= transform_derivative_x(inverse_transform_x(x[:, 0])) * transform_derivative_y(inverse_transform_y(x[:, 1])) * transform_derivative_z(inverse_transform_z(x[:, 2]))
    
    if reshape_array:
        prob = prob.reshape(n1, n2, n3)
        ## This is untested for n1 != n2 != n3, I should really check!
    return prob