import numpy as np
from . import gmm

def inverse_sample_1d(pdf_function, Nsamples, xmin=-1, xmax=1, ngrid=1000, verbose=False):
    r""" 
    Sample a one-dimensional probability distribution function (PDF) using inverse transform sampling.

    Arguments:
        - pdf_function: a function that takes a 1D array of x values and returns the corresponding PDF values; 
                the PDF does not need to be normalised, but it should be non negative and integrable within 
                (xmin, xmax)
        - Nsamples: the number of samples to draw from the distribution
        - xmin, xmax: the range within which to sample; 
                the function will automatically adjust the range if the PDF is not negligible at the boundaries,
                but it's good to set it a priori to avoid unnecessary iterations. 
                Note: these parameters do not serve to sample only within a range; this has to be done by the caller
                    by setting the PDF to zero outside the desired range.
        - ngrid: the number of points for the inverse transform
        - verbose: whether to print information about the iterative range adjustment process

    Returns:
        - samples: a 1D array of samples drawn from the distribution defined by pdf_function
    """
    iterate = True
    while iterate:
        x = np.linspace(xmin, xmax, ngrid)
        p = pdf_function(x)
        p = np.clip(p, 0, np.inf) # Ensure the integral is not going to diverge
        
        ## Iterate if we didn't properly set the range; but we really should do it when calling the function, though!
        pmax = p.max()
        pleft = p[0]
        pright = p[-1]
        if pleft > 1e-5*pmax:
            xmin -= 0.5*(x[-1]-x[0])
        if pright > 1e-5*pmax:
            xmax += 0.5*(x[-1]-x[0])
        if pleft <= 1e-5*pmax and pright <= 1e-5*pmax:
            iterate = False

        if iterate:
            if verbose:
                print(f"p(left)={pleft:.2e}, p(right)={pright:.2e}, pmax={pmax:.2e}")
                print(f"Adjusting range to [{xmin:.2f}, {xmax:.2f}] to capture the tails of the distribution.")
            continue
        ## Finish iterative range adjustment

        cdf = np.cumsum(p) 
        cdf /= cdf[-1] # Normalise the cdf

        u = np.random.rand(Nsamples)
        samples = np.interp(u, cdf, x)

        return samples
    

def sample_parameter_space(N,
                            fixed_params = {'x': None, 'y': None, 'z': None},
                            custom_pdf_params = {'x': None, 'y': None, 'z': None},
                            bounds_params = {'x': [13, 15], 'y': [0, 1], 'z': [0, 0.7]},
                            variable_names = ['x', 'y', 'z'],
                            pdf_operation_on_samples = {'x': None, 'y': lambda y: y**2, 'z': lambda z: z**2},
                            pdf_operation_on_samples_inverse = {'x': None, 'y': lambda y: np.sqrt(y), 'z': lambda z: np.sqrt(z)},
                            final_transform_variables = {'x': lambda x: 10**x, 'y': lambda y: y, 'z': lambda z: z},
                            verbose=False):
    r"""
    Obtains samples of the parameter space defined by the GMM, with the possibility to fix some parameters to given 
        values, or to sample some parameters from custom PDFs instead of the GMM, and to account for the necessary
        transformations of the variables for the GMM. 

    Arguments:
        - N: the number of samples to draw
        - fixed_params: a dictionary with keys 'x', 'y', 'z' and values either None (if the variable is not fixed) or 
            a scalar value to which to fix the variable
        - custom_pdf_params: a dictionary with keys 'x', 'y', 'z' and values either None (if the variable is not 
            sampled from a custom PDF) or a function that takes a 1D array of x values and returns the corresponding 
            PDF values; the PDF does not need to be normalised, but it should be non negative and integrable within 
            the bounds defined
        - bounds_params: a dictionary with keys 'x', 'y', 'z' and values [min, max] defining the bounds within which 
            to sample each variable; 
        - variable_names: a list of the variable names, in the order corresponding to the GMM input space 
            (default: ['x', 'y', 'z'])
        - pdf_operation_on_samples: a dictionary with keys 'x', 'y', 'z' and values either None (if no operation is to 
            be applied) or a function that takes a 1D array of x values and returns the corresponding transformed values.
            This operation is the one applied to go from the GMM input space to the original variable space.
        - pdf_operation_on_samples_inverse: a dictionary with keys 'x', 'y', 'z' and values either None (if no operation is to 
            be applied) or a function that takes a 1D array of x values and returns the corresponding transformed values. 
            This operation is the one applied to go from the original variable space to the GMM input space.
            That is to say, it is the inverse of the operation defined in pdf_operation_on_samples.
        - final_transform_variables: a dictionary with keys 'x', 'y', 'z' and values either None (if no operation is to 
            be applied) or a function that takes a 1D array of x values and returns the corresponding transformed values. 
            This operation is applied at the end, and does not affect the sampling process.
        - verbose: whether to print information about the sampling process

    Returns:
        - samples: a 2D array of shape (N, len(variable_names)) with the sampled parameter values.
    """
    custom_pdf_variables = [v for v in variable_names if custom_pdf_params[v] is not None]
    fixed_pdf_variables = [v for v in variable_names if fixed_params[v] is not None]
    free_variables = [v for v in variable_names if (v not in custom_pdf_variables and v not in fixed_pdf_variables)]

    if gmm.gmm is None:
        raise ValueError("GMM model not loaded. Please load the GMM model before sampling the parameter space.")

    # weights, means and covs are to be defined from the gmm, to be loaded from the submodule gmm.py
    weights = gmm.gmm.weights_
    means = gmm.gmm.means_
    covs = gmm.gmm.covariances_

    dim = {v: i for i, v in enumerate(variable_names)} # map variable names to indices of the array
    K = len(weights) # number of gmm components
    ndim = len(variable_names) # number of dimensions

    samples = np.zeros((N, ndim))

    # The 'custom' variables are sampled from their PDFs,
    for v in custom_pdf_variables:
        i = dim[v]
        operation = pdf_operation_on_samples_inverse[v]
        if operation is None:
            operation = lambda x: x
        samples[:, i] = operation(inverse_sample_1d(custom_pdf_params[v], N, 
                                                    xmin=bounds_params[v][0], xmax=bounds_params[v][1])
        )
        
    # The fixed variables are even easier! 
    for v in fixed_pdf_variables:
        i = dim[v]
        operation = pdf_operation_on_samples_inverse[v]
        if operation is None:
            operation = lambda x: x
        samples[:, i] = operation(fixed_params[v])

    if len(free_variables) > 0:
        # Now, let's carefully go through the free variables, subject to the conditional distribution given by the 
        # custom and fixed ones! 
        u_idx = [dim[v] for v in custom_pdf_variables + fixed_pdf_variables]
        v_idx = [dim[v] for v in free_variables]
        
        # We will do the summations in log space... although in 3d this should still be fine without it, but just in case!
        logw = np.log(weights)
        logp_k = np.zeros((N, K))

        # This is the conditional distribution of the free variables given the custom+fixed ones, for each component.
        # Then we will sum over the components according to their weights to sample the total conditional distribution.
        for k in range(K):
            mu = means[k]
            sigma = covs[k]

            if len(u_idx) > 0:
                mu_u = mu[u_idx]
                sigma_uu = sigma[np.ix_(u_idx, u_idx)]

                diff = samples[:, u_idx] - mu_u

                inv = np.linalg.inv(sigma_uu)
                sign, logdet = np.linalg.slogdet(sigma_uu)

                # here we compute diff.T @ inv @ diff for each sample, which is the exponent of the Gaussian; we can do it efficiently with einsum
                quad = np.einsum('ij,jk,ik->i', diff, inv, diff)

                logp = -0.5 * (quad + logdet + len(u_idx)*np.log(2*np.pi))
            else:
                logp = 0.

            logp_k[:, k] = logw[k] + logp

        logp_k -= logp_k.max(axis=1, keepdims=True) # just to normalise the probabilities, i.e. the largest is 0, so I don't get crazy numbers when taking the exponential
        p_k = np.exp(logp_k)
        p_k /= p_k.sum(axis=1, keepdims=True) # normalise the probabilities

        ks = np.array([np.random.choice(K, p=p_k[i]) for i in range(N)]) # sample the component for each sample according to the probabilities

        for k in range(K):
            idx = np.where(ks == k)[0]
            if len(idx) == 0:
                continue 

            mu = means[k]
            sigma = covs[k]

            if len(u_idx) > 0:
                mu_u = mu[u_idx]
                mu_v = mu[v_idx]

                sigma_uu = sigma[np.ix_(u_idx, u_idx)]
                sigma_vv = sigma[np.ix_(v_idx, v_idx)]
                sigma_vu = sigma[np.ix_(v_idx, u_idx)]

                inv_uu = np.linalg.inv(sigma_uu)

                u_vals = samples[idx][:, u_idx]

                cond_mean = mu_v + (sigma_vu @ inv_uu @ (u_vals - mu_u).T).T
                cond_cov = sigma_vv - sigma_vu @ inv_uu @ sigma_vu.T
            else:
                cond_mean = np.tile(mu[v_idx], (len(idx), 1))
                cond_cov = sigma[np.ix_(v_idx, v_idx)]

            samples[idx[:, None], v_idx] = np.random.multivariate_normal(
                np.zeros(len(v_idx)), cond_cov, size=len(idx)
            ) + cond_mean

        for v in free_variables + custom_pdf_variables + fixed_pdf_variables:
            i = dim[v]
            if pdf_operation_on_samples[v] is not None:
                samples[:, i] = pdf_operation_on_samples[v](samples[:, i])

    # Remove any sample out of bounds and resample until we have N samples within bounds; 
    within_bounds = np.ones(N, dtype=bool)
    for v in variable_names:
        i = dim[v]
        within_bounds &= (samples[:, i] >= bounds_params[v][0]) & (samples[:, i] <= bounds_params[v][1])
    while np.sum(~within_bounds) > 0:
        n_resample = np.sum(~within_bounds)
        if verbose:
            print(f"Resampling {n_resample} samples out of bounds...")

        new_samples = sample_parameter_space(n_resample, fixed_params, custom_pdf_params, bounds_params, 
                                             variable_names, pdf_operation_on_samples, 
                                             final_transform_variables={'x': lambda x: x, 'y': lambda y: y, 'z': lambda z: z}, 
                                             verbose=verbose)
        samples[~within_bounds] = new_samples

        within_bounds = np.ones(N, dtype=bool)
        for v in variable_names:
            i = dim[v]
            within_bounds &= (samples[:, i] >= bounds_params[v][0]) & (samples[:, i] <= bounds_params[v][1])

    for v in variable_names:
        i = dim[v]
        samples[:, i] = final_transform_variables[v](samples[:, i])
    
    return samples