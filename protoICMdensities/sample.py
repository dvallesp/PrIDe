import numpy as np

def inverse_sample_1d(pdf_function, Nsamples, xmin=-1, xmax=1, ngrid=1000, verbose=False):
    iterate = True
    while iterate:
        x = np.linspace(xmin, xmax, ngrid)
        p = pdf_function(x)
        p = np.clip(p, 0, np.inf) # Ensure the integral is not going to diverge
        
        ## Iterate if we didn't properly fix the range; but we really should do it when calling the function though!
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