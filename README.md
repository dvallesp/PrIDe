# PrIDe: protoICMdensities

<div style="height: 80%; overflow: hidden;">
  <img src="./logo/pride_logo.png" style="width: 100%; object-fit: cover;">
</div>

`PrIDe` (the `protoICMdensities` package) provides comoving electron density profiles for the intracluster medium (ICM) of protoclusters. It implements the models for the electron density profile $n_e(r)$, the centre-offset distribution $\Delta_r$, and the Gaussian mixture model (GMM) fitted to the parameter space, as presented in Vallés-Pérez, Bonafede & Dolag (A&A accepted; *soon in arXiv*)

## Installation

Clone the repository:

```bash
git clone https://github.com/dvallesp/PrIDe
```

## Quick start

Load the pre-fitted GMM and import the package:

```python
import numpy as np
import sys
sys.path.append('/path/to/PrIDe/folder')
import protoICMdensities as PrIDe

PrIDe.gmm.load_gmm(PrIDe.fitdata.gmm_Pspace_z2_with_transforms)
```

## Usage

### Density profile for known global properties

If the global properties of the system are known, evaluate the model on a grid of radii:

```python
M500c = 8e13   # halo mass
M12 = 0.5      # stellar mass ratio between the most massive satellite and the BCG (see paper for definition)
fEdd = 0.1     # Eddington ratio of the central SMBH (see paper for definition)

x = np.geomspace(1e-2, 3, 200)  # r / R500c
ne = PrIDe.model_z2.f_model(x, M500c, M12, fEdd)  # n_e in cm^-3, comoving
```

### Centre offsets

The distribution of centre offsets is lognormal. To evaluate its parameters and apply a central-value offset to a density profile:

```python
mulog, sigmalog = PrIDe.model_z2.variables_offset_model(M500c, M12, fEdd)
ne_off = PrIDe.transform.apply_offset(x, ne, 10**mulog)
```

This numerically solves the integral for the displaced profile (see the paper for the equation). To study the full range of miscentring effects under the lognormal distribution of offsets, use `PrIDe.transform.f_model_with_offset`.

### Marginalising over unknown parameters

You can fix some parameters, assign probability density functions to others, and marginalise over the rest. This produces an ensemble of profiles from which you can compute summary statistics such as credible intervals.

```python
Nsamples = int(1e5)
logM500_fix = 14  # fixed value (log10 M500c, see note below)
M12_pdf = lambda x: np.exp(-0.5 * ((x - 0.3) / 0.05)**2)  # Gaussian prior on M12

samples = PrIDe.sample.sample_parameter_space(
    Nsamples,
    fixed_params={'x': logM500_fix, 'y': None, 'z': None},
    custom_pdf_params={'x': None, 'y': M12_pdf, 'z': None},
)

ne_ensemble = np.array([PrIDe.model_z2.f_model(x, *s) for s in samples])
```

Each row of `ne_ensemble` is one realisation of $n_e(r)$, so percentiles across axis 0 give pointwise credible intervals:

```python
median = np.median(ne_ensemble, axis=0)
lo, hi = np.percentile(ne_ensemble, [16, 84], axis=0)
```

## Parameter conventions

In `sample_parameter_space`, the parameters are labelled `'x'`, `'y'`, and `'z'`. Setting one to `None` leaves it to be sampled, and a number fixes it. A callable in `custom_pdf_params` defines its prior.

## Citation

If you use this package, please cite:

```bibtex
[BibTeX entry for the paper, once it is published]
```

## License

The code is licensed under the GNU GPL 3.0. Attribution for the use of the library, the fitting models, and any work derived from this is due to David Vallés-Pérez.

## Contact

[David Vallés-Pérez](mailto:david.valles-perez@uv.es)
