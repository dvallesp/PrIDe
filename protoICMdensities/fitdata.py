import pickle, json
import numpy as np
from pathlib import Path

data_path = Path(__file__).parent / "data"

### Data for the fit at z=2 (paper II)
with open(data_path / "gmm_Pspace_z2_with_transforms.pkl", "rb") as f:
    gmm_Pspace_z2_with_transforms = pickle.load(f)['gmm']
with open(data_path / "fitparams_z2.json", "r") as f:
    fitparams_z2 = np.array(json.load(f))
# the filename might be misleading, but this is the one! ;-)
with open(data_path / "fit_offsets_BCGdm_z2.pkl", "rb") as f: 
    fit_offsets_BCGgas_z2 = pickle.load(f)['parameters']