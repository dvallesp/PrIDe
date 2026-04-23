import pickle, json
import numpy as np

### Data for the fit at z=2 (paper II)
with open('protoICMdensities/data/gmm_Pspace_z2_with_transforms.pkl', 'rb') as f:
    gmm_Pspace_z2_with_transforms = pickle.load(f)['gmm']
with open('protoICMdensities/data/fitparams_z2.json', 'r') as f:
    fitparams_z2 = np.array(json.load(f))