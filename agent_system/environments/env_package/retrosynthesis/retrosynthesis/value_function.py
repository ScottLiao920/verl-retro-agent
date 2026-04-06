import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


def smiles_to_fp(s, fp_dim=2048, pack=False):
    mol = Chem.MolFromSmiles(s)
    if not mol:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=fp_dim)
    onbits = list(fp.GetOnBits())
    arr = np.zeros(fp.GetNumBits(), dtype=float)
    arr[onbits] = 1

    if pack:
        arr = np.packbits(arr)

    return arr


def batch_smiles_to_fp(s_list, fp_dim):
    fps = []
    for s in s_list:
        fps.append(smiles_to_fp(s, fp_dim))
    fps = np.array(fps)

    assert fps.shape[0] == len(s_list) and fps.shape[1] == fp_dim

    return fps

class ValueMLPNumpy:
    def __init__(self, w1=None, b1=None, w2=None, b2=None):
        self.w1 = w1
        self.b1 = b1
        self.w2 = w2
        self.b2 = b2

    def numpy_sequential_forward(self, x_np):
        """
        Performs the forward pass for the sequential model using NumPy.
        
        Args:
            x_np (np.ndarray): Input array of shape (batch_size, 2048)
            
        Returns:
            np.ndarray: The network's final output.
        """
        # (0): Linear(in_features=2048, out_features=128, bias=True)
        z1 = x_np @ self.w1.T + self.b1
        
        # (1): ReLU()
        a1 = np.maximum(0, z1)
        
        # (2): Dropout(p=0.1) is skipped because we are in evaluation mode.
        # In eval mode, dropout is an identity function (it does nothing).
        
        # (3): Linear(in_features=128, out_features=1, bias=True)
        output = a1 @ self.w2.T + self.b2
        # Apply log(1 + exp(x)) activation (softplus)
        output = np.log(1 + np.exp(output))
        return output

    def load_vars(self, ckpt_path):
        import pickle
        with open(ckpt_path, 'rb') as f:
            state_dict = pickle.load(f)
        
        self.w1 = state_dict['layers.0.weight']
        self.b1 = state_dict['layers.0.bias']
        self.w2 = state_dict['layers.3.weight']
        self.b2 = state_dict['layers.3.bias']
    
    def __call__(self, x_nps):
        return self.numpy_sequential_forward(x_nps)