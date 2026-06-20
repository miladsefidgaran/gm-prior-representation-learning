from regularizers.regularizer import Regularizer
from regularizers.functions import KL_DG_SG
import torch

class VIBRegularizer(Regularizer):
    def __init__(self, cfg_reg, dim_lv, device, *args, **kwargs):
        super().__init__(cfg_reg, dim_lv, device)
        return
    
    # compute the regularization
    def compute(self, mu, std, y):
        return KL_DG_SG(mu,torch.clamp(std.pow(2),min=1e-15)).mean()
    
    