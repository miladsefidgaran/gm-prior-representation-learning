import torch

class Regularizer(object):
    def __init__(self, cfg_reg, dim_lv, device, *args, **kwargs):
        # Initiating all configuration hyperparameters
        for spec_name,spec_value in cfg_reg.items():
            setattr(self,spec_name,spec_value)
        
        self.device = device
        self.dim_lv = dim_lv        

        return
    
    # compute the regularization
    def compute(self,*args, **kwargs):
        return torch.tensor(0.0).to(self.device)
    
    # needed procedure to update the hyperparameters of the regularizer
    def update_regularizer_parameters(self,*args, **kwargs):
        return
    
    # sampling from lv using the hyperparameters of the regularizer
    def sample_lv(self,*args, **kwargs):
        sampled_lv = torch.tensor(0.0).to(self.device)
        label = torch.tensor(0).to(self.device)
        weights = torch.tensor(1).to(self.device)

        return weights, sampled_lv, label

         
    