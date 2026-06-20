import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F



class model_net(nn.Module): 

    def __init__(self, cfg_model, input_channels, class_size):  
        super(model_net, self).__init__()

        # Initiating all configuration hyperparameters
        for spec_name,spec_value in cfg_model.items():
            setattr(self,spec_name,spec_value)
        
        self.input_channels = input_channels
        self.class_size = class_size

        assert self.model_mode in ['stochastic','deterministic'], "model_mode can be either of stochastic or deterministic."
        self.combined_dim = 2 * self.dim_lv if self.model_mode == 'stochastic' else self.dim_lv
        
        # encoder 
        if self.model_name == 'CNN4':
            self.encode = nn.Sequential(
            nn.Conv2d(self.input_channels, 8, 5, 1, 2),
            nn.Conv2d(8, 8, 5, 1, 2),
            nn.LeakyReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(8, 16, 3, 1, 1),
            nn.Conv2d(16, 16, 3, 1, 1),
            nn.LeakyReLU(),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(1024, 256),
            nn.LeakyReLU(),
            nn.Linear(256, self.combined_dim),
            )
        elif self.model_name == "Resnet":
            print("Resnet Model is chosen!")
            self.encode = models.resnet18(weights="ResNet18_Weights.IMAGENET1K_V1") #getattr(models, "resnet18")(weights=weights)
            self.encode.conv1 = nn.Conv2d(self.input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            input_last = self.encode.fc.in_features
            self.encode.fc = nn.Linear(input_last, self.combined_dim)
        
        # normalization layers
        if self.mean_normalization_flag:
            self.mean_layer_norm = nn.Sequential(torch.nn.LayerNorm([self.dim_lv],elementwise_affine=True))
            
        if self.std_normalization_flag and self.model_mode == 'stochastic':
            self.std_layer_norm = nn.Sequential(torch.nn.LayerNorm([self.dim_lv],elementwise_affine=True))
        
        # decoder
        self.decode = nn.Sequential(nn.Linear(self.dim_lv, self.class_size))

    
    # Forward fucntion
    def forward(self, x, num_sample=1):

        statistics = self.encode(x)
        mu  = statistics[:,:self.dim_lv]
        if self.model_mode == 'stochastic': 
            std = F.softplus(statistics[:,self.dim_lv:]-5,beta=1)
                
        # normalizing mean and std
        if self.mean_normalization_flag:
            mu = self.normalize_mean(mu)
        if self.std_normalization_flag and self.model_mode == 'stochastic':
            std = self.normalize_std(std)
        
        # sampling latent varibale 
        if self.model_mode == 'stochastic':
            encoding = self.reparametrize_n(mu,std,num_sample)
        else:
            encoding = mu
            
        logit = self.decode(encoding)

        return (mu, std), logit
    
    # normalizing mean
    def normalize_mean(self,mu):
        return self.mean_layer_norm(mu)


    # normalizing std
    def normalize_std(self,std):
        return 0.5 * self.std_layer_norm(std)
    
    # smapling using reparametrization trick
    def reparametrize_n(self, mu, std, num_samples=1):
        if num_samples > 1:
            mu = mu.expand(num_samples, *mu.size())
            std = std.expand(num_samples, *std.size())
                
        eps = torch.empty_like(std).normal_()
        return mu + eps * std

    # Model initialization
    def weight_init(self,seed):
        if self.model_name == "CNN4":
            for child in self.children():
                for ii in range(len(child)):
                    if type(child[ii])==nn.LayerNorm:
                        child[ii].track_running_stats = False

            xavier_init(self.encode,seed)

            if self.mean_normalization_flag:
                self.mean_layer_norm[0].weight.data.fill_(1)
                self.mean_layer_norm[0].bias.data.fill_(0)

            if self.std_normalization_flag and self.model_mode == 'stochastic':
                self.std_layer_norm[0].weight.data.fill_(self.dim_lv**0.5/4)
                self.std_layer_norm[0].bias.data.fill_(0)
            
        xavier_init(self.decode,seed)
    

def xavier_init(ms,seed):
    torch.manual_seed(seed)
    for m in ms :
        if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight,gain=nn.init.calculate_gain('relu'))
            m.bias.data.zero_()
            
            