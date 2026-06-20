import torch
import torch.nn.functional as F

from omegaconf import ListConfig

import torch.optim as optim
from torch.optim import lr_scheduler

from regularizers.regularizer_registry import get_regularizer
from src.model import model_net
from src.datasets import return_data



class Solver(object):

    def __init__(self, cfg):

        # Initiating all configuration parameters, except the ones in ['print_only','short_print_only'] and the iterable list variables
        for category_name, specifications in cfg.items():
            if category_name not in ['exception_list_variables','print_only','short_print_only']:
                for spec_name,spec_value in specifications.items():
                    if not isinstance(spec_value,ListConfig) or category_name + '.'+spec_name in cfg.exception_list_variables:
                        setattr(self,spec_name,spec_value)

        
        # Check consistencies of the setup
        self.check_consistencies()
        
        # Some parameter definitions
        self.iter_info = {'global_iter': 0, 'global_epoch': 0, 'first_iter_epoch': True, 'track_stats': self.track_stats, 'track_stats_verbose': self.track_stats_verbose}
                
        # All needed statistics should be saved in the statistics dictionary
        self.statistics = {}
        self.statistics["final_training_acc"] = -1
        self.statistics["final_test_acc"] = -1

        if self.track_stats:
            self.statistics["tested_epochs"] = [] 
            self.statistics["training_acc_list"] = []
            self.statistics["test_acc_list"] = []
        else:
            self.track_training_list = []
            self.track_test_list = []

        # Loading data
        self.data_loader, self.train_size, self.class_size, self.input_channels = return_data(cfg.dataset,self.batch_size)
        
        # Initializating the model
        self.model = model_net(cfg.model,self.input_channels,self.class_size).to(self.device)
        self.model.weight_init(self.seed)

        # Optimizer
        self.optim    = optim.Adam(self.model.parameters(),lr=self.lr,betas=(self.betas_opt_1,self.betas_opt_2))
        self.scheduler = lr_scheduler.ExponentialLR(self.optim,gamma=self.gamma)
        

        # Tensorboard plots to be added
        
        
        # Initializations
        self.regularizer = get_regularizer(self.reg_type, cfg.reg, self.dim_lv, self.device, self.model, cfg.dataset, self.train_size, self.class_size)

    def train(self):
        self.set_mode('train')
        
        for current_epoch in range(self.epoch):
            self.iter_info['first_iter_epoch'] = True
            self.iter_info['global_epoch'] += 1
        
            # Computing Statistics
            self.update_statistics(current_epoch)

            # Tensorboard plots to be added

            # Iteration of each epochs
            for _, (images,labels) in enumerate(self.data_loader['training']):
                self.iter_info['global_iter'] += 1

                x = images.to(self.device)
                y = labels.to(self.device)
                (mu, std), logit = self.model(x)

                # updating the parameters of the self.regularizer
                self.regularizer.update_regularizer_parameters(mu.detach().clone(), std.detach().clone(), y, self.iter_info)
                
                # Computing loss and regularization terms
                classification_loss = F.cross_entropy(logit,y)
                regularization_term = self.regularizer.compute(mu, std, y) 
                total_loss = classification_loss + self.beta * regularization_term

                assert not total_loss.isnan(), f"NaN value; classification_loss = {classification_loss} and regularization_term = {regularization_term} and in epoch: {self.iter_info['global_epoch']} and iteration:{self.iter_info['global_iter']}"

                self.optim.zero_grad()
                total_loss.backward()
                self.optim.step()
                
                # Second Optimization
                if self.second_optimization:
                    sampled_weights, sampled_lv, sample_labels = self.regularizer.sample_lv()
                    logit_samples = self.model.decode(sampled_lv)

                    centers_classification_loss = (F.cross_entropy(logit_samples,sample_labels,reduction = 'none') * sampled_weights).sum()
                    self.optim.zero_grad()
                    centers_classification_loss.backward()
                    self.optim.step()
                

                self.iter_info['first_iter_epoch'] = False
            self.scheduler.step()            

        print("Training finished")
        current_epoch += 1
        self.update_statistics(current_epoch)
        
        return
    

    
    def set_mode(self,mode='train'):
        if mode == 'train' :
            self.model.train()
            self.mode = 'train'
        elif mode == 'eval' :
            self.model.eval()
            self.mode='eval'
        else:
            raise ValueError('mode error. It should be either train or eval')

        
    
    def update_statistics(self,current_epoch):
        if self.track_stats:
            if current_epoch in self.track_training_list or current_epoch in self.track_test_list or current_epoch == self.epoch:
                self.statistics["tested_epochs"].append(current_epoch)
            
                if current_epoch == self.epoch or current_epoch in self.track_training_list:
                    _ , acc = self.test('training')
                    self.statistics["training_acc_list"].append(acc)
                else:
                    self.statistics["training_acc_list"].append('-')
                
                if current_epoch == self.epoch or current_epoch in self.track_test_list:
                    _ , acc = self.test('test')
                    self.statistics["test_acc_list"].append(acc)
                else:
                    self.statistics["test_acc_list"].append('-')
            
                list_print = [''.join([f'(epoch: {self.statistics["tested_epochs"][i]}',
                                        (f', training_acc: {float(self.statistics["training_acc_list"][i]):.2f}' if self.statistics["training_acc_list"][i] != '-' else ''),
                                        (f', test_acc: {float(self.statistics["test_acc_list"][i]):.2f})' if self.statistics["test_acc_list"][i] != '-' else ''),
                                        ')'
                                        ]
                                        )
                                for i in range(len(self.statistics["tested_epochs"]))
                            ]
                print(list_print)

                if current_epoch == self.epoch:
                    self.statistics["final_training_acc"] = self.statistics["training_acc_list"][-1]
                    self.statistics["final_test_acc"] = self.statistics["test_acc_list"][-1]
        else:
            if current_epoch == self.epoch:
                _ , self.statistics["final_training_acc"] = self.test('training')
                _ , self.statistics["final_test_acc"] = self.test('test')
                print(f'(final_training_acc: { self.statistics["final_training_acc"]:.2f}', f'final_test_acc: { self.statistics["final_test_acc"]:.2f})')
            elif current_epoch % 51 == 50:
                    print('epoch:{}'.format(current_epoch))
            
         
       
    
    def test(self,dataloader_type):
        assert dataloader_type in ['training', 'test'], "Wrong dataloader_type for testing the model"
        current_mode = self.mode
        self.set_mode('eval')
        total_num, correct, cross_entropy= 0, 0, 0.0

        for _, (images,labels) in enumerate(self.data_loader[dataloader_type]):
            x = images.to(self.device)
            y = labels.to(self.device)
            total_num += y.size(0)
            (mu, std), soft_logit = self.model(x,self.num_avg)
            if self.num_avg > 1:
                # cross entropy
                cross_entropy += sum(F.cross_entropy(soft_logit[j,:,:], y, reduction='sum').detach() for j in range(self.num_avg))
                # accuracy
                predictions = [soft_logit[j,:,:].max(1)[1] for j in range(self.num_avg)]
                correct += sum(torch.eq(predictions[j],y).float().sum().detach() for j in range(self.num_avg))
            else:
                # cross entropy
                cross_entropy += F.cross_entropy(soft_logit, y, reduction='sum').detach()
                # accuracy
                prediction = soft_logit.max(1)[1]
                correct += torch.eq(prediction,y).float().sum().detach()
           
        accuracy = correct/total_num/self.num_avg
        log_likelihood = -cross_entropy/total_num/self.num_avg
        
        self.set_mode(current_mode)
        return log_likelihood, accuracy
    
    # To check inconsistencies in the setup
    def check_consistencies(self):
        # device
        assert self.device in ['cpu', 'cuda'], "Wrong device: it should be either 'cpu' or 'cuda'."

        # Checking second_optimization consistency
        if self.second_optimization and self.reg_type in ['no_reg','vib']:
            self.second_optimization = False
            print("Warning: Second optimization is not compatible for no_reg or VIB. Deactivated!")
        return
