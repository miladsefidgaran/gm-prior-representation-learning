import torch, numpy, os , time, hydra

from omegaconf import DictConfig,OmegaConf
from itertools import product

from src.solver import Solver
from src.defs import printable_list, extract_list_parameters, print_config, update_config, initial_save, update_printable_list, print_printable_list, short_print_config


@hydra.main(version_base=None, config_path="config", config_name="config")
def run(cfg: DictConfig) -> None:
    # To track a potential grad error
    torch.autograd.set_detect_anomaly(True)
   
    # Setting up the GPU to use
    if cfg.run.device == "cuda":
        os.environ['CUDA_VISIBLE_DEVICES'] = cfg.run.gpu_num

    # generate_timestamp
    cfg.run.timestamp = time.strftime("%Y%m%d_%H%M%S")
    if cfg.save_params.save_results:
        initial_save(cfg)
    
    # Print the Main configuration 
    print_config(cfg)
    
    # initialize the list of paramaters to iterate and print
    printable_param_list = printable_list()

    # Extracts list of iterable parameters and add the ones having lengh>1 to printable parameters
    parameters_list, names_list, category_list, names = extract_list_parameters(cfg,printable_param_list)
    
    for rep in range(cfg.run.num_repetitions):
        for params in product(*parameters_list):
            # Print the Major configuration and the values for this iteration
            short_print_config(printable_param_list,cfg,names,params,rep)
            
            # Update the config and printable list
            update_config(cfg,category_list,names,params,rep)
            update_printable_list(printable_param_list,names_list,params)

            # Create a model, train it and test it
            net = Solver(cfg)
            net.train()
            
            # Update the train and test accuracy list
            printable_param_list.training_accuracy_list.append(net.statistics["final_training_acc"].item())
            printable_param_list.test_accuracy_list.append(net.statistics["final_test_acc"].item())
            
            # Print the list of iterable parameters 
            print_printable_list(printable_param_list)

            # Save the information
            if cfg.save_params.save_results:
                filename = 'rep_'+ str(rep)
                for i in range(len(names_list)):
                    if hasattr(printable_param_list,names[i]+'_list'):
                        filename += '_' + names[i] + '_' + str(params[i])
                
                cfg_plain = OmegaConf.to_container(cfg, resolve=True)

                # Combine the two dictionaries into one
                save_dict = {
                    "config": cfg_plain,
                    "statistics": net.statistics
                }

                torch.save(save_dict, cfg.save_params.results_path + '/' + filename + '.pt')
                if cfg.save_params.save_model: 
                    torch.save(net.model, cfg.save_params.results_path+'/'+filename)
            del net 
        
    

if __name__ == "__main__":
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    numpy.set_printoptions(precision=2)
    torch.set_printoptions(precision=2)
    run()
