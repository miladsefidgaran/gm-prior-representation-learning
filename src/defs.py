import os, numpy, yaml

from dataclasses import dataclass, field
from omegaconf import OmegaConf,open_dict,ListConfig



@dataclass
class printable_list:
    test_accuracy_list: list = field(default_factory=list)
    training_accuracy_list: list = field(default_factory=list)


# Extracts list variables from config file and add them to printable parameters, if the list 
def extract_list_parameters(cfg,printable_param_list):
    parameters_list = []
    names_list = []
    names = []
    category_list = []
    for category_name, specifications in cfg.items():
        if category_name not in ['exception_list_variables','print_only','short_print_only']:
            for spec_name,spec_value in specifications.items():
                if isinstance(spec_value,ListConfig) and category_name + '.'+spec_name not in cfg.exception_list_variables:
                    assert spec_name.endswith('_list'), f"A list parameter {spec_name} in category {category_name} in config.yaml does not terminate with _list! Either list it in exception_list_variables or change the name to end with _list."
                    parameters_list.append(spec_value)
                    category_list.append(category_name)
                    names_list.append(spec_name)
                    names.append(spec_name.split('_list')[0])
                    # Adding list_variables to printable list, if the list has more than one value
                    if len(spec_value) > 1:
                        setattr(printable_param_list, spec_name, [])

    return parameters_list, names_list, category_list, names
    

# Prints the main configuration parameters
def print_config(cfg):
    print("--- Main Configuration ---")
    for key_path in cfg.print_only:
        try:
            # Resolve the nested key path and get the value
            value = OmegaConf.select(cfg, key_path)
            if value is None: value = OmegaConf.select(cfg, key_path+'_list') 
            print(f"{key_path}: {value}")
        except:
            print(f"Warning: Key path '{key_path}' not found.")
    print("--------------------------")

# Short Print the main configuration parameters
def short_print_config(printable_param_list,cfg,names,params,rep):
    print("\n--- Major Configuration ---")
    short_list = {}
    for key_path in cfg.short_print_only:
        try:
            # Resolve the nested key path and get the value
            value = OmegaConf.select(cfg, key_path)
            if value is None: value = OmegaConf.select(cfg, key_path+'_list') 
            short_list[key_path.split('.')[-1]] = value
        except:
            print(f"Warning: Key path '{key_path}' not found.")
    
    print('Config: ', short_list)
    
    # Printing the config for this run
    this_round = {}
    this_round['repetition'] = rep
    for i in range(len(names)):
        if hasattr(printable_param_list,names[i]+'_list'):
            this_round[names[i]] = params[i]
    
    print('This round: ', this_round)

    print("--------------------------")    



# Updates the configuration file
def update_config(cfg,category_list,new_names_list,params,rep):
    with open_dict(cfg):
        cfg.run.rep = rep
        if rep < len(cfg.run.seed_list):
            cfg.run.seed = cfg.run.seed_list[rep]
        else:
            print(f"Warning: Not enough seeds. Last available one is picked.")
            cfg.run.seed = cfg.run.seed_list[-1]
        for i in range(len(new_names_list)):
            cfg[category_list[i]][new_names_list[i]] = params[i]


# Initial saving: generating path and saving config file
def initial_save(cfg):
    results_path = cfg.save_params.results_dir + '/results_' +  cfg.run.timestamp
    if not os.path.exists(results_path):
        os.makedirs(results_path)
    
    # fitures_path
    figures_path = cfg.save_params.figures_dir + '/figures_' +  cfg.run.timestamp
    if cfg.save_params.tensorboard_plots_flag or cfg.save_params.plot_centers_points_flag: 
        if not os.path.exists(figures_path):
            os.makedirs(figures_path)
    
    # save configurations to a file
    if not os.path.isfile(results_path + '/config.yaml'): 
        with open(results_path + '/config.yaml', 'w') as file:
            cfg_plain = OmegaConf.to_container(cfg, resolve=True)
            yaml.safe_dump(cfg_plain, file, sort_keys=False)
    
    with open_dict(cfg):
        cfg.save_params['results_path'] = results_path
        cfg.save_params['figures_path'] = figures_path
    
    


# Updating the printable list
def update_printable_list(printable_list,names_list,params):
    for attr, value in printable_list.__dict__.items():
        if value is None:
            setattr(printable_list,attr,[])
        
        try:
            # Append the value
            if attr not in ['training_accuracy_list', 'test_accuracy_list']:
                getattr(printable_list, attr).append(params[names_list.index(attr)])
        except ValueError:
            print(f"Warning: item '{attr}' not found in names_list.")
    

# Print the printable list
def print_printable_list(printable_list):
    for attr, value in printable_list.__dict__.items():
        if attr not in ['training_accuracy_list','test_accuracy_list']:
            print(f"{attr} = {value}")
        else:
            formatted_value = ['{:.2f}'.format(i) for i in value]
            print(f"{attr} = {formatted_value}")

    if printable_list.test_accuracy_list:
        print("------------")    

        index_of_max = printable_list.test_accuracy_list.index(max(printable_list.test_accuracy_list))
        opt_value = {}
        for attr, _ in printable_list.__dict__.items():
            if attr not in ['training_accuracy_list','test_accuracy_list']:
                opt_value[attr.split('_list')[0]] = getattr(printable_list,attr)[index_of_max]
            else:
                opt_value[attr.split('_list')[0]] = '{:.2f}'.format(getattr(printable_list,attr)[index_of_max])

            
        
        print("So far optimum: ", opt_value)

    
    
        

