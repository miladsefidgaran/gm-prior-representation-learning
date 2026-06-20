import os, numpy, torch,sys
from omegaconf import OmegaConf,open_dict,ListConfig

from itertools import product
import matplotlib.pyplot as plt


from regularizers.regularizer_registry import return_related_parameters


def extract_to_neglect_parameters_lists(config_file):
    Regularizer_hyperparameters = return_related_parameters()
    reg = config_file['reg']['reg_type']
    assert reg in Regularizer_hyperparameters.keys(), f'The regularizer type {reg} is not defined Regularizer_hyperparameters.'
    
    neglect_list = []

    for category_name, specifications in config_file.items():
        if category_name == 'reg':
            for spec_name in specifications.keys():
                if spec_name not in Regularizer_hyperparameters[reg]:
                    neglect_list.append(tuple([reg,spec_name]))
    
     # FIXME: to have this part cleaner
    if 'second_optimization' not in Regularizer_hyperparameters[reg]:
        neglect_list.append(tuple([reg,'second_optimization']))
        neglect_list.append(tuple([reg,'second_optimization_list']))
                 
    return neglect_list


def extract_all_to_neglect_parameters_lists(config_file):
    Regularizer_hyperparameters = return_related_parameters()
    reg_list = Regularizer_hyperparameters.keys()
    
    neglect_list = []

    for category_name, specifications in config_file.items():
        if category_name == 'reg':
            for spec_name in specifications.keys():
                for reg in reg_list:
                    if spec_name not in Regularizer_hyperparameters[reg]:
                        if '_list' in spec_name:
                            neglect_list.append(tuple([reg,spec_name.split('_list')[0]]))
                            neglect_list.append(tuple([reg,spec_name]))
                        else:
                            neglect_list.append(tuple([reg,spec_name+'_list']))
                            neglect_list.append(tuple([reg,spec_name]))
    
    # FIXME: to have this part cleaner
    for reg in reg_list:
        if 'second_optimization' not in Regularizer_hyperparameters[reg]:
            neglect_list.append(tuple([reg,'second_optimization']))
            neglect_list.append(tuple([reg,'second_optimization_list']))
            

    return neglect_list

# funciton that gives subfolders
def get_all_subfolders(directory,folder_path_basis= '/home/milad/GM/saved/results/'):
    subfolders = []
    for entry in os.scandir(folder_path_basis + directory):
        if entry.is_dir():
            # Add full child path: "directory/subdir"
            subfolders.append(os.path.join(directory, entry.name))
            # Recursively add nested subfolders
            subfolders.extend(get_all_subfolders(os.path.join(directory, entry.name),folder_path_basis))
    return subfolders

def extract_subfolders(folders_list,folder_path_basis= '/home/milad/GM/saved/results/'):
    # extracting sub-directories
    for folder in folders_list:
        folders_list.extend(get_all_subfolders(folder,folder_path_basis))
    
    folders_list = list(set(folders_list))
    modified_folder_list = []
    
    # removing the ones without config file (parents)
    for folder in folders_list:
        file_name = 'config.yaml'
        file_path = folder_path_basis + folder + '/' + file_name
        if os.path.isfile(file_path):
            modified_folder_list.append(folder)
    
    return modified_folder_list

def aggregate_configs(folders_list,folder_path_basis= '/home/milad/GM/saved/results/',non_important_list=[],filter_name=[],filter_value = []):
    aggregated_config = None
   

    for folder in folders_list:
        file_name = 'config.yaml'
        file_path = folder_path_basis + folder + '/' + file_name
        with open(file_path, 'r') as file:
            config_file = OmegaConf.load(file)
        
        neglect_list = extract_to_neglect_parameters_lists(config_file)
        
        # initializing the aggregated_config
        if aggregated_config is None:
            aggregated_config = config_file.copy()
            for category_name, specifications in config_file.items():
                if category_name not in ['run','exception_list_variables','print_only','short_print_only']:
                    for spec_name,spec_value in specifications.items():
                        if spec_name not in non_important_list:
                            for idx_filter in range(len(filter_name)):
                                    if spec_name == filter_name[idx_filter]+"_list" and filter_value[idx_filter] in spec_value:
                                        if len(spec_value)==1:
                                            aggregated_config = None
                                        else:
                                            with open_dict(aggregated_config):
                                                aggregated_config[category_name][spec_name].remove(filter_value[idx_filter])
                                    elif spec_name == filter_name[idx_filter] and filter_value[idx_filter] == spec_value:
                                        aggregated_config = None
                                    
                                    if tuple([config_file['reg']['reg_type'],spec_name]) in neglect_list:             
                                        with open_dict(aggregated_config):
                                                del aggregated_config[category_name][spec_name]                         
            continue
        
        filter_flag = False

        for category_name, specifications in config_file.items():
            if category_name not in ['run','exception_list_variables','print_only','short_print_only']:
                for spec_name,spec_value in specifications.items():
                    if spec_name not in non_important_list:
                        if isinstance(spec_value,ListConfig) and category_name + '.'+spec_name not in config_file.exception_list_variables:
                            for idx_filter in range(len(filter_name)):
                                if spec_name == filter_name[idx_filter]+"_list" and filter_value[idx_filter] in spec_value and len(spec_value)==1:
                                    filter_flag = True                        
                        else:
                            for idx_filter in range(len(filter_name)):
                                if spec_name == filter_name[idx_filter] and filter_value[idx_filter] == spec_value:
                                    filter_flag = True
                            

        if filter_flag:
            continue

        for category_name, specifications in config_file.items():
            if category_name not in ['run','exception_list_variables','print_only','short_print_only']:
                for spec_name,spec_value in specifications.items():
                    if spec_name not in non_important_list:
                        if tuple([config_file['reg']['reg_type'],spec_name]) in neglect_list:             
                            continue

                        if isinstance(spec_value,ListConfig) and category_name + '.'+spec_name not in config_file.exception_list_variables:
                            for idx_filter in range(len(filter_name)):
                                if spec_name == filter_name[idx_filter]+"_list" and filter_value[idx_filter] in spec_value:
                                    spec_value.remove(filter_value[idx_filter])
                            
                            
                            if OmegaConf.select(aggregated_config,category_name+'.'+spec_name):
                                aggregated_config[category_name][spec_name] += config_file[category_name][spec_name]
                                aggregated_config[category_name][spec_name] = sorted(list(set(aggregated_config[category_name][spec_name])))
                            else:
                                with open_dict(aggregated_config):
                                    aggregated_config[category_name][spec_name] = spec_value
                                if OmegaConf.select(aggregated_config,category_name+'.'+spec_name.split('_list')[0]):
                                    aggregated_config[category_name][spec_name] += aggregated_config[category_name][spec_name.split('_list')[0]]
                                    aggregated_config[category_name][spec_name] = sorted(list(set(aggregated_config[category_name][spec_name])))
                                    del aggregated_config[category_name][spec_name.split('_list')[0]]
                        
                        else:
                            if OmegaConf.select(aggregated_config,category_name+'.'+spec_name+'_list') is not None:
                                aggregated_config[category_name][spec_name+'_list'].append(spec_value) 
                                aggregated_config[category_name][spec_name+'_list'] = sorted(list(set(aggregated_config[category_name][spec_name+'_list'])))
                            
                            elif OmegaConf.select(aggregated_config,category_name+'.'+spec_name) is not None and aggregated_config[category_name][spec_name] != config_file[category_name][spec_name]:
                                with open_dict(aggregated_config):
                                    aggregated_config[category_name][spec_name+'_list'] = sorted([spec_value,aggregated_config[category_name][spec_name]])
                                    del aggregated_config[category_name][spec_name]
                            
                            elif OmegaConf.select(aggregated_config,category_name+'.'+spec_name) is None:
                                with open_dict(aggregated_config):
                                    aggregated_config[category_name][spec_name] = spec_value
    
    print_config(aggregated_config)
    return aggregated_config
        
# Extracts list variables from config file and add them to printable parameters, if the list 
def extract_list_parameters(cfg,non_important_list=[]):
    parameters_list = []
    names_list = []
    names = []
    category_list = []
    parameters_list_many = []
    names_list_many = []
    names_many = []
    category_list_many = []
    for category_name, specifications in cfg.items():
        if category_name not in ['run','exception_list_variables','print_only','short_print_only']:
            for spec_name,spec_value in specifications.items():
                if spec_name not in non_important_list:
                    if isinstance(spec_value,ListConfig) and category_name + '.'+spec_name not in cfg.exception_list_variables:
                        assert spec_name.endswith('_list'), f"A list parameter {spec_name} in category {category_name} in config.yaml does not terminate with _list! Either list it in exception_list_variables or change the name to end with _list."
                        parameters_list.append(spec_value)
                        category_list.append(category_name)
                        names_list.append(spec_name)
                        names.append(spec_name.split('_list')[0])
                        if len(spec_value)>1:
                            parameters_list_many.append(spec_value)
                            category_list_many.append(category_name)
                            names_list_many.append(spec_name)
                            names_many.append(spec_name.split('_list')[0])    
    
    parameters_list = [sorted(inner_list) for inner_list in parameters_list]
    parameters_list_many = [sorted(inner_list) for inner_list in parameters_list_many]
  
    return parameters_list, names_list, category_list, names, parameters_list_many, names_list_many, category_list_many, names_many
    



# Prints the main configuration parameters
def print_config(cfg):
    if cfg is None:
        print('After filters, no Config is found')
        return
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



def extract_statistics(folder_path_basis,folders_list, parameters_list_many, category_list_many,names_many, non_important_list = [],filter_name=[],filter_value = [],device = 'cuda'):
    list_idx = [len(parameters_list_many[i]) for i in range(len(parameters_list_many))]
    sum_train_values = torch.zeros(list_idx).to(device)
    count_train_values = torch.zeros(list_idx).to(device)
    sum_test_values = torch.zeros(list_idx).to(device)
    count_test_values = torch.zeros(list_idx).to(device)

    for folder in folders_list:
        files_path = folder_path_basis + folder
        filenames = os.listdir(files_path)

        for filename in filenames:
            if filename != 'config.yaml':
                filename_path = files_path + '/' + filename

                loaded = torch.load(filename_path)
                config = loaded["config"]

                # Filtering
                filter_flag = False
                for category_name, specifications in config.items():
                    if category_name not in ['run','exception_list_variables','print_only','short_print_only']:
                        for spec_name,spec_value in specifications.items():
                            if spec_name not in non_important_list:
                                for idx_filter in range(len(filter_name)):
                                    if spec_name == filter_name[idx_filter] and filter_value[idx_filter] == spec_value:
                                        filter_flag = True
                
                if filter_flag:
                    continue

                neglect_list = extract_to_neglect_parameters_lists(config)

                stats = loaded["statistics"]

                index_list = []
                for idx,name in enumerate(names_many):
                    if name in config[category_list_many[idx]]:
                        value_name =config[category_list_many[idx]][name]
                        if tuple([config['reg']['reg_type'],name]) in neglect_list: 
                            index_list.append(torch.tensor(0).to(device))
                        else:
                            index_list.append(parameters_list_many[idx].index(value_name))
                    else:
                        index_list.append(torch.tensor(0).to(device))
                

                if stats['final_training_acc'] > 0 and stats['final_training_acc'] != torch.inf:
                    sum_train_values[tuple(index_list)] += stats['final_training_acc']
                    count_train_values[tuple(index_list)] += 1

                if stats['final_test_acc'] > 0 and stats['final_test_acc'] != torch.inf:
                    sum_test_values[tuple(index_list)] += stats['final_test_acc']
                    count_test_values[tuple(index_list)] += 1
                    
    return sum_train_values, count_train_values, sum_test_values, count_test_values



def print_all_averages(aggregated_config,sum_train_values, count_train_values, sum_test_values, count_test_values,parameters_list_many,names_many):
    neglect_list = extract_all_to_neglect_parameters_lists(aggregated_config)
    list_idx = [torch.arange(len(parameters_list_many[i])) for i in range(len(parameters_list_many))]
    for idxs in product(*list_idx):
        tuple_idxs = tuple( [idxs[i].item() for i in range(len(idxs))])
        if count_train_values[tuple_idxs] + count_test_values[tuple_idxs] > 0:
            dict_output = {}
            if 'reg_type' not in names_many:
                dict_output['reg_type'] = aggregated_config.reg.reg_type
            else:
                dict_output['reg_type'] = parameters_list_many[names_many.index('reg_type')][idxs[names_many.index('reg_type')]]

            for idx_dict in range(len(idxs)):
                if tuple([dict_output['reg_type'],names_many[idx_dict]]) not in neglect_list:
                    dict_output[names_many[idx_dict]] = parameters_list_many[idx_dict][idxs[idx_dict]]
            
            if count_train_values[tuple_idxs]>0:
                dict_output['final_training_acc'] = f"{(sum_train_values[tuple_idxs]/count_train_values[tuple_idxs]).item():.2f}"
                
            if count_test_values[tuple_idxs]>0:
                dict_output['final_test_acc'] = f"{(sum_test_values[tuple_idxs]/count_test_values[tuple_idxs]).item():.2f}"
                
            
            if count_train_values[tuple_idxs] == count_test_values[tuple_idxs] and count_train_values[tuple_idxs]>0:
                dict_output['count'] = int(count_train_values[tuple_idxs].item())
            else:
                if count_train_values[tuple_idxs]>0:
                    dict_output['count_training'] = int(count_train_values[tuple_idxs].item())

                if count_test_values[tuple_idxs]>0:
                    dict_output['count_test'] = int(count_test_values[tuple_idxs].item())


            print(dict_output)
            


def plot_per_param_averages(aggregated_config,sum_train_values, count_train_values, sum_test_values, count_test_values,parameters_list_many,names_many,param,device,plot_type='separate'):
    assert plot_type in ['separate','joint'], "Plot type can be either separate or joint"

    neglect_list = extract_all_to_neglect_parameters_lists(aggregated_config)
    names_many_exc= []
    parameters_list_many_exc = []
    index_param = -1
    for i in range(len(names_many)):
        if names_many[i] != param:
            names_many_exc.append(names_many[i])
            parameters_list_many_exc.append(parameters_list_many[i])
        else:
            index_param = i


    list_idx = [torch.arange(len(parameters_list_many_exc[i])) for i in range(len(parameters_list_many_exc))]
    for idxs in product(*list_idx):
        count_train_values_total = 0
        count_test_values_total = 0

        train_values_exist = []
        test_values_exist = []
        values_params = []

        for i in range(len(parameters_list_many[index_param])):
            list_augmented = []
            offset = 0
            for idx_aug in range(len(names_many)):
                if idx_aug == index_param:
                    list_augmented.append(torch.tensor(i).to(device))
                    offset = 1
                else:
                    list_augmented.append(idxs[idx_aug-offset])

            tuple_idxs = tuple( [list_augmented[i].item() for i in range(len(list_augmented))])

            # replacing the indices for the parameters that are irrelevant to the regularizer suitably
            list_augmented_0_replaced = list_augmented.copy()
            if 'reg_type' in names_many:
                reg_current = parameters_list_many[names_many.index('reg_type')][list_augmented[names_many.index('reg_type')]]
            else:
                reg_current = aggregated_config.reg.reg_type
                
            for idx_aux in range(len(names_many)):
                if (names_many[idx_aux] in names_many_exc or names_many[idx_aux] == param) and tuple([reg_current,names_many[idx_aux]]) in neglect_list:
                    list_augmented_0_replaced[idx_aux] = torch.tensor(0).to(device)
            tuple_idxs_replaced_0 = tuple([list_augmented_0_replaced[i].item() for i in range(len(list_augmented_0_replaced))])

            if count_test_values[tuple_idxs_replaced_0] + count_train_values[tuple_idxs_replaced_0] > 0:
                values_params.append(parameters_list_many[index_param][tuple_idxs[index_param]])
                count_train_values_total += count_train_values[tuple_idxs_replaced_0]
                count_test_values_total += count_test_values[tuple_idxs_replaced_0]

                if count_train_values[tuple_idxs_replaced_0]>0:
                    train_values_exist.append((sum_train_values[tuple_idxs_replaced_0]/count_train_values[tuple_idxs_replaced_0]).cpu())
                else:
                    train_values_exist.append(torch.tensor(0.0).to('cpu'))
                if count_test_values[tuple_idxs_replaced_0]>0:
                    test_values_exist.append((sum_test_values[tuple_idxs_replaced_0]/count_test_values[tuple_idxs_replaced_0]).cpu())
                else:
                    test_values_exist.append(torch.tensor(0.0).to('cpu'))
    
        
        if count_train_values_total + count_test_values_total > 0:
            dict_output = {}
            offset = 0
            if 'reg_type' not in names_many:
                dict_output['reg_type'] = aggregated_config.reg.reg_type
            else:
                dict_output['reg_type'] = parameters_list_many[names_many.index('reg_type')][idxs[names_many.index('reg_type')]]

            for idx_dict in range(len(names_many)):
                if idx_dict == index_param:
                    dict_output[param] = values_params
                    offset = 1
                else:
                    if tuple([dict_output['reg_type'],names_many[idx_dict]]) not in neglect_list:
                        dict_output[names_many_exc[idx_dict-offset]] = parameters_list_many_exc[idx_dict-offset][idxs[idx_dict-offset]]
            
            dict_output['final_training_acc'] = [f"{x.item():.2f}" for x in train_values_exist]
            dict_output['final_test_acc'] = [f"{x.item():.2f}" for x in test_values_exist] 

            print(dict_output)

            x = values_params
            list_y = [train_values_exist,test_values_exist]
            labels_y = ["training_accuracy","test_accuracy"]
            if 'reg_type' not in names_many:
                plot_title = f"Accuracy for reg_type: {dict_output['reg_type']}"+','.join([f" {names_many_exc[i]}: {parameters_list_many_exc[i][idxs[i]]}" for i in range(len(names_many_exc))])
            else:
                plot_title = "Accuracy for "+','.join([f" {names_many_exc[i]}: {parameters_list_many_exc[i][idxs[i]]}" for i in range(len(names_many_exc))])
            x_label = param
            y_label = 'accuracy'

            plot_curves(reg_type = dict_output['reg_type'], x=x,list_y=list_y,labels_y=labels_y,plot_title=plot_title,x_label=x_label,y_label=y_label,ylim=[],xlim=[],plot_type=plot_type)



def plot_combined_per_param_averages(aggregated_config,sum_train_values, count_train_values, sum_test_values, count_test_values,parameters_list_many,names_many,combine_list,param,device,plot_type='separate'):
    assert plot_type in ['separate','joint'], "Plot type can be either separate or joint"
    
    neglect_list = extract_all_to_neglect_parameters_lists(aggregated_config)
    temp_combine_list = []
    for idx in range(len(combine_list)):
        if combine_list[idx] in names_many:
            temp_combine_list.append(combine_list[idx])
    
    combine_list= temp_combine_list

    names_many_exc= []
    parameters_list_many_exc = []
    
    # index of combined parameters
    
    index_combine_lists = [names_many.index(combine_list[idx]) for idx in range(len(combine_list))]
    index_param = -1

    for i in range(len(names_many)):
        if names_many[i] not in combine_list and names_many[i]!= param:
            names_many_exc.append(names_many[i])
            parameters_list_many_exc.append(parameters_list_many[i])
        elif names_many[i] == param:
            index_param = i
       

    list_inner_idx = [torch.arange(len(parameters_list_many[index_combine_lists[i]])) for i in range(len(combine_list))]
    list_idx = [torch.arange(len(parameters_list_many_exc[i])) for i in range(len(parameters_list_many_exc))]

    
    for idxs in product(*list_idx):
        x_list = []
        list_y_list = []
        labels_y_list = []
        reg_type_list = []
        for idxs_inner in product(*list_inner_idx):
            count_train_values_total = 0
            count_test_values_total = 0

            train_values_exist = []
            test_values_exist = []
            values_params = []

            for i in range(len(parameters_list_many[index_param])):
                list_augmented = []
                offset = 0
                for idx_aug in range(len(names_many)):
                    if idx_aug == index_param:
                        list_augmented.append(torch.tensor(i).to(device))
                        offset += 1
                    else:
                        if idx_aug in index_combine_lists:
                            list_augmented.append(idxs_inner[index_combine_lists.index(idx_aug)])
                            offset += 1
                        else:
                            list_augmented.append(idxs[idx_aug-offset])


                tuple_idxs = tuple( [list_augmented[i].item() for i in range(len(list_augmented))])

                # replacing the indices for the parameters that are irrelevant to the regularizer suitably
                list_augmented_0_replaced = list_augmented.copy()
                if 'reg_type' in names_many:
                    reg_current = parameters_list_many[names_many.index('reg_type')][list_augmented[names_many.index('reg_type')]]
                else:
                    reg_current = aggregated_config.reg.reg_type
                    
                for idx_aux in range(len(names_many)):
                    if (names_many[idx_aux] in names_many_exc or names_many[idx_aux] == param) and tuple([reg_current,names_many[idx_aux]]) in neglect_list:
                        list_augmented_0_replaced[idx_aux] = torch.tensor(0).to(device)
                tuple_idxs_replaced_0 = tuple( [list_augmented_0_replaced[i].item() for i in range(len(list_augmented_0_replaced))])


                if count_test_values[tuple_idxs_replaced_0] + count_train_values[tuple_idxs_replaced_0] > 0:
                    values_params.append(parameters_list_many[index_param][tuple_idxs[index_param]])
                 
                    count_train_values_total += count_train_values[tuple_idxs_replaced_0]
                    count_test_values_total += count_test_values[tuple_idxs_replaced_0]

                    if count_train_values[tuple_idxs_replaced_0]>0:
                        train_values_exist.append((sum_train_values[tuple_idxs_replaced_0]/count_train_values[tuple_idxs_replaced_0]).cpu())
                    else:
                        train_values_exist.append(torch.tensor(0.0).to('cpu'))
                    if count_test_values[tuple_idxs_replaced_0]>0:
                        test_values_exist.append((sum_test_values[tuple_idxs_replaced_0]/count_test_values[tuple_idxs_replaced_0]).cpu())
                    else:
                        test_values_exist.append(torch.tensor(0.0).to('cpu'))
            
            
            if count_train_values_total + count_test_values_total > 0:
                dict_output = {}
                offset = 0
                if 'reg_type' not in names_many:
                    dict_output['reg_type'] = aggregated_config.reg.reg_type
                else:
                    dict_output['reg_type'] = parameters_list_many[names_many.index('reg_type')][list_augmented[names_many.index('reg_type')]]
               
                for idx_dict in range(len(names_many)):
                    if idx_dict == index_param:
                        dict_output[param] = values_params
                        offset += 1
                    elif tuple([dict_output['reg_type'],names_many[idx_dict]]) not in neglect_list:
                        if idx_dict in index_combine_lists:
                            dict_output[names_many[idx_dict]] = parameters_list_many[idx_dict][idxs_inner[index_combine_lists.index(idx_dict)]]
                            offset += 1
                        else:
                            dict_output[names_many[idx_dict]] = parameters_list_many[idx_dict][idxs[idx_dict-offset]]
                    elif tuple([dict_output['reg_type'],names_many[idx_dict]]) in neglect_list and idx_dict in index_combine_lists:
                        offset += 1

                
                dict_output['final_training_acc'] = [f"{x.item():.2f}" for x in train_values_exist]
                dict_output['final_test_acc'] = [f"{x.item():.2f}" for x in test_values_exist] 

                print(dict_output)

                reg_type_list.append(dict_output['reg_type'])
                x_list.append(values_params)
                list_y_list.append([train_values_exist,test_values_exist])
                if 'reg_type'  in names_many:
                    temp_label = f"{dict_output['reg_type']}"
                else:
                    temp_label = ''

                for i in range(len(idxs_inner)):
                    if tuple([dict_output['reg_type'],names_many[index_combine_lists[i]]]) not in neglect_list and names_many[index_combine_lists[i]] != 'reg_type':
                        if temp_label != '':
                            temp_label = temp_label+f"_{names_many[index_combine_lists[i]]}: {parameters_list_many[index_combine_lists[i]][idxs_inner[i]]}"
                        else:
                            temp_label = f" {names_many[index_combine_lists[i]]}: {parameters_list_many[index_combine_lists[i]][idxs_inner[i]]}"
                # temp_label = '_'.join([f" {names_many[index_combine_lists[i]]}: {parameters_list_many[index_combine_lists[i]][idxs_inner[i]]}" for i in range(len(idxs_inner))])
                if temp_label != '':
                    labels_y_list.append(["training_accuracy_"+temp_label,"test_accuracy_"+temp_label])
                else:
                    labels_y_list.append(["training_accuracy","test_accuracy"])

        if x_list == []:
            continue
        if 'reg_type' not in names_many:
            plot_title = f"Accuracy: reg_type: {aggregated_config.reg.reg_type}"+','.join([f" {names_many_exc[i]}: {parameters_list_many_exc[i][idxs[i]]}" for i in range(len(names_many_exc))])
        else:
            plot_title = "Accuracy: "+','.join([f" {names_many_exc[i]}: {parameters_list_many_exc[i][idxs[i]]}" for i in range(len(names_many_exc))])
    
        x_label = param
        y_label = 'accuracy'

        plot_curves_list(reg_type_list = reg_type_list,x_list=x_list,list_y_list=list_y_list,labels_y_list=labels_y_list,plot_title=plot_title,x_label=x_label,y_label=y_label,ylim=[],xlim=[],plot_type=plot_type)


def plot_curves(reg_type,x,list_y,labels_y=[],plot_title='',x_label='',y_label='',ylim=[],xlim=[],plot_type = 'separate'):
    assert plot_type in ['separate','joint'], "Plot type can be either separate or joint"
    
    
    label_format = '{:.0e}'
    plt.rcParams.update({'font.size': 12})
      
    
    if labels_y == []:
        labels_y = [('' for i in list_y)]
    
    if plot_type == 'joint':
        fig, ax = plt.subplots(1, 1,figsize=(10,5)) 
        ax.set_title(plot_title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)

        ax.set_xscale('log')
        
        for idx,y in enumerate(list_y):
            ax.plot(x,y,label=labels_y[idx])    
            ax.grid(visible=True, which='major', color='k', linestyle='-',axis='y',alpha=0.2)
            ax.grid(visible=True, which='minor', color='k', linestyle='--',axis='y',alpha=0.2)
        
            ax.minorticks_on()
            ax.tick_params(which='minor', length=7, color='green')
        
        if ylim!=[]:
            plt.ylim(ylim)
            
        if xlim!=[]:
            plt.xlim(xlim)
        
        ax.legend()        
        plt.show()
    else:
        fig, [ax1, ax2] = plt.subplots(2, 1,figsize=(10,10)) 
        fig.suptitle(plot_title)
        ax1.set_xscale('log')
        ax2.set_xscale('log')

        ax1.set_title('Training')
        ax1.set_xlabel(x_label)
        ax1.set_ylabel(labels_y[0])
        
        ax1.plot(x,list_y[0],label=labels_y[0])    
        ax1.grid(visible=True, which='major', color='k', linestyle='-',axis='y',alpha=0.2)
        ax1.grid(visible=True, which='minor', color='k', linestyle='--',axis='y',alpha=0.2)
    
        ax1.minorticks_on()
        ax1.tick_params(which='minor', length=7, color='green')
           
        ax1.legend() 
        
        ax2.set_title('Test')
        ax2.set_xlabel(x_label)
        ax2.set_ylabel(y_label)
        
        ax2.plot(x,list_y[1],label=labels_y[1])    
        ax2.grid(visible=True, which='major', color='k', linestyle='-',axis='y',alpha=0.2)
        ax2.grid(visible=True, which='minor', color='k', linestyle='--',axis='y',alpha=0.2)
    
        ax2.minorticks_on()
        ax2.tick_params(which='minor', length=7, color='green')

        ax2.legend() 

        
        if ylim!=[]:
            plt.ylim(ylim)
            
        if xlim!=[]:
            plt.xlim(xlim)
        
        plt.subplots_adjust(hspace=0.35)   # increase vertical spacing
        plt.show()



def plot_curves_list(reg_type_list,x_list,list_y_list,labels_y_list=[],plot_title='',x_label='',y_label='',ylim=[],xlim=[],plot_type = 'separate'):
    assert plot_type in ['separate','joint'], "Plot type can be either separate or joint"

    # total_y = []
    # total_y_0 = []
    # total_y_1 = [] 
    # for idx in range(len(x_list)):
    #     list_y = list_y_list[idx]
    #     total_y= total_y+ list_y[0] + list_y[1]
    #     total_y_0 += list_y[0]
    #     total_y_1 += list_y[1]

    
    label_format = '{:.0e}'
    plt.rcParams.update({'font.size': 12})

    if plot_type == 'joint':
        fig, ax = plt.subplots(1, 1,figsize=(10,5)) 
        ax.set_title(plot_title)
        ax.set_xlabel(x_label)    
        ax.set_xscale('log')

        ax.grid(visible=True, which='major', color='k', linestyle='-',axis='y',alpha=0.2)
        ax.grid(visible=True, which='minor', color='k', linestyle='--',axis='y',alpha=0.2)
        ax.minorticks_on()
        ax.tick_params(which='minor', length=7, color='green')

        # ax.set_yticks(sorted(set(total_y)))
        if ylim!=[]:
            plt.ylim(ylim)
            
        if xlim!=[]:
            plt.xlim(xlim)
    else:
        fig, [ax1, ax2] = plt.subplots(2, 1,figsize=(10,10)) 
        fig.suptitle(plot_title)

        ax1.set_title('Training')
        ax1.set_xlabel(x_label)
        ax1.set_ylabel('Training Accuracy')
        ax1.set_xscale('log')
        ax1.grid(visible=True, which='major', color='k', linestyle='-',axis='y',alpha=0.2)
        ax1.grid(visible=True, which='minor', color='k', linestyle='--',axis='y',alpha=0.2)
    
        ax1.minorticks_on()
        ax1.tick_params(which='minor', length=7, color='green') 

        # ax1.set_yticks(sorted(set(total_y_0)))
        
        ax2.set_title('Test')
        ax2.set_xlabel(x_label)
        ax2.set_ylabel('Test Accuracy')
        ax2.set_xscale('log')
        ax2.grid(visible=True, which='major', color='k', linestyle='-',axis='y',alpha=0.2)
        ax2.grid(visible=True, which='minor', color='k', linestyle='--',axis='y',alpha=0.2)
    
        ax2.minorticks_on()
        ax2.tick_params(which='minor', length=7, color='green')

        # ax2.set_yticks(sorted(set(total_y_1)))

        if ylim!=[]:
            plt.ylim(ylim)
            
        if xlim!=[]:
            plt.xlim(xlim)

            
    
    for idx in range(len(x_list)):
        x = x_list[idx]
        list_y = list_y_list[idx]
        labels_y = labels_y_list[idx]      
        
        if labels_y == []:
            labels_y = [('' for i in list_y)]
        
        if plot_type == 'joint':
            
            for idx,y in enumerate(list_y):
                ax.plot(x,y,label=labels_y[idx])  
            ax.legend()  
        else:
            ax1.plot(x,list_y[0],label=labels_y[0])    
           
            ax2.plot(x,list_y[1],label=labels_y[1])  

            ax1.legend() 
            ax2.legend() 
         
    plt.subplots_adjust(hspace=0.35)   # increase vertical spacing
    plt.show()


def analyze_folders(folders_list , folder_path_basis, non_important_list = [],filter_name=[],filter_value = [], device = 'cuda'):
    assert len(filter_name) == len(filter_value), "Lengths of filter_name and filter_value are not the same."
    modified_folders_list = extract_subfolders(folders_list , folder_path_basis)
    aggregated_config = aggregate_configs(folders_list = modified_folders_list, folder_path_basis=folder_path_basis, non_important_list = non_important_list,filter_name=filter_name,filter_value = filter_value)
    parameters_list, names_list, category_list, names, parameters_list_many, names_list_many, category_list_many, names_many = extract_list_parameters(cfg = aggregated_config, non_important_list = non_important_list)
    sum_train_values, count_train_values, sum_test_values, count_test_values = extract_statistics(folder_path_basis,modified_folders_list, parameters_list_many, category_list_many,names_many, non_important_list = non_important_list,filter_name=filter_name,filter_value = filter_value,device=device)
    print_all_averages(aggregated_config,sum_train_values, count_train_values, sum_test_values, count_test_values,parameters_list_many,names_many)

    return aggregated_config, parameters_list_many, names_many , sum_train_values, count_train_values, sum_test_values, count_test_values