import os
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import MNIST, CIFAR10, CIFAR100

class UnknownDatasetError(Exception):
    def __str__(self):
        return "unknown datasets error"

def return_data(cfg_dataset,batch_size):
    name = cfg_dataset.dataset
    dset_dir = cfg_dataset.dset_dir
        
    if 'MNIST' in name :
        train_size = 50000
        class_size = 10
        input_channels = 1
        transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize((0.1307,), (0.3081,)),])
        root = os.path.join(dset_dir,'MNIST')
        train_kwargs = {'root':root,'train':True,'transform':transform,'download':False}
        test_kwargs = {'root':root,'train':False,'transform':transform,'download':False}
        dset = MNIST

    elif 'CIFAR10' in name:
        train_size = 50000
        class_size = 10
        input_channels = 3
        transform = transforms.Compose([transforms.Resize((32,32)),
                               transforms.ToTensor(),
                               transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                               ])

        root = os.path.join(dset_dir,'CIFAR10')
        train_kwargs = {'root':root,'train':True,'transform':transform,'download':False}
        test_kwargs = {'root':root,'train':False,'transform':transform,'download':False}
        dset = CIFAR10

    elif 'CIFAR100' in name:
        train_size = 50000
        class_size = 100
        input_channels = 3
        transform = transforms.Compose([
                                transforms.Resize((32, 32)),
                                transforms.ToTensor(),
                                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
                                ])

        root = os.path.join(dset_dir,'CIFAR100')
        train_kwargs = {'root':root,'train':True,'transform':transform,'download':False}
        test_kwargs = {'root':root,'train':False,'transform':transform,'download':False}
        dset = CIFAR100

    else : raise UnknownDatasetError()
    
    test_data = dset(**test_kwargs)
    test_loader = DataLoader(test_data,
                                batch_size=batch_size,
                                shuffle=False,
                                num_workers=1,
                                drop_last=False)
    
    test_bootstrap_loader = DataLoader(test_data,
                                batch_size=batch_size,
                                shuffle=True,
                                num_workers=1,
                                drop_last=True)

    data_loader = dict()
    
    train_data = dset(**train_kwargs)

    train_loader = DataLoader(train_data,
                                batch_size=batch_size,
                                shuffle=True,
                                num_workers=1,
                                drop_last=True)
    train_bootstrap_loader = DataLoader(train_data,
                                batch_size=batch_size,
                                shuffle=True,
                                num_workers=1,
                                drop_last=True)
    
    data_loader['training'] = train_loader
    data_loader['training_bootstrap'] = train_bootstrap_loader
    data_loader['test'] = test_loader
    data_loader['test_bootstrap'] = test_bootstrap_loader

    return data_loader,train_size, class_size, input_channels