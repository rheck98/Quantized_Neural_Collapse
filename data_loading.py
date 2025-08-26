import importlib
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder

'''
This script contains a class for creating the train and test dataloaders from the config file
It is defined to handle local data OR pytorch datasets, depending on what
is passed to it

In this script we assume that the config file has already been converted to a dictionary (i.e. config is a dict)
'''

class DataLoaderManager:
    def __init__(self, config: dict):
        ds_config=config['dataset']
        self.loader_args = ds_config.get('loader', {}) #returns arguments for dataloader, if given

        #Retrieve active dataset
        active = ds_config['active']
        self.config = ds_config['options'][active]

        self.type = active
        self.args = self.config.get('args', {}) #returns arguments for data files, if given (type depends on option chosen)

        self.train_dataset = None
        self.test_dataset = None
        self.prepare_datasets()



    def resolve_class(self, path: str):
        '''
        Unpacks the name of the dataclass from a string to the class name
        For the setting where downloading pytorch data, not local
        '''
        module_name, class_name = path.rsplit(".", 1) #if option passed, breaks string pytorch dataset class into module and class
        module = importlib.import_module(module_name)
        return getattr(module, class_name)

    def resolve_transforms(self, transform_list):
        '''
        Unpacks and prepares the data transforms to be applied
        Can be applied separately for train and test data
        '''
        if not transform_list:
            return None
        ops = [eval(t) for t in transform_list]
        return transforms.Compose(ops)
    
    def prepare_datasets(self):
        '''
        Prepares datasets, depending on option passed
        Uploads them to self.train/test_dataset
        '''

        # Unpack transforms into args, if given -- regardless of dataset type
        if 'transform' in self.args:
            self.args['transform'] = self.resolve_transforms(self.args['transform'])
        

        # ------ Option A: for package datasets ------
        if self.type == "package":
            dataset_class = self.resolve_class(self.config['class'])
            self.train_dataset = dataset_class(train = True, **self.args)
            self.test_dataset = dataset_class(train = False, **self.args)

        # ------ Option B: for local CSV dataset --------
        elif self.type == 'csv':
            df = pd.read_csv(self.args['file_path'])
            X=torch.tensor(df.iloc[:, :-1].values, dtype=torch.float32) #selects all rows and columns except final--the labels
            y = torch.tensor(df.iloc[:, -1].values, dtype=torch.long) #selects only final--those are the labels
            full_dataset = TensorDataset(X,y) #prepared for dataloader

            split_ratio = self.args.get('train_test_split', 0.8)
            train_size = int(len(full_dataset)*split_ratio)
            test_size = len(full_dataset)-train_size
            self.train_dataset, self.test_dataset = random_split(full_dataset, [train_size, test_size])

        # ----- Option C: for ImageFolder datasets --------
        elif self.type == "imagefolder":
            root = self.args['root']
            transform = self.args.get('transform', None)
            self.train_dataset=ImageFolder(root=f"{root}/train", transform=transform)
            self.test_dataset = ImageFolder(root=f"{root}/test", transform=transform)

        else:
            raise ValueError(f"Unsupported dataset type: {self.type}")


    def get_loaders(self):
        '''
        Defines train and test loaders according to the paramters
        passed in the YAML file
        '''
        train_loader = DataLoader(self.train_dataset, **self.loader_args)
        test_args = {**self.loader_args, "shuffle": False}
        test_loader = DataLoader(self.test_dataset, **test_args)
        return train_loader, test_loader
