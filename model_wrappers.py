import torch
import torch.nn as nn
from qat import FakeQuantSTE, MinMaxObserver



'''
This script contains model wrappers for exposing the final classifier layer (always
necessary for NC metric collection, since we need the final classifier layer) and for
applying QAT (only used if quantization is applied)

'''



class ModelWithFeatures(nn.Module):
    def __init__(self, base_model, classifier_name='fc'):
        '''
        base_model: the model that is being wrapped
        classifier_name: the name of the classifier in that model class ('fc' for ResNet models)
        '''
        super().__init__()
        self.base_model = base_model
        #check that the classifier is correctly identified for the model
        if not hasattr(self.base_model, classifier_name):
            raise ValueError(f"Base model does not have a layer named {classifier_name}")
        
        # Save classifer module for later use -- we are going to split the forward to expose the classifier layer
        self.classifier_name = classifier_name
        self.classifier = getattr(self.base_model, classifier_name) #retrieve and store the classifier module

        #Split the forward -- replace classifier with Identity for feature extraction
        setattr(self.base_model, classifier_name, nn.Identity())


    def forward(self, x):
        features = self.base_model(x)
        logits = self.classifier(features)
        return logits, features
    
    def restore_classifier(self): #resets the model to its original setting
        setattr(self.base_model, self.classifier_name, self.classifier)



# ------------- QAT Wrapper ----------------

class QATWrapper(nn.Module):
    '''
    This wrapper inserts all of the fake quantization models and activates the observer.
    It is assumed that, in the case that NC statistics are being collected, that the base
    model has already been wrapped in the feature extraction model, though for non NC collection
    this isn't necessary.
    '''

    def __init__(self, observer, base_model: nn.Module, num_bits: int=4, weights_only: bool=False):
        '''
        observer: takes an observer class used to identify range of values
        base_model_w_features: model being wrapped, if for NC then assumes that 
            we have already wrapped in the features class
        qat_bits: desired level of quantization
        weights_only: true if only quantizing weights (lighter version), false if activations as well
        '''
        super().__init__()
        self.model = base_model
        self.observer = observer
        self.num_bits = num_bits
        self.weights_only = weights_only
        self.insert_fake_quant() #automatically inserts all of the necessary fake quant modules
        self.classifier = self.model.classifier


    def insert_fake_quant(self):
        for module in self.model.modules():
            if hasattr(module, "weight") and isinstance(module.weight, torch.Tensor):
                #For each module with weight attribute, create and attach fake quantizer to the weights
                module.fake_quant_weights = FakeQuantSTE(num_bits=self.num_bits, symmetric=True, per_channel=True, observer=self.observer)

                #Create and attach activation fake quantizer, if option selected
                if not self.weights_only:
                    module.fake_quant_activations = FakeQuantSTE(num_bits=self.num_bits, symmetric = False, per_channel = False, observer= self.observer)
                else:
                    module.fake_quant_activations = None

                original_forward=module.forward #store original forward

                #define the wrapped version of the forward for the given module
                def wrapped_forward(x, original_forward=original_forward, module=module):
                    # Quantize weights
                    quantized_weights = module.fake_quant_weights(module.weight)  # quantize the weight tensor

                    # Save original weights' values (not the object)
                    original_weight_data = module.weight.data.clone()

                    # Update the parameter values in-place
                    module.weight.data = quantized_weights.data  # in-place value update

                    x = original_forward(x)  # run forward with quantized weights

                    # Restore original weight values in-place
                    module.weight.data = original_weight_data 

                    # Optional activation quantization
                    if hasattr(module, "fake_quant_activations") and module.fake_quant_activations:
                        x = module.fake_quant_activations(x)
                    return x


                module.forward = wrapped_forward #update the forward for the given module


    def forward(self, x):
        return self.model(x)
