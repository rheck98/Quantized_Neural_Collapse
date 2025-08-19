import torch
import torch.nn as nn
import torch.quantization as quant

'''
In this script we define all of the necessary tools for quantization-aware-training
at any bit size. In the case of int8 quantization, we will fall back to the pytorch
quantization library because it supports inerence as well, but for smaller bit size
we make our own ''Fake quantization'' fo the forward pass and then use STE in the
backward pass

Recall: given scale and zero-point we calculate x_quant=round(x/scale+zero_point)

This set-up is formatted to automatically do symmetric, per-channel quantization
for weights and asymmetric per tensor quantization for activations (if option selected)

Symmetric: zero point fixed to 0 (bad for activations generally if using ReLU because
zero point will clearly not be 0 there; ok for weights because often zero centered naturally)

Asymmetric: zero point allowed to be non-zero

Per Channel: each output channel gets its own zero point and scale; typically used for
weight quantization where accuracy matters more. ranges vary widely by channel!

Per Tensor: track mins and maxes across whole tensor and apply one scale. Generally for 
activations, the range is similar across channels, and activations change significantly
per batch bc data dependent--makes them much more expensive.
'''


# ------Observers--------
'''
Observers are important in quantization because they allow the model to track the
range of values for a given set of weights and/or activations in order to scale 
appropriately to the quantization range

We have separate observers for symmetric per channel (weights) and asymmetric per
tensor (activations)
'''

class MinMaxObserver(nn.Module):
    
    def __init__(self, symmetric: bool, per_channel: bool, num_bits: int, ch_axis: int=0):
        '''
        symmetric: True if quantization is symmetric about 0 (weights), False o.w.
        per_channel: True if each output channel gets its own zero point and scale,
            False o.w.
        num_bits: desired level of quantization
        ch_axis: tells which dimension of the tensor corresponds to the channel index
        '''
        
        super().__init__()
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.num_bits = num_bits
        self.ch_axis = ch_axis
        #min_val, max_val are placeholders until we have the size of the desired tensor
        #these will be updated on the first forward call
        self.min_val = None
        self.max_val = None


        #constants, fixed throughout--quantization range
        if self.symmetric: #usually for weights
            self.q_max=(2 ** (self.num_bits-1)-1)
            self.q_min=-self.q_max
        else:
            self.q_min=0
            self.q_max=2**self.num_bits-1

    '''Typical use case: symmetric=per_channel=True for weights, symmetric=per_channel=False for activations'''
    
    def _init_buffers(self,x):
        '''Needed so that per-channel buffers broadcast correctly across the tensor later.
        We need min_val, max_val to have one entry per channel along self.ch_axis, broadcastable
        in all other directions--this will be automatically called the first time forward runs
        The  x is needed because we need the size for the channel.'''
        if self.per_channel:
            shape=[1] * x.dim() #this will be the shape of the tensor for broadcasting purposes
            shape[self.ch_axis]=x.size(self.ch_axis) #changes the dimension of the channel to the correct size
            #initialize so will be immediately overwritten by first entry
            self.register_buffer("min_val", torch.full(shape, float("inf"), device=x.device, dtype=x.dtype))
            self.register_buffer("max_val", torch.full(shape, float("-inf"), device=x.device, dtype=x.dtype))
        else: #per tensor quantization means we have a single value only 
            self.register_buffer("min_val", torch.tensor(float("inf"), device=x.device, dtype=x.dtype))
            self.register_buffer("max_val", torch.tensor(float("-inf"), device=x.device, dtype=x.dtype))

    def forward(self, x: torch.Tensor):
        '''
        Observes the current tensor, compares minimum/maximum value in the tensor to the
        current minimum/maximum observed value and updates if needed
        '''
        if self.min_val is None or self.max_val is None:
            self._init_buffers(x) #this will be run at the first step
        if self.per_channel: #for weights typically
            #identify all axes *except* for channel axis
            reduce_axes=[i for i in range(x.ndim) if i!= self.ch_axis]
            #Compute per-channel min and max, keep dimensions for broadcasting
            cur_min, cur_max = x.amin(dim=reduce_axes, keepdim=True), x.amax(dim=reduce_axes, keepdim=True) #dim=reduce_axes tells python to reduce along all dimensions except channel axis!
        else:
            cur_min, cur_max= x.min(), x.max()

        #update min and max values--works for both cases bc element-wise operation
        self.min_val = torch.minimum(self.min_val, cur_min)
        self.max_val = torch.maximum(self.max_val, cur_max)

        return x

    def compute_zp_scale(self):
        '''
        Given desired quantization precision, calculates the necessary scale per step
        and zero point
        '''
        if self.symmetric: #usually for weights
            max_abs=torch.max(self.min_val.abs(), self.max_val.abs())
            scale = torch.where(max_abs == 0, torch.tensor(1.0, device=max_abs.device), max_abs / self.q_max) #For k-bit quantization, I have 2^k possible values; splitting by 2^k-1 pieces makes 2^k-1 values
            #Note that we also safeguard for when all values are 0 because that will cause division by zero later
            zero_point=torch.zeros_like(scale) #ensures that sizes match
        else:
            scale = torch.where((self.max_val - self.min_val) == 0,
                    torch.tensor(1.0, device=self.max_val.device),
                    (self.max_val - self.min_val) / (self.q_max - self.q_min))
            zero_point=torch.round(self.q_min-self.min_val/scale)
            zero_point=torch.clamp(zero_point, self.q_min, self.q_max)
        return zero_point, scale
    


# --------- Fake Quantization Module w/ STE ------------

class FakeQuantSTE(nn.Module):
    '''
    This is a module that will be inserted after weight matrices and activations (if option selected)
    to quantize the inputs manually. We use the Straight-Through Estimator (STE) as the backward pass,
    which treats this module as the identity to make it differentiable. This is standard in practice,
    and it is implemented automatically by subclassing nn.Module and applying ''round''
    '''
    def __init__(self, symmetric: bool, per_channel: bool, observer, num_bits: int=4, ch_axis: int=0):
        super().__init__()
        self.num_bits = num_bits
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.observer=observer(symmetric=symmetric, per_channel=per_channel, num_bits=num_bits, ch_axis=ch_axis)



    '''
    Currently the plan is define custom observers, and make sure that the shapes always match
    If we change this later, then we need this helper function as well
    def _reshape_qparams(self, t, x):
        if not self.per_channel:
            return t
        shape = [1] * x.dim()
        shape[self.observer.ch_axis] = x.size(self.observer.ch_axis)
        return t.view(shape)
    '''

    def forward(self, x):
        self.observer.forward(x) #Update min/max values
        zero_point, scale = self.observer.compute_zp_scale()

        #we round the tensor to the nearest point in the integer grid, and ensure that it doesn't go outside of the quantization range
        x_int = torch.clamp(torch.round(x / scale + zero_point), self.observer.q_min, self.observer.q_max)
        #then map back to the float range
        x_fake = (x_int - zero_point) * scale

        return x+(x_fake-x).detach() #overrides that torch.round has zero gradient; gives STE
