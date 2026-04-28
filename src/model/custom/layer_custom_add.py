import torch.nn as nn
from src.model.custom.linearFunction import *
import math

class CustomizedLinear(nn.Module):
    def __init__(self,
                 input_features,
                 output_features,
                 bias=True,
                 mask=None,
                 trainable_mask=False,
                 full_train=False,
                 constrained=False,
                 random_spare=False):
        """
        Argumens
        ------------------
        mask [numpy.array]:
            the shape is (n_input_feature, n_output_feature).
            the elements are 0 or 1 which declare un-connected or
            connected.
        bias [bool]:
            flg of bias.
        """
        super(CustomizedLinear, self).__init__()
        self.input_features = input_features
        self.output_features = output_features
        self.full_train = full_train

        self.weight = nn.Parameter(torch.Tensor(self.output_features, self.input_features))

        if bias:
            self.bias = nn.Parameter(torch.Tensor(self.output_features))
        else:
            self.register_parameter('bias', None)

        self.init_params()

            
            
        if mask is not None:
            mask = torch.tensor(mask, dtype=torch.float).t()
            self.mask = nn.Parameter(mask, requires_grad=False)
            if trainable_mask is True:
                if constrained == True:
                    self.trainable_mask = nn.Parameter(mask.clone().detach(), requires_grad=True)
                else:
                    if random_spare == True:
                        self.trainable_mask = nn.Parameter(torch.rand_like(mask), requires_grad=True)
                    else:
                        num_elements = mask.numel()
                        num_ones = int(mask.sum().item())

                        indices = torch.randperm(num_elements)[:num_ones]

                        random_spare_mask = torch.zeros(num_elements, dtype=torch.float, device=mask.device)

                        random_spare_mask[indices] = 1
                        
                        self.trainable_mask = nn.Parameter(random_spare_mask.view_as(mask), requires_grad=True)
            else:
                self.register_parameter('trainable_mask', None)
        else:
            self.register_parameter('mask', None)
            self.register_parameter('trainable_mask', None)

    def init_params(self):
        stdv = math.sqrt(3. * 1. / self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.zero_()

    def forward(self, input):
        if self.full_train is True and isinstance(self.trainable_mask, torch.Tensor):
            return input.mm((self.weight * self.trainable_mask).t())
        else:
            if isinstance(self.trainable_mask, torch.Tensor):
                return TrainableLinear.apply(input, self.weight, self.bias, self.mask, self.trainable_mask)
            else:
                return NotTrainableLinear.apply(input, self.weight, self.bias, self.mask)

    def extra_repr(self):
        return 'input_features={}, output_features={}, bias={}, mask={}'.format(
            self.input_features, self.output_features,
            self.bias is not None, self.mask is not None)


class Diagonal(nn.Module):
    def __init__(self,
                 input_features,
                 output_features,
                 bias=True,
                 trainable_mask=False,
                 full_train=False,
                 gcn=False,
                 tf_layer=False):
        """
        Argumens
        ------------------
        mask [numpy.array]:
            the shape is (n_input_feature, n_output_feature).
            the elements are 0 or 1 which declare un-connected or
            connected.
        bias [bool]:
            flg of bias.
        """
        super(Diagonal, self).__init__()
        self.tf_layer = tf_layer
        self.input_features = input_features
        
            
        self.output_features = output_features
        self.full_train = full_train

        self.weight = nn.Parameter(torch.Tensor(
            self.output_features, self.input_features))

        if bias:
            self.bias = nn.Parameter(
                torch.Tensor(self.output_features))
        else:
            self.register_parameter('bias', None)

        self.init_params()

        mask = torch.zeros(output_features, self.input_features)
        for i in range(input_features):  
            mask[math.floor(i / 3)][i] = 1.
                
        if mask is not None:
            mask = mask.float()
            self.mask = nn.Parameter(mask, requires_grad=False)
            if trainable_mask is True:
                self.trainable_mask = nn.Parameter(mask.clone().detach(), requires_grad=True)
            else:
                self.register_parameter('trainable_mask', None)
        else:
            self.register_parameter('mask', None)
            self.register_parameter('trainable_mask', None)

    def init_params(self):
        if self.tf_layer:
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5), mode='fan_in', nonlinearity='relu')
            
            if self.bias is not None:
                fan_in = self.weight.size(1)
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0.1
                nn.init.uniform_(self.bias, -bound, bound)
        else:
            stdv = math.sqrt(3. * 1. / self.weight.size(1))
            self.weight.data.uniform_(-stdv, stdv)
            if self.bias is not None:
                self.bias.data.zero_()

    def forward(self, input):
        if self.full_train is True and isinstance(self.trainable_mask, torch.Tensor):
            return input.mm((self.weight * self.trainable_mask).t())
        else:
            if isinstance(self.trainable_mask, torch.Tensor):
                return TrainableLinear.apply(input, self.weight, self.bias, self.mask, self.trainable_mask)
            else:
                return NotTrainableLinear.apply(input, self.weight, self.bias, self.mask)

    def extra_repr(self):
        return 'input_features={}, output_features={}, bias={}, mask={}'.format(
            self.input_features, self.output_features,
            self.bias is not None, self.mask is not None)


class GraphConvolutionLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(GraphConvolutionLayer, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)
    
    def forward(self, adj_matrix, x):
        x = torch.matmul(adj_matrix, x)
        x = self.linear(x)
        x = nn.functional.relu(x)
        return x