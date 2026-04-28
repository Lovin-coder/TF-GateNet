import torch.nn as nn
from src.model.custom.linearFunction import *
import math


class GatedCustomizedLinear(nn.Module):
    """Apply masked linear weights with an output-wise dynamic gate."""
    def __init__(self,
                 input_features, output_features,
                 bias=True, mask=None,
                 trainable_mask=False, full_train=False,
                 gate_cond_dim=0,
                 gate_temperature=1.0,
                 gate_init=0.0):
        super().__init__()
        self.base = CustomizedLinear(input_features, output_features, bias,
                                     mask=mask, trainable_mask=trainable_mask,
                                     full_train=full_train)
        assert self.base.mask is not None, "GatedCustomizedLinear 需要先验掩膜 mask"
        deg = self.base.mask.sum(dim=1).clamp(min=1.0)
        self.register_buffer("deg_sqrt", deg.sqrt())

        self.g_scale = nn.Parameter(torch.zeros(output_features) + gate_init)
        self.g_bias  = nn.Parameter(torch.zeros(output_features))
        self.cond_proj = nn.Linear(gate_cond_dim, output_features, bias=False) if gate_cond_dim > 0 else None
        self.gate_temperature = gate_temperature

        self._last_gate = None

    def forward(self, x, cond=None):
        y = self.base(x)
        h = x.matmul(self.base.mask.t()) / self.deg_sqrt
        logits = h * self.g_scale + self.g_bias
        if (self.cond_proj is not None) and (cond is not None):
            logits = logits + self.cond_proj(cond)
        g = torch.sigmoid(logits / self.gate_temperature)
        self._last_gate = g
        return y * g

    @torch.no_grad()
    def last_gate(self):
        return self._last_gate

    def regularization(self, l1=0.0, entropy=0.0):
        """Return gate sparsity and entropy regularization."""
        if self._last_gate is None or (l1 <= 0.0 and entropy <= 0.0):
            return torch.zeros((), device=self.base.weight.device)
        g = self._last_gate.clamp(1e-6, 1-1e-6)
        reg = 0.0
        if l1 > 0:
            reg = reg + l1 * g.mean()
        if entropy > 0:
            reg = reg + entropy * (g * torch.log(g) + (1-g) * torch.log(1-g)).mean().neg()
        return reg


class MaskedEdgeAttentionLinear(nn.Module):
    """Compute edge attention only over mask-enabled edges."""
    def __init__(self,
                 input_features, output_features,
                 bias=True, mask=None,
                 trainable_mask=False, full_train=False,
                 attn_dim=32, attn_drop=0.0, temperature=1.0):
        super().__init__()
        self.base = CustomizedLinear(input_features, output_features, bias,
                                     mask=mask, trainable_mask=trainable_mask,
                                     full_train=full_train)
        assert self.base.mask is not None
        self.key   = nn.Linear(input_features, attn_dim, bias=False)
        self.query = nn.Parameter(torch.empty(output_features, attn_dim))
        nn.init.xavier_uniform_(self.query)
        self.attn_drop  = nn.Dropout(attn_drop)
        self.temperature= temperature
        self.register_buffer("mask_bool", (self.base.mask > 0))
        self._last_alpha = None

    def forward(self, x):
        K = self.key(x)
        S = torch.einsum('pd,bgd->bpg', self.query, K)
        S = S.masked_fill(~self.mask_bool.unsqueeze(0), float('-inf'))
        alpha = torch.softmax(S / self.temperature, dim=2)
        alpha = self.attn_drop(alpha)
        self._last_alpha = alpha

        Wm = self.base.weight * (self.base.trainable_mask
                                 if isinstance(self.base.trainable_mask, torch.Tensor)
                                 else self.base.mask)
        W_eff = alpha * Wm.unsqueeze(0)

        y = torch.bmm(x.unsqueeze(1), W_eff.transpose(1, 2)).squeeze(1)
        if self.base.bias is not None:
            y = y + self.base.bias
        return y

    @torch.no_grad()
    def last_alpha(self):
        return self._last_alpha

    def regularization(self, l1=0.0, entropy=0.0):
        if self._last_alpha is None:
            return torch.tensor(0.0, device=self.base.weight.device)
        a = self._last_alpha.clamp(1e-6, 1-1e-6)
        reg = 0.0
        if l1 > 0:
            reg = reg + l1 * a.mean()
        if entropy > 0:
            reg = reg + entropy * (a * torch.log(a)).mean().neg()
        return reg



class CustomizedLinear(nn.Module):
    def __init__(self,
                 input_features,
                 output_features,
                 bias=True,
                 mask=None,
                 trainable_mask=False,
                 full_train=False):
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
                self.trainable_mask = nn.Parameter(mask.clone().detach(), requires_grad=True)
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
                 gcn=False):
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
