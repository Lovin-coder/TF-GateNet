import torch


class NotTrainableLinear(torch.autograd.Function):
    """
    autograd function which masks it's weights by 'mask'.
    """

    @staticmethod
    def forward(ctx, input, weight, bias=None, mask=None):
        if mask is not None:
            weight = weight * mask

        output = input.mm(weight.t())
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)

        ctx.save_for_backward(input, weight, bias, mask)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias, mask = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = grad_mask = None

        if ctx.needs_input_grad[0]:
            grad_input = grad_output.mm(weight)

        if ctx.needs_input_grad[1]:
            grad_weight = grad_output.t().mm(input)
            if mask is not None:
                grad_weight = grad_weight * mask

        if ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum(0).squeeze(0)

        return grad_input, grad_weight, grad_bias, grad_mask


class TrainableLinear(torch.autograd.Function):
    """
    autograd function which masks it's weights by 'mask'.
    """

    @staticmethod
    def forward_2(ctx, input, weight, bias=None, mask=None, trainable_mask=None):
        if mask is not None and trainable_mask is not None:
            trainable_mask = torch.sigmoid(trainable_mask) * mask
            weight = weight * trainable_mask

        output = input.mm(weight.t())
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)

        ctx.save_for_backward(input, weight, bias, mask, trainable_mask)
        return output
    

    @staticmethod
    def backward_2(ctx, grad_output):
        input, weight, bias, mask, trainable_mask = ctx.saved_tensors
        grad_input = grad_weight = grad_bias = grad_mask = grad_trainable_mask = None

        if ctx.needs_input_grad[0] and trainable_mask is not None:
            grad_input = grad_output.mm(weight * trainable_mask)

        if ctx.needs_input_grad[1]:
            grad_weight = grad_output.t().mm(input)
            if trainable_mask is not None:
                grad_weight.mul_(trainable_mask.to(grad_weight.dtype))

        if ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum(0).squeeze(0)

        if ctx.needs_input_grad[4] and trainable_mask is not None:
            grad_trainable_mask = grad_output.t().mm(input) * weight

        return grad_input, grad_weight, grad_bias, grad_mask, grad_trainable_mask
    
    
    
    def forward(ctx, input, weight, bias=None, mask=None, trainable_mask=None):
        s = torch.sigmoid(trainable_mask)
        s_masked = s * mask
        W_eff = weight * s_masked

        output = input.mm(W_eff.t())
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)

        ctx.save_for_backward(input, weight, bias, s, mask, s_masked)
        return output
    
    
    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias, s, mask, s_masked = ctx.saved_tensors
        W_eff = weight * s_masked

        grad_input = grad_weight = grad_bias = grad_logits = grad_mask = None

        if ctx.needs_input_grad[0]:
            grad_input = grad_output.mm(W_eff)

        if ctx.needs_input_grad[1]:
            grad_weight = grad_output.t().mm(input) * s_masked

        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum(0)

        if ctx.needs_input_grad[4]:
            dLdW_unmasked = grad_output.t().mm(input)
            dLdW_on_logits = dLdW_unmasked * weight
            grad_logits = (dLdW_on_logits * mask) * (s * (1.0 - s))

        return grad_input, grad_weight, grad_bias, grad_logits, None
