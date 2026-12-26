from __future__ import annotations
import torch
from torch import nn
from einops import rearrange

def padd(pad1: int | tuple, pad2: int | tuple) -> tuple:
    pad1 = (pad1, pad1) if isinstance(pad1, int) else pad1
    pad2 = (pad2, pad2) if isinstance(pad2, int) else pad2
    if len(pad1) == 1: pad1 = (pad1[0], pad1[0])
    if len(pad2) == 1: pad2 = (pad2[0], pad2[0])
    pad = (pad1[0] + pad2[0], pad1[1] + pad2[1])
    if pad[0] == pad[1]:
        return (pad[0],)
    return pad

def pad_to(kernel, size):
    padding = (size - kernel.shape[-1]) // 2
    return nn.functional.pad(kernel, (padding, padding))

def dilate_1d(kernel: torch.Tensor, rate: int):
    if len(kernel.shape) != 3:
        raise ValueError("dilate_1d() expects 3D tensor")
    if rate < 1:
        raise ValueError("rate must be strictly positive")
    if rate == 1:
        return kernel
    kernel = torch.cat((kernel.unsqueeze(-1), torch.zeros(tuple(kernel.shape) + (rate-1,))), dim=-1) # (out, in, ker, zero)
    kernel = rearrange(kernel, "out in ker zero -> out in (ker zero)")
    return kernel[:, :, :-rate+1]

class ConvLayer():
    """
    Notable properties: 
    - (B @ A)(x) := B(A(x))
    - Right-distributivity: (B + C) @ A = (B @ A) + (C @ A)
    """
    def __init__(
            self, 
            module: nn.Module = None, 
            weight: torch.Tensor = None, 
            bias: torch.Tensor = None, 
            in_features: int = None, 
            out_features: int = None, 
            padding: int | tuple = (0,),
            dilation: int = 1,
        ):
        self.weight = None if weight is None else dilate_1d(weight, dilation)
        self.bias = bias
        self.padding = (padding,) if isinstance(padding, int) else padding
        if in_features is not None and out_features is not None:
            self.weight = torch.ones((out_features, in_features, 1))
            self.bias = torch.zeros((out_features,))
        if module is not None:
            try: 
                nn.utils.remove_weight_norm(module)
            except ValueError: pass

            dilation = module.dilation
            if isinstance(dilation, tuple):
                if len(dilation) != 1:
                    raise ValueError("invalid dilation in module")
                dilation = dilation[0]
            self.weight = dilate_1d(module.weight.detach().clone().cpu(), dilation)

            if module.bias is not None:
                self.bias = module.bias.detach().clone().cpu()
            else: 
                self.bias = torch.zeros((module.out_channels,))
            self.padding = module.padding
    
    def __call__(self, x: torch.Tensor):
        return nn.functional.conv1d(x, self.weight, self.bias, padding=self.padding)

    @staticmethod
    def _combine_conv1d(w1, b1, w2, b2):
        """
        Element-wise (true) convolution.
        Adapted from https://stackoverflow.com/a/58357816/
        """
        weight = nn.functional.conv1d(
            w1.permute(1, 0, 2), 
            w2.flip(-1), # flip because this is actually correlation
            padding=w2.shape[-1] - 1
        ).permute(1, 0, 2)
        bias = w2.sum(-1) @ b1 + b2
        return weight, bias

    def __matmul__(self, other: ConvLayer | SnakeLinearized):
        if isinstance(other, ConvLayer):
            if self.weight.shape[1] != other.weight.shape[0]:
                raise ValueError(f"shape mismatch: cannot compose convolutions of shape {self.weight.shape} and {other.weight.shape}")
            weight, bias = self._combine_conv1d(
                other.weight, other.bias, 
                self.weight, self.bias
            )
            return ConvLayer(weight=weight, bias=bias, padding=padd(self.padding, other.padding))
        if isinstance(other, SnakeLinearized):
            print(self.weight.shape)
            other_weight = torch.diag(other.weight.detach().squeeze(-1).squeeze(0)).unsqueeze(-1)
            print(other_weight.shape)
            weight, bias = self._combine_conv1d(
                other_weight, other.bias.detach(),
                self.weight, self.bias
            )
            return ConvLayer(weight=weight, bias=bias, padding=self.padding)
        raise ValueError("unsupported operand type")

    def __add__(self, other: ConvLayer):
        kernel_size = max(self.weight.shape[-1], other.weight.shape[-1])
        self_weight = pad_to(self.weight, kernel_size)
        other_weight = pad_to(other.weight, kernel_size)
        return ConvLayer(
            weight = self_weight + other_weight,
            bias = self.bias + other.bias, 
            padding = max(self.padding, other.padding)
        )
    
    def __str__(self):
        return f"ConvLayer(weight.shape={self.weight.shape}, bias.shape={self.bias.shape})"

    @staticmethod
    def _shuffle(x: torch.Tensor) -> torch.Tensor:
        rand_ids = torch.randperm(x.nelement())
        return x.view(-1)[rand_ids].view(x.shape)
    
    def shuffle(self):
        self.weight = self._shuffle(self.weight)
        self.bias = self._shuffle(self.bias)

class SnakeLinearized(nn.Module):
    def __init__(self, features=None, module=None, alpha=None, beta=None):
        super().__init__()
        self.features = features
        if module is not None:
            alpha = module.alpha if not module.logscale else torch.exp(module.alpha)
            beta = module.beta if not module.logscale else torch.exp(module.beta)
            self.features = module.alpha.shape[1]
        self.register_buffer(
            "alpha", 
            torch.zeros((features,)) if alpha is None 
            else alpha.squeeze(0).squeeze(-1).detach().clone()
        )
        self.register_buffer(
            "beta", 
            torch.zeros((features,)) if beta is None 
            else beta.squeeze(0).squeeze(-1).detach().clone()
        )
        # Initialize as identity
        self.weight = torch.nn.Parameter(torch.ones(self.features))
        self.bias = torch.nn.Parameter(torch.zeros(self.features))

    def original(self, x):
        # x: [batch, channels, time]
        # self.alpha: [channels,]
        # self.beta: [channels,]
        alpha = self.alpha.unsqueeze(-1)
        beta = self.beta.unsqueeze(-1)
        return x + torch.sin(alpha * x) ** 2 / torch.abs(beta)

    def forward(self, x):
        # x: [batch, channels, time]
        # self.weight: [channels,]
        # self.bias: [channels,]
        return x * self.weight.unsqueeze(-1) + self.bias.unsqueeze(-1)

    def solve(self, x, y=None):
        # x: [batch, channels, time]
        if y is None: y = self.original(x)
        xm = x.mean(dim=(0, 2), keepdim=True)
        ym = y.mean(dim=(0, 2), keepdim=True)
        w = ((x - xm) * (y - ym)).sum((0, 2), keepdim=True) / ((x - xm) ** 2).sum((0, 2), keepdim=True)
        b = ym - w * xm
        w = w.squeeze(0).squeeze(-1)
        b = b.squeeze(0).squeeze(-1)
        print("w:", w.shape)
        print("b:", b.shape)
        with torch.no_grad():
            self.weight.copy_(w)
            self.bias.copy_(b)

    def __matmul__(self, other: ConvLayer):
        self_weight = torch.diag(self.weight.detach().squeeze(-1).squeeze(0)).unsqueeze(-1)
        print("w2:", self_weight.shape)
        print("b2:", self.bias.shape)
        print("b1:", other.bias.shape)
        weight, bias = other._combine_conv1d(
            other.weight, other.bias,
            self_weight, self.bias.detach()
        )
        return ConvLayer(weight=weight, bias=bias, padding=other.padding)

def oobleck_virtual_kernel(module: nn.Module, module_type: str, fit_snakes: bool = False, prev_latent: torch.Tensor = None) -> ConvLayer:
    # prev_latent: [batch, channels, time]
    if module_type == "res_unit":
        residual_stream = ConvLayer(
            in_features=module.conv1.weight.shape[1],
            out_features=module.conv2.weight.shape[0]
        ) # identity kernel skip connection
        if fit_snakes:
            snake1_new = SnakeLinearized(module.snake1)
            snake1_new.solve(prev_latent)
        return residual_stream + ConvLayer(module.conv2) @ ConvLayer(module.conv1)
    
    if module_type == "block":
        res_units = (module.res_unit1, module.res_unit2, module.res_unit3)
        latents = (prev_latent,)
        if fit_snakes:
            latents.append(module.res_unit1(latents[0]))
            latents.append(module.res_unit2(latents[1]))
            latents.append(module.res_unit3(latents[2]))
            res_units = [oobleck_virtual_kernel(
                unit, 
                "res_unit", 
                fit_snakes=True,
                prev_latent=prev_latent
            ) for unit, prev_latent in zip(res_units, latents)]
        else:
            res_units = [oobleck_virtual_kernel(
                unit, 
                "res_unit", 
            ) for unit in res_units]
        combined = ConvLayer(
            in_features=res_units[0].weight.shape[1],
            out_features=res_units[0].weight.shape[1]
        ) # init as identity
        for unit in res_units:
            combined = unit @ combined
        if fit_snakes:
            snake1_new = SnakeLinearized(module.snake1)
            snake1_new.solve(latents[3])
            combined = snake1_new @ combined
        combined = ConvLayer(module.conv1) @ combined
        return combined
    
    if module_type == "encoder":
        raise NotImplementedError("don't do this, virtual_kernel for \"encoder\" is not accelerated yet and will take forever on your potato cpu")
        combined = ConvLayer(module.conv1)
        for block in module.block:
            combined *= oobleck_virtual_kernel(block, "block")
        combined *= ConvLayer(module.conv2)
        return combined
    raise ValueError(f'"{module_type}" is not a valid module type')
