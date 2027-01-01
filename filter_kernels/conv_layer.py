from __future__ import annotations
import torch
from torch import nn
from einops import rearrange
import warnings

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
            weight: torch.Tensor = None, 
            bias: torch.Tensor = None, 
            padding: int | tuple = (0,),
            dilation: int = 1,
            stride: int = 1
        ):
        self.weight = dilate_1d(weight, dilation)
        self.bias = bias
        self.padding = (padding,) if isinstance(padding, int) else padding
        self.stride = stride

    @staticmethod
    def identity(features: int):
        return ConvLayer(torch.eye(features).unsqueeze(-1), torch.zeros(features))

    @staticmethod
    def from_module(module: nn.Module):
        try: 
            nn.utils.remove_weight_norm(module)
        except ValueError: pass

        dilation = module.dilation
        if isinstance(dilation, tuple):
            if len(dilation) != 1:
                raise ValueError("invalid dilation in module")
            dilation = dilation[0]
        weight = module.weight.detach().clone().cpu()

        stride = module.stride
        if isinstance(stride, tuple):
            if len(stride) != 1:
                raise ValueError("invalid stride in module")
            stride = stride[0]

        if module.bias is not None:
            bias = module.bias.detach().clone().cpu()
        else: 
            bias = torch.zeros((module.out_channels,))

        padding = module.padding

        return ConvLayer(
            weight=weight,
            bias=bias,
            padding=padding,
            dilation=dilation,
            stride=stride
        )
    
    def __call__(self, x: torch.Tensor):
        return nn.functional.conv1d(x, self.weight, self.bias, padding=self.padding, stride=self.stride)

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

    def __matmul__(self, other: ConvLayer | LayerNormLinear | LinearActivation):
        if isinstance(other, ConvLayer) or isinstance(other, LayerNormLinear):
            if self.weight.shape[1] != other.weight.shape[0]:
                raise ValueError(f"shape mismatch: cannot compose convolutions of shape {self.weight.shape} and {other.weight.shape}")
            weight, bias = ConvLayer._combine_conv1d(
                other.weight, other.bias, 
                dilate_1d(self.weight, other.stride), self.bias
            )
            if isinstance(other, ConvLayer):
                return ConvLayer(
                    weight=weight, 
                    bias=bias, 
                    padding=padd(self.padding[0] * other.stride, other.padding), 
                    stride=self.stride * other.stride
                )
            else: 
                return ConvLayer(weight=weight, bias=bias)
        if isinstance(other, LinearActivation):
            other_weight = torch.diag(other.weight.detach().squeeze(-1).squeeze(0)).unsqueeze(-1)
            weight, bias = ConvLayer._combine_conv1d(
                other_weight, other.bias.detach(),
                self.weight, self.bias
            )
            return ConvLayer(
                weight=weight, 
                bias=bias, 
                padding=self.padding, 
                stride=self.stride
            )
        raise ValueError("unsupported operand type")

    def __add__(self, other: ConvLayer):
        kernel_size = max(self.weight.shape[-1], other.weight.shape[-1])
        self_weight = pad_to(self.weight, kernel_size)
        other_weight = pad_to(other.weight, kernel_size)
        return ConvLayer(
            weight = self_weight + other_weight,
            bias = self.bias + other.bias, 
            padding = max(self.padding[0], other.padding[0]),
            stride=self.stride
        )
    
    def __str__(self):
        return f"ConvLayer(weight.shape={self.weight.shape}, bias.shape={self.bias.shape})"

    @staticmethod
    def _shuffle(x: torch.Tensor) -> torch.Tensor:
        rand_ids = torch.randperm(x.nelement())
        return x.reshape(-1)[rand_ids].reshape(x.shape)
    
    def shuffle(self):
        self.weight = self._shuffle(self.weight)
        self.bias = self._shuffle(self.bias)


class LinearActivation(nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.features = features
        self.weight = torch.nn.Parameter(torch.ones(self.features))
        self.bias = torch.nn.Parameter(torch.zeros(self.features))

    def original(self, x):
        raise NotImplementedError()

    def forward(self, x):
        # x: [batch, channels, time]
        # self.weight: [channels,]
        # self.bias: [channels,]
        return x * self.weight.unsqueeze(-1) + self.bias.unsqueeze(-1)
    
    def solve(self, x, y=None):
        # x: [batch, channels, time]
        if y is None: y = self.original(x)
        if x.shape[0] * x.shape[2] == 1:
            warnings.warn("x has 1 sample so STD doesn't exist (not good, try to get more data?); assuming bias=0")
            with torch.no_grad():
                self.bias.copy_(torch.zeros(self.features))
                self.weight.copy_((y / x).squeeze(0, 2))
            return
        xm = x.mean(dim=(0, 2), keepdim=True)
        ym = y.mean(dim=(0, 2), keepdim=True)
        EPS = 1e-5
        w = ((x - xm) * (y - ym)).sum((0, 2), keepdim=True) / (((x - xm) ** 2).sum((0, 2), keepdim=True) + EPS)
        b = ym - w * xm
        w = w.squeeze(0).squeeze(-1)
        b = b.squeeze(0).squeeze(-1)
        with torch.no_grad():
            self.weight.copy_(w)
            self.bias.copy_(b)

    def __matmul__(self, other: ConvLayer | LayerNormLinear):
        self_weight = torch.diag(self.weight.detach()).unsqueeze(-1)
        weight, bias = ConvLayer._combine_conv1d(
            other.weight, other.bias,
            self_weight, self.bias.detach()
        )
        if isinstance(other, ConvLayer):
            return ConvLayer(weight=weight, bias=bias, padding=other.padding, stride=other.stride)
        else:
            return ConvLayer(weight=weight, bias=bias)


class SnakeLinear(LinearActivation):
    def __init__(self, features: int, alpha: torch.Tensor = None, beta: torch.Tensor =None):
        super().__init__(features)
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

    @staticmethod
    def from_module(module: nn.Module):
        alpha = module.alpha if not module.logscale else torch.exp(module.alpha)
        beta = module.beta if not module.logscale else torch.exp(module.beta)
        features = module.alpha.shape[1]
        return SnakeLinear(features, alpha, beta)

    def original(self, x):
        # x: [batch, channels, time]
        # self.alpha: [channels,]
        # self.beta: [channels,]
        alpha = self.alpha.unsqueeze(-1)
        beta = self.beta.unsqueeze(-1)
        return x + torch.sin(alpha * x) ** 2 / torch.abs(beta)
    

class GELULinear(LinearActivation):
    def __init__(self, features: int):
        super().__init__(features)
        self.weight = torch.nn.Parameter(torch.ones(self.features))
        self.bias = torch.nn.Parameter(torch.zeros(self.features))
        self.gelu = nn.GELU()

    def original(self, x):
        return self.gelu(x)

class LayerNormLinear():
    def __init__(self, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-5):
        self.channels = gamma.shape[0]
        self.gamma = gamma.detach().clone()
        self.bias = beta.detach().clone()
        self.weight = torch.nn.Parameter(torch.ones(self.channels))
        self.eps = eps

    @staticmethod
    def from_module(module: nn.LayerNorm):
        if len(tuple(module.normalized_shape)) != 1:
            raise ValueError("don't do this")
        return LayerNormLinear(module.weight, module.bias, module.eps)

    def original(self, x):
        sigma = torch.sqrt(x.var(dim=1, unbiased=False, keepdim=True) + self.eps)
        mu = x.mean(dim=1, keepdim=True)
        return self.gamma.unsqueeze(-1) * (x - mu) / sigma + self.bias.unsqueeze(-1)

    def solve(self, x):
        # x: [batch, channel, time]
        c = (1 / torch.sqrt(x.var(dim=1, unbiased=False) + self.eps)).mean() # constant
        centering = torch.eye(self.channels) - 1/self.channels # [channel, channel]
        self.weight = (torch.diag(self.gamma) @ centering * c).unsqueeze(-1) # [channel, channel, 1]

    def forward(self, x):
        # x: [batch, channel, time]
        # Important note: nn.LayerNorm takes [batch, time, channel] as input as it can only do LayerNorm
        # over the last channel. In Wav2Vec2, the model actually transposes (b c t -> b t c) to perform
        # the operation and back again. This module will save me the trouble of doing that. 
        # return self.weight @ x + self.bias
        return nn.functional.conv1d(x, self.weight, self.bias)

    def __matmul__(self, other: ConvLayer):
        weight, bias = ConvLayer._combine_conv1d(other.weight, other.bias, self.weight, self.bias)
        return ConvLayer(weight, bias, stride=other.stride)


def oobleck_virtual_kernel(module: nn.Module, module_type: str, prev_latent: torch.Tensor = None) -> ConvLayer:
    # prev_latent: [batch, channels, time]
    if module_type == "res_unit":
        residual_stream = ConvLayer.identity(
            features=module.conv1.weight.shape[1],
        )
        conv1 = ConvLayer.from_module(module.conv1)
        conv2 = ConvLayer.from_module(module.conv2)
        if prev_latent is not None:
            snake1 = SnakeLinear.from_module(module.snake1)
            snake1.solve(prev_latent)
            snake2 = SnakeLinear.from_module(module.snake2)
            snake2.solve(module.conv1(module.snake1(prev_latent)))
            return residual_stream + conv2 @ snake2 @ conv1 @ snake1
        return residual_stream + conv2 @ conv1
    
    if module_type == "block":
        res_units = (module.res_unit1, module.res_unit2, module.res_unit3)
        latents = [prev_latent,]
        if prev_latent is not None:
            latents.append(module.res_unit1(latents[0]))
            latents.append(module.res_unit2(latents[1]))
            latents.append(module.res_unit3(latents[2]))
            res_units = [oobleck_virtual_kernel(
                unit, 
                "res_unit", 
                prev_latent=prev_latent
            ) for unit, prev_lat in zip(res_units, latents)]
        else:
            res_units = [oobleck_virtual_kernel(
                unit, 
                "res_unit", 
            ) for unit in res_units]
        combined = ConvLayer.identity(
            features=res_units[0].weight.shape[1],
        )
        for unit in res_units:
            combined = unit @ combined
        if prev_latent is not None:
            snake1_new = SnakeLinear.from_module(module.snake1)
            snake1_new.solve(latents[3])
            combined = snake1_new @ combined
        combined = ConvLayer.from_module(module.conv1) @ combined
        return combined
    
    if module_type == "encoder":
        raise NotImplementedError("don't do this, virtual_kernel for \"encoder\" is not accelerated yet and will take forever on your potato cpu")
        combined = ConvLayer.from_module(module.conv1)
        for block in module.block:
            combined *= oobleck_virtual_kernel(block, "block")
        combined *= ConvLayer.from_module(module.conv2)
        return combined
    raise ValueError(f'"{module_type}" is not a valid module type')

def wav2vec2_virtual_kernel(conv_layers, to_layer, prev_latent: torch.Tensor = None):
    channels = conv_layers[0].conv.weight.shape[1]
    combined = ConvLayer.identity(
        features=channels,
    )
    latent = prev_latent.detach().clone()
    for i in range(0, to_layer+1):
        conv = ConvLayer.from_module(conv_layers[i].conv)
        latent = conv(latent)

        layer_norm = LayerNormLinear.from_module(conv_layers[i].layer_norm)
        layer_norm.solve(latent)
        latent = layer_norm.original(latent)

        activation = GELULinear(latent.shape[1])
        activation.solve(latent)
        latent = nn.functional.gelu(latent)
        combined = activation @ layer_norm @ conv @ combined
    return combined
        
