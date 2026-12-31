import torch
import numpy

from filter_kernels.convolvers import load
from filter_kernels.conv_layer import ConvLayer, SnakeLinear, oobleck_virtual_kernel, wav2vec2_virtual_kernel

def test_conv_reproduction():
    model = load("sao1_oobleck")
    conv = model.encoder.block[0].res_unit2.conv1 # Conv1d(128, 128, kernel_size=(7,), stride=(1,), padding=(9,), dilation=(3,))
    x = torch.randn(1, 128, 40)
    conv_hat = ConvLayer.from_module(conv)
    return conv(x), conv_hat(x)

def test_conv_composition():
    model = load("sao1_oobleck")
    conv1 = model.encoder.block[0].res_unit2.conv1 # Conv1d(128, 128, kernel_size=(7,), stride=(1,), padding=(9,), dilation=(3,))
    conv2 = model.encoder.block[0].res_unit2.conv2
    x = torch.randn(1, 128, 40)
    conv_hat = ConvLayer.from_module(conv2) @ ConvLayer.from_module(conv1)
    return conv2(conv1(x)), conv_hat(x)

def test_snake_reproduction():
    model = load("sao1_oobleck")
    snake = model.encoder.block[0].res_unit1.snake1
    x = torch.randn(1, 128, 40)
    snake_hat = SnakeLinear.from_module(snake).original
    return snake(x), snake_hat(x)

def test_res_reproduction():
    model = load("sao1_oobleck")
    res = model.encoder.block[1].res_unit2
    x = torch.randn(1, 128, 40)
    res_hat = oobleck_virtual_kernel(res, "res_unit", prev_latent=x)
    return res(x), res_hat(x)

def test_block_reproduction():
    model = load("sao1_oobleck")
    block = model.encoder.block[0]
    x = torch.randn(1, 128, 40)
    block_hat = oobleck_virtual_kernel(block, "block", prev_latent=x)
    return block(x), block_hat(x)

def test_wav2vec2_reproduction():
    conv_layers = load("wav2vec2").feature_extractor.conv_layers
    x = torch.randn(1, 1, 400) # this T should be (much) greater than 59
    TO_LAYER = 2
    linearized = wav2vec2_virtual_kernel(conv_layers, to_layer=TO_LAYER, prev_latent=x)
    y = x.clone()
    for i in range(0, TO_LAYER+1):
        y = conv_layers[i](y)
    return y, linearized(x)

import matplotlib.pyplot as plt

if __name__ == "__main__":
    TESTS = [
        test_conv_reproduction,
        test_conv_composition,
        test_snake_reproduction,
        test_res_reproduction,
        test_block_reproduction,
        test_wav2vec2_reproduction,
    ]
    for test in TESTS:
        truth, predicted = test()
        truth = truth.detach().squeeze(0)
        predicted = predicted.detach().squeeze(0)
        error = truth - predicted
        fig, (ax1, ax2, ax3) = plt.subplots(ncols=3)
        ax1.imshow(error)
        ax1.set_title(f"Error for {test.__name__}")

        def _fmt(x):
            return round(x.item(), 2)
        
        ax1.text(x=0, y=15, s=f"""
            median={_fmt(error.median())}
            range=[{_fmt(error.max())}, {_fmt(error.min())}]
            meanabs={_fmt(error.abs().mean())}
        """)
        bins = numpy.arange(-6, 6, step=0.2)
        ax2.hist(error.flatten(), bins=bins)
        ax3.hist(predicted.flatten(), bins=bins)
        ax3.hist(truth.flatten(), bins=bins)
        plt.show()