
import torch
from filter_kernels.conv_layer import dilate_1d
import matplotlib.pyplot as plt

def test_dilate_1d():
    plt.imshow(dilate_1d(torch.randn(64, 32, 5), rate=3)[0, 0].unsqueeze(0))
    plt.show()

if __name__ == "__main__":
    test_dilate_1d()