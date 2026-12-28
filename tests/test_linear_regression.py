import torch
from filter_kernels.conv_layer import SnakeLinear, GELULinear
from einops import rearrange
import matplotlib.pyplot as plt

def r_squared(y, y_hat):
    ss_res = ((y - y_hat) ** 2).sum().item()
    ss_tot = ((y - y.mean()) ** 2).sum().item()
    return 1 - ss_res / ss_tot

def test_snake_regression(x):
    features = x.shape[1]
    snake = SnakeLinear(features, alpha=torch.randn((features,)), beta=torch.randn((features,)))
    y = snake.original(x)
    snake.solve(x, y)
    y_hat = snake(x).detach()
    x = rearrange(x, "batch channel time -> (batch time) channel")[:, 0]
    y = rearrange(y, "batch channel time -> (batch time) channel")[:, 0]
    y_hat = rearrange(y_hat, "batch channel time -> (batch time) channel")[:, 0]

    plt.axline([0, 0], slope=1, linestyle="--", color="#D0D0D0")
    plt.axline([0, 0], slope=0, linestyle="--", color="#D0D0D0")
    plt.axline([0, 0], [0, 1], linestyle="--", color="#D0D0D0")
    plt.plot(x, y, ".", color="#0000FF02")
    plt.plot(x, y_hat, ".", color="#FF800002")
    plt.plot(x, x, ".", color="#FF000002")

    plt.title(
        "Snake function linearizations:\n" 
        f"identity (R^2 = {r_squared(y, x):.5f})\n"
        f"linear estimation (R^2 = {r_squared(y, y_hat):.5f})\n",
    )
    plt.tight_layout()
    plt.xlabel("input")
    plt.ylabel("output")
    plt.gca().set_aspect('equal')
    plt.show()

def test_gelu_regression(x):
    features = x.shape[1]
    gelu = GELULinear(features)
    y = gelu.original(x)
    gelu.solve(x, y)
    y_hat = gelu(x).detach()
    x = rearrange(x, "batch channel time -> (batch time) channel")[:, 0]
    y = rearrange(y, "batch channel time -> (batch time) channel")[:, 0]
    y_hat = rearrange(y_hat, "batch channel time -> (batch time) channel")[:, 0]

    plt.axline([0, 0], slope=1, linestyle="--", color="#D0D0D0")
    plt.axline([0, 0], slope=0, linestyle="--", color="#D0D0D0")
    plt.axline([0, 0], [0, 1], linestyle="--", color="#D0D0D0")
    plt.plot(x, y, ".", color="#0000FF02")
    plt.plot(x, y_hat, ".", color="#FF800002")
    plt.plot(x, x, ".", color="#FF000002")

    plt.title(
        "GELU function linearizations:\n" 
        f"identity (R^2 = {r_squared(y, x):.5f})\n"
        f"linear estimation (R^2 = {r_squared(y, y_hat):.5f})\n",
    )
    plt.tight_layout()
    plt.xlabel("input")
    plt.ylabel("output")
    plt.gca().set_aspect('equal')
    plt.show()

if __name__ == "__main__":
    batch = 32
    channels = 2
    time = 441
    test_snake_regression(torch.randn(batch, channels, time))
    test_gelu_regression(torch.randn(batch, channels, time))