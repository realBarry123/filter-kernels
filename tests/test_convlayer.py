import torch
import math
import matplotlib.pyplot as plt
from filter_kernels.conv_layer import ConvLayer, SnakeLinearized

def test_comp(x):
    a = ConvLayer(
        weight=torch.randn((3, 2, 7)),
        bias=torch.randn((3,))
    )
    b = ConvLayer(
        weight=torch.randn((4, 3, 7)),
        bias=torch.randn((4,))
    )

    return (b @ a)(x) - b(a(x))

def test_comp_snake(x):
    a = ConvLayer(
        weight=torch.randn((3, 2, 7)),
        bias=torch.randn((3,))
    )

    features = 3
    batch = 16
    alpha = torch.randn((features,))
    beta = torch.randn((features,))
    snake = SnakeLinearized(features, alpha=alpha, beta=beta)
    latent_dataset = torch.randn((batch, features, 44100))
    snake.solve(latent_dataset)

    #b = ConvLayer(
    #    weight=torch.randn((4, 3, 7)),
    #    bias=torch.randn((4,))
    #)
    # print("h:", (b @ snake).weight.shape)

    return (snake @ a)(x) - snake.original(a(x))

def test_add(x):
    a = ConvLayer(
        weight=torch.randn((3, 2, 7)),
        bias=torch.randn((3,))
    )
    b = ConvLayer(
        weight=torch.randn((3, 2, 7)),
        bias=torch.randn((3,))
    )
    return (a + b)(x) - (a(x) + b(x))

def test_l_distrib(x):
    a = ConvLayer(
        weight=torch.randn((3, 2, 7)),
        bias=torch.randn((3,))
    )
    b = ConvLayer(
            weight=torch.randn((4, 3, 7)),
            bias=torch.randn((4,))
        )
    c = ConvLayer(
        weight=torch.randn((4, 3, 7)),
        bias=torch.randn((4,))
    )

    f1 = (b + c) @ a
    f2 = b @ a + c @ a
    return f1(x) - f2(x)

def test_r_distrib(x):
    a = ConvLayer(
        weight=torch.randn((3, 2, 7)),
        bias=torch.randn((3,))
    )
    b = ConvLayer(
            weight=torch.randn((3, 2, 7)),
            bias=torch.randn((3,))
        )
    c = ConvLayer(
        weight=torch.randn((4, 3, 7)),
        bias=torch.zeros((4,))
    )

    f1 = c @ (a + b)
    f2 = c @ a + c @ b
    return f1(x) - f2(x)

if __name__ == "__main__":
    TESTS = [
        test_comp,
        test_comp_snake,
        test_add,
        test_l_distrib, 
        test_r_distrib
    ]
    for test in TESTS:
        x = torch.randn((2, 40))
        error = test(x).detach()
        fig, ax = plt.subplots()
        ax.imshow(error)
        ax.set_title(f"Error for {test.__name__}")

        def _fmt(x):
            return round(x.item(), 2)
        
        plt.text(x=0, y=15, s=f"""
            median={_fmt(error.median())}
            range=[{_fmt(error.max())}, {_fmt(error.min())}]
        """)
        plt.show()