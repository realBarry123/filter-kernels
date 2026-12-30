# On First-few-layer Linear Filters in Waveform-based CNNs

## About

Hi there! This project is a work in progress. 

The project builds off the fact that convolutional neural networks trained on raw waveforms learn band-pass filters in their first layer. I ask what happens when the first-layer convolutional kernel is not wide enough to implement a band-pass filter on its own, and hypothesize that the network uses a composition of its first few layers to construct such filters. 

To uncover these *expanded weights*, I use a method similar to [Voss et al. 2020](https://distill.pub/2020/circuits/visualizing-weights/): the composition of convolutional layers forms a new convolutional layer with larger kernels. Unlike previous work, which replaces activation functions with a similar linear[^1] one (e.g. ReLU becomes the identity), I train these linearizations by a linear regression over real audio samples. This admits a relatively clean interpretation: the resulting kernels represent a linear approximation of the effect of the nonlinear transformation *on a particular dataset*.

Since this linear approximation is dataset-dependent, coming experiments will include comparing the fitted linear filters between different datasets.

[^1]: When I say linear, I really mean affine. 