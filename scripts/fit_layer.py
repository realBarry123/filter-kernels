import torch
from tqdm import tqdm
import argparse

from filter_kernels.conv_layer import oobleck_virtual_kernel, wav2vec2_virtual_kernel, ConvLayer
from filter_kernels.utils.audio_datasets import AudioSetDataset
from filter_kernels.convolvers import load

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model_backend",
    type=str,
    required=True,
    choices=("sao1_oobleck",),
)
parser.add_argument(
    "--data_subset",
    type=str,
    required=True,
    choices=("all",),
)
parser.add_argument(
    "--output_dir",
    type=str,
    default="modules",
    choices=("sao1_oobleck"),
)
parser.add_argument(
    "--device",
    type=str,
    default="cpu",
    choices=("cpu", "cuda", "mps"),
)
parser.add_argument(
    "--chunk_duration",
    type=int,
    default=2
)
parser.add_argument(
    "--batch_size",
    type=int,
    default=129
)
parser.add_argument(
    "--seed",
    type=int,
    default=35006
)

args = parser.parse_args()

loader = AudioSetDataset(
    chunk_duration=args.chunk_duration, 
    device=args.device
).get_minimal_loader(batch_size=args.batch_size, seed=args.seed)

for x in loader: break # get the first element of loader

model = load(args.model_backend).to(args.device)

if args.model_backend == "sao1_oobleck":
    output_path = f"{args.output_dir}/vk_sao1_oobleck_b0r1_{args.data_subset}.pt"
    combined = oobleck_virtual_kernel(
        model.encoder.block[0].res_unit1, 
        "res_unit", 
        model.encoder.conv1(x)
    ) @ ConvLayer.from_module(model.encoder.conv1)

elif args.model_backend == "wav2vec2":
    output_path = f"{args.output_dir}/vk_wav2vec2_l2_{args.data_subset}.pt"
    combined = wav2vec2_virtual_kernel(model.feature_extractor.conv_layers, 2, x)

else: 
    raise NotImplementedError()

torch.save(combined, output_path)
print("saved ConvLayer object at", output_path)