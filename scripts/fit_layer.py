import torch
import torchaudio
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
    choices=("sao1_oobleck", "wav2vec2")
)
parser.add_argument(
    "--data_subset",
    type=str,
    default="all",
    choices=("all",),
)
parser.add_argument(
    "--hp_cutoff",
    type=float,
    default=None
)
parser.add_argument(
    "--lp_cutoff",
    type=float,
    default=None
)
parser.add_argument(
    "--output_dir",
    type=str,
    default="modules"
)
parser.add_argument(
    "--device",
    type=str,
    default="cpu",
    choices=("cpu", "cuda", "mps"),
)
parser.add_argument(
    "--chunk_duration",
    type=float,
    default=2.
)
parser.add_argument(
    "--batch_size",
    type=int,
    default=64
)
parser.add_argument(
    "--seed",
    type=int,
    default=35006
)
parser.add_argument(
    "--to_layer",
    type=str,
    required=True,
    help=(
        "The last linearized layer (inclusive). For architectures in the Wav2Vec2 family, "
        "pass an int between 0–6. For Oobleck, use one of ('b0r1', 'b0r2', 'b0r3', 'b0')."
    )
)

args = parser.parse_args()

loader = AudioSetDataset(
    chunk_duration=args.chunk_duration, 
    device=args.device
).get_minimal_loader(batch_size=args.batch_size, seed=args.seed)

for x in loader: break # get the first element of loader

if args.hp_cutoff is not None:
    x = torchaudio.functional.highpass_biquad(x, sample_rate=44100, cutoff_freq=args.hp_cutoff)
if args.lp_cutoff is not None:
    x = torchaudio.functional.lowpass_biquad(x, sample_rate=44100, cutoff_freq=args.lp_cutoff)

model = load(args.model_backend).to(args.device)

if args.model_backend == "sao1_oobleck":
    block_index = int(args.to_layer[1])
    if block_index != 0:
        raise NotImplementedError("block indices greater than 0 are not yet implemented")
    if len(args.to_layer) == 2:
        combined = oobleck_virtual_kernel(
            model.encoder.block[0], 
            "block", 
            model.encoder.conv1(x)
        ) @ ConvLayer.from_module(model.encoder.conv1)
    else:
        res_index = int(args.to_layer[3])
        if res_index > 3 or res_index < 1: 
            raise ValueError("invalid residual layer index")
        res_units = (
            model.encoder.block[0].res_unit1,
            model.encoder.block[0].res_unit2,
            model.encoder.block[0].res_unit3,
        )
        combined = ConvLayer.from_module(model.encoder.conv1)
        latent = model.encoder.conv1(x)
        for i in range(res_index):
            res_unit_approx = oobleck_virtual_kernel(
                res_units[i], 
                "res_unit", 
                latent
            )
            combined = res_unit_approx @ combined
            if i != res_index - 1: # no need to compute latent for last layer
                latent = res_units[i](latent)
    
elif args.model_backend == "wav2vec2":
    mono = x.mean(1, keepdim=True)
    combined = wav2vec2_virtual_kernel(model.feature_extractor.conv_layers, int(args.to_layer), mono)

output_path = f"{args.output_dir}/vk_{args.model_backend}_l{args.to_layer}_{"%g" % args.chunk_duration}s_{args.seed}"
if args.lp_cutoff is not None or args.hp_cutoff is not None:
    output_path += "_"
if args.hp_cutoff is not None:
    output_path += str("%g" % args.hp_cutoff)
if args.lp_cutoff is not None or args.hp_cutoff is not None:
    output_path += "-"
if args.lp_cutoff is not None:
    output_path += str("%g" % args.lp_cutoff)
output_path += ".pt"

torch.save(combined, output_path)
print("saved ConvLayer object at", output_path)