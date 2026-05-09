# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""Generate images using pretrained network pickle."""

import os
import re
from typing import List, Optional, Tuple, Union

import click
import dnnlib
import numpy as np
import PIL.Image
import torch

import legacy
from torch_utils import gen_utils, misc



#----------------------------------------------------------------------------

def parse_range(s: Union[str, List]) -> List[int]:
    '''Parse a comma separated list of numbers or ranges and return a list of ints.

    Example: '1,2,5-10' returns [1, 2, 5, 6, 7]
    '''
    if isinstance(s, list): return s
    ranges = []
    range_re = re.compile(r'^(\d+)-(\d+)$')
    for p in s.split(','):
        m = range_re.match(p)
        if m:
            ranges.extend(range(int(m.group(1)), int(m.group(2))+1))
        else:
            ranges.append(int(p))
    return ranges

#----------------------------------------------------------------------------

def parse_vec2(s: Union[str, Tuple[float, float]]) -> Tuple[float, float]:
    '''Parse a floating point 2-vector of syntax 'a,b'.

    Example:
        '0,1' returns (0,1)
    '''
    if isinstance(s, tuple): return s
    parts = s.split(',')
    if len(parts) == 2:
        return (float(parts[0]), float(parts[1]))
    raise ValueError(f'cannot parse 2-vector {s}')

#----------------------------------------------------------------------------

def make_transform(translate: Tuple[float,float], angle: float):
    m = np.eye(3)
    s = np.sin(angle/360.0*np.pi*2)
    c = np.cos(angle/360.0*np.pi*2)
    m[0][0] = c
    m[0][1] = s
    m[0][2] = translate[0]
    m[1][0] = -s
    m[1][1] = c
    m[1][2] = translate[1]
    return m

#----------------------------------------------------------------------------

@click.command()
@click.option('--network', 'network_pkl', help='Network pickle filename', required=True)
@click.option('--seeds', type=parse_range, help='List of random seeds (e.g., \'0,1,4-6\')', required=True)
@click.option('--batch-sz', type=int, help='Batch size per sample', default=1)
@click.option('--trunc', 'truncation_psi', type=float, help='Truncation psi', default=1, show_default=True)
@click.option('--centroids-path', type=str, help='Pass path to precomputed centroids to enable multimodal truncation')
@click.option('--class', 'class_idx', type=int, help='Class label (unconditional if not specified)')
@click.option('--noise-mode', help='Noise mode', type=click.Choice(['const', 'random', 'none']), default='const', show_default=True)
@click.option('--translate', help='Translate XY-coordinate (e.g. \'0.3,1\')', type=parse_vec2, default='0,0', show_default=True, metavar='VEC2')
@click.option('--rotate', help='Rotation angle in degrees', type=float, default=0, show_default=True, metavar='ANGLE')
@click.option('--outdir', help='Where to save the output images', type=str, required=True, metavar='DIR')
def generate_images(
    network_pkl: str,
    seeds: List[int],
    batch_sz: int,
    truncation_psi: float,
    centroids_path: str,
    noise_mode: str,
    outdir: str,
    translate: Tuple[float,float],
    rotate: float,
    class_idx: Optional[int]
):
    print('Loading networks from "%s"...' % network_pkl)
    device = torch.device('cuda')
    with dnnlib.util.open_url(network_pkl) as f:
        G = legacy.load_network_pkl(f)['G_ema']
        G = G.eval().requires_grad_(False).to(device)

    os.makedirs(outdir, exist_ok=True)

    # Generate images.
    for seed_idx, seed in enumerate(seeds):
        print('Generating image for seed %d (%d/%d) ...' % (seed, seed_idx, len(seeds)))

        # Construct an inverse rotation/translation matrix and pass to the generator.  The
        # generator expects this matrix as an inverse to avoid potentially failing numerical
        # operations in the network.
        if hasattr(G.synthesis, 'input'):
            m = make_transform(translate, rotate)
            m = np.linalg.inv(m)
            G.synthesis.input.transform.copy_(torch.from_numpy(m))

        # w = gen_utils.get_w_from_seed(G, batch_sz, device, truncation_psi, seed=seed,
        #                               centroids_path=centroids_path, class_idx=class_idx)
        # w_avg = G.mapping.w_avg.unsqueeze(0)
        z = np.random.RandomState(seed).randn(batch_sz, G.z_dim)
        z = torch.from_numpy(z).to(device)
        import types
        funcType = types.MethodType
        def new_forward(self, z, truncation_psi=1, truncation_cutoff=None, update_emas=False):
            misc.assert_shape(z, [None, self.z_dim])
            if truncation_cutoff is None:
                truncation_cutoff = self.num_ws

            # Embed, normalize, and concatenate inputs.
            x = z.to(torch.float32)
            x = x * (x.square().mean(1, keepdim=True) + 1e-8).rsqrt()

            # Execute layers.
            for idx in range(self.num_layers):
                x = getattr(self, f'fc{idx}')(x)

            # Update moving average of W.
            if update_emas:
                self.w_avg.copy_(x.detach().mean(dim=0).lerp(self.w_avg, self.w_avg_beta))

            # Broadcast and apply truncation.
            x = x.unsqueeze(1).repeat([1, self.num_ws, 1])
            if truncation_psi != 1:
                x[:, :truncation_cutoff] = self.w_avg.lerp(x[:, :truncation_cutoff], truncation_psi)
            return x

        G.mapping.forward = funcType(new_forward, G.mapping)
        # w = G.mapping(z)

        # w_avg = w_avg.unsqueeze(1).repeat(1, G.mapping.num_ws, 1)
        # w = w_avg + (w - w_avg) * truncation_psi
        # img = G.synthesis(w, noise_mode=noise_mode)

        def make_img(self, z):
            w_avg = self.mapping.w_avg.unsqueeze(0)
            w = self.mapping(z)
            w_avg = w_avg.unsqueeze(1).repeat(1, self.mapping.num_ws, 1)
            w = w_avg + (w - w_avg) * truncation_psi
            img = self.synthesis(w, noise_mode=noise_mode)
            return img
        G.forward = funcType(make_img, G)
        # img = gen_utils.w_to_img(G, w, to_np=True)
        from thop import profile, clever_format
        # torch.save(G.state_dict(), 'ffhq256_xl_g.pt')
        # print(G)
        # kk
        macs, params = profile(G, inputs=(z,))
        macs_readable, params_readable = clever_format([macs, params], "%.3f")
        print(f"Formatted MACs: {macs_readable}, Formatted Parameters: {params_readable}")
        from torchinfo import summary
        summary(G, input_size=z.shape)

        from torchprofile import profile_macs
        macs = profile_macs(G, (z, ))
        print(macs / 1e9)
        kk
        # labels = None
        # z = np.random.RandomState(None).randn(batch_sz, G.z_dim)
        # z = torch.from_numpy(z) #.to(opts.device)
        # G = G.to(torch.device('cpu'))
        # onnx_program = torch.onnx.export(
        #         G, (z, labels), dynamo=True)
        # onnx_program.save('sgxl_dynamo_ffhq.onnx')
        # kk
        PIL.Image.fromarray(gen_utils.create_image_grid(img), 'RGB').save(f'{outdir}/seed{seed:04d}.png')


#----------------------------------------------------------------------------

if __name__ == "__main__":
    generate_images() # pylint: disable=no-value-for-parameter

#----------------------------------------------------------------------------
