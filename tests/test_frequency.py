"""CPU regression for frequency analysis. Run from this project's root."""

import logging
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Config
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from worker import WORKER
from models import resnet
from utils import misc, ops, sample


def reference(batch):
    pixels = ((batch.numpy() + 1) * 127.5).astype(np.uint8)
    luminance = np.einsum("nchw,c->nhw", pixels, [0.2989, 0.587, 0.114])
    residual = luminance - ndimage.median_filter(luminance, (1, 4, 4))
    freq = np.fft.fftshift(np.fft.fft2(residual), axes=(-2, -1))
    return (20 * np.log(np.abs(freq))).mean(0)


class TestFrequency(unittest.TestCase):
    def check_loader(self, count, mode="basic", batch_size=4):
        torch.manual_seed(13)
        np.random.seed(13)
        model = Config(
            info_type="N/A", g_info_injection="N/A", z_dim=16, z_prior="gaussian"
        )
        modules = Config(
            g_bn=ops.batchnorm_2d,
            g_act_fn=nn.ReLU(),
            g_conv2d=ops.conv2d,
            g_linear=ops.linear,
            d_bn=ops.batchnorm_2d,
            d_act_fn=nn.ReLU(),
            d_conv2d=ops.conv2d,
            d_linear=ops.linear,
        )
        generator = resnet.Generator(
            16, 0, 32, 4, False, [], "W/O", 10, "ortho", 1, False, modules, model
        )
        discriminator = resnet.Discriminator(
            32,
            4,
            False,
            False,
            [],
            "W/O",
            "W/O",
            0,
            False,
            10,
            "ortho",
            1,
            False,
            modules,
            model,
        )
        real = torch.rand(count, 3, 32, 32) * 2 - 1
        loader = DataLoader(
            TensorDataset(real, torch.zeros(count)),
            batch_size=batch_size,
            drop_last=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            run = Config(
                langevin_sampling=mode == "langevin",
                langevin_rate=0.02,
                langevin_noise_std=0.01,
                langevin_decay=0,
                langevin_decay_steps=0,
                langevin_steps=2,
                truncation_factor=0.8 if mode == "trunc" else -1,
                ref_dataset="trial",
                save_dir=directory,
            )
            loss = Config(
                apply_lo=mode == "lo",
                lo_steps4eval=2,
                lo_rate=1.0,
                lo_alpha=0.1,
                lo_beta=0.1,
            )
            worker = WORKER.__new__(WORKER)
            worker.__dict__.update(
                Gen=generator,
                Dis=discriminator,
                Gen_ema=None,
                gen_ctlr=Config(
                    standing_statistics=False,
                    prepare_generator=lambda: (generator, None, None),
                ),
                global_rank=0,
                local_rank="cpu",
                is_stylegan=False,
                RUN=run,
                DATA=Config(num_classes=10),
                MODEL=model,
                LOSS=loss,
                OPTIMIZATION=Config(batch_size=batch_size),
                logger=logging.getLogger("test"),
                run_name="test",
            )
            generated = []
            generate = sample.generate_images

            def capture(**kwargs):
                result = generate(**kwargs)
                generated.append(result[0].detach().clone())
                return result

            with (
                patch.object(sample, "generate_images", side_effect=capture),
                patch.object(
                    misc, "plot_spectrum_image", wraps=misc.plot_spectrum_image
                ) as plot,
            ):
                worker.run_frequency_analysis(loader)
                plt.close("all")
            self.assertEqual([len(x) for x in generated], [len(x) for x, _ in loader])
            self.assertTrue(generator.training and discriminator.training)
            plot.assert_called_once()
            values = plot.call_args.kwargs
            for key, batch in (
                ("real_spectrum", real),
                ("fake_spectrum", torch.cat(generated)),
            ):
                np.testing.assert_allclose(
                    values[key], reference(batch), atol=1e-8, rtol=1e-9
                )
            with Image.open(
                Path(directory) / "figures" / "test" / "dfft_spectrum.png"
            ) as image:
                image.verify()

    def test_partial(self):
        self.check_loader(5)

    def test_single(self):
        self.check_loader(1)

    def test_complete(self):
        self.check_loader(8)

    def test_truncated(self):
        self.check_loader(5, "trunc")

    def test_latent(self):
        self.check_loader(5, "lo")

    def test_langevin(self):
        self.check_loader(5, "langevin")

    def test_empty(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.check_loader(0)

    def test_prefix(self):
        self.check_loader(17)

    def test_unit_batch(self):
        self.check_loader(3, batch_size=1)
