from typing import Callable, Literal

import cv2
import numpy as np
import torch
from scipy.ndimage import shift
from skimage import filters, util
from skimage.transform import downscale_local_mean
from sr_base.core.training import GenericImgToImgTask
from sr_base.core.transforms.array import subsample
from sr_base.core.utils.array import get_image_num_channels, get_image_size
from sr_base.core.utils.common import np_img_to_tensor_img, tensor_img_to_np_img
from sr_base.core.utils.misc import fetch

from data_loaders.proba_v import RegisterHrsToLr
from external.bsrgan.utils_blindsr import degradation_bsrgan, degradation_bsrgan_plus
from models import CVAEUNet, UNet
from training.train_diffusion import (
    ConditionalLatentDifffusion,
    ConditionalLatentDiffusionTask,
)
from training.train_simulator import CVAETask


class DeepSimulator:
    def __init__(
        self,
        kind: Literal["unet", "cvae_unet", "diffusion"],
        ckpt_uri: str,
        *,
        num_lrs: int = 9,
        generate: bool = True,
        leading_img: bool = False,
        leading_img_real: bool = False,
        device: str = "cpu",
        **kwargs,
    ):
        self.num_lrs = num_lrs
        self.generate = generate
        self.leading_img = leading_img
        self.leading_img_real = leading_img_real
        self._device = device
        self._registrator = RegisterHrsToLr()

        if kind == "diffusion":
            self._model = ConditionalLatentDifffusion(**kwargs)
            self._model.load_state_dict(
                ConditionalLatentDiffusionTask.load_model_state_dict(fetch(ckpt_uri), map_location="cpu", weights_only=False),
                strict=False,
            )
        elif kind == "cvae_unet":
            self._model = CVAEUNet(**kwargs)
            self._model.load_state_dict(
                CVAETask.load_model_state_dict(fetch(ckpt_uri), map_location="cpu", weights_only=False),
                strict=False,
            )
        elif kind == "unet":
            self._model = UNet(**kwargs)
            self._model.load_state_dict(
                GenericImgToImgTask.load_model_state_dict(fetch(ckpt_uri), map_location="cpu", weights_only=False),
                strict=False,
            )

        self._model = self._model.to(device)
        self._model.eval()

    @property
    def model(self):
        return self._model

    def __call__(self, hr: np.ndarray, lrs: np.ndarray | None = None) -> np.ndarray:
        if lrs is not None and lrs.ndim == 3:
            lrs = np.expand_dims(lrs, axis=0)

        with torch.no_grad():
            # From prior
            if self.generate:
                hrs = np.stack([hr] * self.num_lrs, axis=0)
                hrs_tensor = torch.stack([np_img_to_tensor_img(hr) for hr in hrs], dim=0).to(self._device)

                out = self._model(hrs_tensor)
                lr_sim = out if isinstance(out, torch.Tensor) else out["y"]

                if self.leading_img:
                    # Downscale local mean wants single image, no channel for grayscale
                    hr_condition = hrs[0, ..., 0]
                    lr_condition = downscale_local_mean(hr_condition, 3)
                    lr_condition = np_img_to_tensor_img(lr_condition).unsqueeze(0).to(self._device)
                    lr_sim_leading = self._model(hrs_tensor[:1], lr_condition)["y"]
                    lr_sim[0] = lr_sim_leading[0]

            # From posterior
            else:
                assert lrs is not None, "lrs must be provided when generate=False"
                lrs_tensor = torch.stack([np_img_to_tensor_img(lr) for lr in lrs], dim=0).to(self._device)

                hrs = self._registrator(lrs, hr)
                hrs_tensor = torch.stack([np_img_to_tensor_img(hr) for hr in hrs], dim=0).to(self._device)

                lr_sim = self._model(hrs_tensor, lrs_tensor)["y"]

            out = np.stack([tensor_img_to_np_img(img) for img in lr_sim], axis=0)
            if self.leading_img_real:
                out[0] = lrs[0]

            return out

    @property
    def device(self) -> str:
        return self._device

    @device.setter
    def device(self, device: str):
        self._device = device
        self._model = self._model.to(device)


class SimpleSimulator:
    def __init__(
        self,
        ratio: int = 3,
        num_lrs: int = 9,
        noise_std: float | None = 0.001,
        gaussian_blur_sigma: float | None = 1.0,
        wholepixel: bool = False,
        leading_img: bool = False,
        donwsizing_method: Literal["subsample", "interarea"] | Callable[[np.ndarray], np.ndarray] = "subsample",
    ):
        self._ratio = ratio
        self._num_lrs = num_lrs
        self._noise_std = noise_std
        self._gaussian_blur_sigma = gaussian_blur_sigma
        self._wholepixel = wholepixel
        self._leading_img = leading_img
        self._downsizing_method = donwsizing_method

    def __call__(self, hr: np.ndarray, lrs: np.ndarray | None = None) -> np.ndarray:
        lr_imgs = []
        for i in range(self._num_lrs):
            if self._leading_img and i == 0:
                lr_imgs.append(self.simulate_lr(hr, force_shifts=(0, 0)))
            else:
                lr_imgs.append(self.simulate_lr(hr))
        return np.stack(lr_imgs, axis=0)

    def simulate_lr(self, hr: np.ndarray, force_shifts: tuple[int, int] | None = None) -> np.ndarray:
        # Distortions
        distorted = hr.copy()
        if self._gaussian_blur_sigma is not None:
            distorted = filters.gaussian(distorted, self._gaussian_blur_sigma, preserve_range=True)
        if self._noise_std is not None:
            distorted = util.random_noise(distorted, mode="gaussian", var=self._noise_std**2).astype(hr.dtype)

        if force_shifts is None:
            shift_x = np.random.uniform(-self._ratio // 2, self._ratio // 2)
            shift_y = np.random.uniform(-self._ratio // 2, self._ratio // 2)
            if self._wholepixel:
                shift_x, shift_y = round(shift_x), round(shift_y)
        else:
            shift_x, shift_y = force_shifts

        distorted = shift(distorted, (shift_x, shift_y, 0), cval=0.0)

        # Downsample
        if self._downsizing_method == "subsample":
            lr_img = subsample(distorted, self._ratio)
        elif self._downsizing_method == "interarea":
            distorted = cv2.resize(
                distorted, (distorted.shape[1] // self._ratio, distorted.shape[0] // self._ratio), interpolation=cv2.INTER_AREA
            )
            # OpenCV removes the channel dimension when resizing a single-channel image, so we need to add it back.
            if get_image_num_channels(distorted) == 1:
                lr_img = np.expand_dims(lr_img, axis=-1)
        else:
            lr_img = self._downsizing_method(distorted)

        return lr_img.astype(hr.dtype)


class BsrganSimulator:
    def __init__(self, leading_img: bool = False, leading_img_real: bool = False):
        self.leading_img = leading_img
        self.leading_img_real = leading_img_real

    def __call__(self, hr: np.ndarray, lrs: np.ndarray | None = None) -> np.ndarray:
        lr_imgs = []
        lr_size = get_image_size(hr)[0] // 3
        hr = np.repeat(hr, 3, axis=-1) if get_image_num_channels(hr) == 1 else hr

        for i in range(9):
            lr_img, _ = degradation_bsrgan(hr, sf=3, lq_patchsize=lr_size)
            lr_imgs.append(lr_img[..., :1])

        if self.leading_img:
            lr_imgs[0] = downscale_local_mean(hr[..., 0:1], 3)

        if self.leading_img_real:
            if lrs is None:
                raise ValueError("lrs must be provided when leading_img_real=True")
            lr_imgs[0] = lrs if lrs.ndim == 3 else lrs[0]

        return np.stack(lr_imgs, axis=0)


class BsrganPlusSrganSimulator:
    def __init__(self, leading_img: bool = False, leading_img_real: bool = False):
        self.leading_img = leading_img
        self.leading_img_real = leading_img_real

    def __call__(self, hr: np.ndarray, lrs: np.ndarray | None = None) -> np.ndarray:
        lr_imgs = []
        lr_size = get_image_size(hr)[0] // 3
        hr = np.repeat(hr, 3, axis=-1) if get_image_num_channels(hr) == 1 else hr

        for i in range(9):
            lr_img, _ = degradation_bsrgan_plus(hr, sf=3, lq_patchsize=lr_size)
            lr_imgs.append(lr_img[..., :1])

        if self.leading_img:
            lr_imgs[0] = downscale_local_mean(hr[..., 0:1], 3)

        if self.leading_img_real:
            if lrs is None:
                raise ValueError("lrs must be provided when leading_img_real=True")
            lr_imgs[0] = lrs if lrs.ndim == 3 else lrs[0]

        return np.stack(lr_imgs, axis=0)


def make_simulator(
    kind: Literal[
        "simple_subpixel",
        "simple_wholepixel",
        "unet",
        "cvae_unet",
        "diffusion",
        "bsrgan_simulator",
        "bsrgan_plus_srgan_simulator",
        "deep_downsizing",  # MIDAS-like
    ],
    ckpt_uri: str | None = None,
    **kwargs,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    if kind == "simple_subpixel":
        return SimpleSimulator(
            wholepixel=False,
            leading_img=kwargs.get("leading_img", False),
            simulator_leading_real=kwargs.get("leading_img_real", False),
        )
    elif kind == "simple_wholepixel":
        return SimpleSimulator(
            wholepixel=True,
            leading_img=kwargs.get("leading_img", False),
            simulator_leading_real=kwargs.get("leading_img_real", False),
        )
    elif kind == "bsrgan_simulator":
        return BsrganSimulator(
            leading_img=kwargs.get("leading_img", False),
            leading_img_real=kwargs.get("leading_img_real", False),
        )
    elif kind == "bsrgan_plus_srgan_simulator":
        return BsrganPlusSrganSimulator(
            leading_img=kwargs.get("leading_img", False),
            leading_img_real=kwargs.get("leading_img_real", False),
        )
    elif kind == "deep_downsizing":
        leading_img = kwargs.pop("leading_img", False)
        return SimpleSimulator(
            wholepixel=False,
            leading_img=leading_img,
            gaussian_blur_sigma=None,
            donwsizing_method=DeepSimulator("unet", ckpt_uri, num_lrs=1, **kwargs),
        )
    elif kind in {"unet", "cvae_unet", "diffusion"}:
        return DeepSimulator(kind, ckpt_uri, **kwargs)

    raise ValueError(f"Unknown simulator kind: {kind}")
