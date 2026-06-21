"""Operations CNN manuelles pour la Partie 2.

Les fonctions ci-dessous manipulent des tenseurs 2D simples afin de montrer
les calculs de base d'une couche convolutionnelle et des couches de pooling.
"""

from __future__ import annotations

from typing import Tuple

import torch


def compute_conv2d_output_size(
    input_size: int,
    kernel_size: int,
    padding: int = 0,
    stride: int = 1,
) -> int:
    """Calcule la taille de sortie d'une convolution 2D carree."""
    return ((input_size + 2 * padding - kernel_size) // stride) + 1


def compute_pool2d_output_size(
    input_size: int,
    kernel_size: int,
    padding: int = 0,
    stride: int | None = None,
) -> int:
    """Calcule la taille de sortie d'un pooling 2D carre."""
    if stride is None:
        stride = kernel_size
    return ((input_size + 2 * padding - kernel_size) // stride) + 1


def _pad_2d(matrix: torch.Tensor, padding: int) -> torch.Tensor:
    if matrix.dim() != 2:
        raise ValueError("Cette implementation attend un tenseur 2D.")
    if padding <= 0:
        return matrix
    padded = torch.zeros(
        matrix.shape[0] + 2 * padding,
        matrix.shape[1] + 2 * padding,
        dtype=matrix.dtype,
        device=matrix.device,
    )
    padded[padding:-padding, padding:-padding] = matrix
    return padded


def cross_correlation_2d(
    image: torch.Tensor,
    kernel: torch.Tensor,
    padding: int = 0,
    stride: int = 1,
) -> torch.Tensor:
    """Calcule une correlation croisee 2D sans retourner le noyau."""
    if image.dim() != 2 or kernel.dim() != 2:
        raise ValueError("image et kernel doivent etre des tenseurs 2D.")
    if stride <= 0:
        raise ValueError("stride doit etre strictement positif.")

    image_padded = _pad_2d(image, padding)
    kernel_h, kernel_w = kernel.shape
    output_h = ((image_padded.shape[0] - kernel_h) // stride) + 1
    output_w = ((image_padded.shape[1] - kernel_w) // stride) + 1
    output = torch.zeros(output_h, output_w, dtype=image.dtype, device=image.device)

    for row in range(output_h):
        for col in range(output_w):
            row_start = row * stride
            col_start = col * stride
            window = image_padded[row_start : row_start + kernel_h, col_start : col_start + kernel_w]
            output[row, col] = torch.sum(window * kernel)

    return output


def max_pool2d(
    image: torch.Tensor,
    kernel_size: int | Tuple[int, int] = 2,
    stride: int | Tuple[int, int] | None = None,
) -> torch.Tensor:
    """Calcule un max pooling 2D manuel."""
    return _pool2d(image, kernel_size, stride, mode="max")


def average_pool2d(
    image: torch.Tensor,
    kernel_size: int | Tuple[int, int] = 2,
    stride: int | Tuple[int, int] | None = None,
) -> torch.Tensor:
    """Calcule un average pooling 2D manuel."""
    return _pool2d(image, kernel_size, stride, mode="avg")


def _as_pair(value: int | Tuple[int, int]) -> Tuple[int, int]:
    if isinstance(value, tuple):
        return value
    return value, value


def _pool2d(
    image: torch.Tensor,
    kernel_size: int | Tuple[int, int],
    stride: int | Tuple[int, int] | None,
    mode: str,
) -> torch.Tensor:
    if image.dim() != 2:
        raise ValueError("Cette implementation attend un tenseur 2D.")
    kernel_h, kernel_w = _as_pair(kernel_size)
    stride_h, stride_w = _as_pair(stride if stride is not None else kernel_size)
    output_h = ((image.shape[0] - kernel_h) // stride_h) + 1
    output_w = ((image.shape[1] - kernel_w) // stride_w) + 1
    output = torch.zeros(output_h, output_w, dtype=image.dtype, device=image.device)

    for row in range(output_h):
        for col in range(output_w):
            row_start = row * stride_h
            col_start = col * stride_w
            window = image[row_start : row_start + kernel_h, col_start : col_start + kernel_w]
            if mode == "max":
                output[row, col] = torch.max(window)
            elif mode == "avg":
                output[row, col] = torch.mean(window)
            else:
                raise ValueError(f"Mode de pooling inconnu : {mode}")

    return output
