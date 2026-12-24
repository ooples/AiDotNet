"""Name- and offset-indexed CPU fixtures identical to PilotWeights.Values."""

import numpy as np
import torch


def values(seed, name, shape, scale=1.0 / 1048576):
    key = seed
    for char in name:
        key = (key * 31 + ord(char)) & 0xFFFFFFFF
    word = np.arange(np.prod(shape), dtype=np.uint32) + np.uint32(key)
    word *= np.uint32(0x9E3779B9)
    word = (word ^ (word >> 16)) * np.uint32(0x85EBCA6B)
    # Use doubles until the final cast, as in the C# checkpoint reader.
    data = ((word >> 16).astype(np.float64) - 32768) * scale
    return torch.from_numpy(data.astype(np.float32).reshape(shape))
