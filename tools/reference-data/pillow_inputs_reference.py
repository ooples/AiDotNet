"""Reference inputs of models whose official code resizes 8-bit images with Pillow (bicubic).

Regenerate with Pillow 13.0.0 as pinned in requirements.txt.

- sam2: a frame resized to 32x32 and divided by 255, as SAM 2's video loader does (_load_img_as_tensor);
- clip: an image whose shorter side is resized to 28 and whose centre is cut out, as CLIPImageProcessor does for LISA and GLaMM.
Both are recorded as bytes, before the mean and the deviation are applied.
Default: verify; --write: regenerate tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/pillow_inputs_reference.json.
"""
import argparse
import json
import sys

import numpy
from PIL import Image

FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/pillow_inputs_reference.json"


def picture(height, width, noise):
    if noise:
        return numpy.random.default_rng(height).integers(0, 256, (height, width, 3), dtype=numpy.uint8)
    y, x = numpy.mgrid[0:height, 0:width]
    image = numpy.zeros((height, width, 3), numpy.uint8)
    image[(x // 7 + y // 5) % 2 == 0] = 255  # hard edges, where the kernel overshoots 0 and 255
    image[..., 1] = x * 255 // (width - 1)
    return image


def flat(image):
    return numpy.asarray(image).transpose(2, 0, 1).flatten().tolist()


def compute():
    cases = []
    for height, width, noise in [(20, 34, True), (20, 34, False), (50, 70, False), (70, 41, False)]:
        image = Image.fromarray(picture(height, width, noise))
        short = min(height, width)
        rows, columns = int(28 * height / short), int(28 * width / short)
        top, left = (rows - 28) // 2, (columns - 28) // 2
        clip = image.resize((columns, rows), Image.BICUBIC).crop((left, top, left + 28, top + 28))
        cases.append({"shape": [3, height, width], "pixels": flat(image), "clip": flat(clip),
                      "sam2": flat(image.resize((32, 32)))})
    return {"images": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    result = compute()
    if write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as file:
            json.dump(result, file)
            file.write("\n")
        return 0
    with open(FIXTURE, encoding="utf-8") as file:
        return 0 if json.load(file) == result else 1


if __name__ == "__main__":
    sys.exit(main())
