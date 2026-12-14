using AiDotNet.Augmentation;
using AiDotNet.Augmentation.Image;
using Xunit;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.Augmentation;

/// <summary>
/// Reference tests for the image augmentation geometry and pixel ops of issue #2892, against PyTorch
/// F.interpolate (bilinear, align_corners=False), np.rot90, the albumentations/torchvision box convention
/// for resize and pad, PIL ImageOps.posterize and PIL/torchvision solarize.
/// </summary>
public class ImageGeometryReferenceTests
{
    private static AugmentationContext<double> Ctx() => new AugmentationContext<double>(true, 1);

    private static ImageTensor<double> Image(int channels, int height, int width, System.Func<int, int, int, double> value)
    {
        var image = new ImageTensor<double>(height, width, channels, ChannelOrder.CHW);
        for (int c = 0; c < channels; c++)
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                    image.SetPixel(y, x, c, value(c, y, x));
        return image;
    }

    /// <summary>
    /// PyTorch's CPU upsample_bilinear2d with align_corners=False and no scale_factor: the source index
    /// (d + 0.5) * in / out - 0.5 is clamped at 0, the low tap is its floor and the high tap is the next
    /// pixel unless the low tap is already the last one.
    /// </summary>
    private static double[,,] TorchBilinear(ImageTensor<double> input, int outH, int outW)
    {
        int channels = input.Channels, inH = input.Height, inW = input.Width;
        var output = new double[channels, outH, outW];
        double scaleH = (double)inH / outH, scaleW = (double)inW / outW;
        for (int oy = 0; oy < outH; oy++)
        {
            double sy = System.Math.Max(0.0, (oy + 0.5) * scaleH - 0.5);
            int y0 = (int)sy;
            int y1 = y0 + (y0 < inH - 1 ? 1 : 0);
            double ly = sy - y0;
            for (int ox = 0; ox < outW; ox++)
            {
                double sx = System.Math.Max(0.0, (ox + 0.5) * scaleW - 0.5);
                int x0 = (int)sx;
                int x1 = x0 + (x0 < inW - 1 ? 1 : 0);
                double lx = sx - x0;
                for (int c = 0; c < channels; c++)
                {
                    output[c, oy, ox] =
                        (1 - ly) * ((1 - lx) * input.GetPixel(y0, x0, c) + lx * input.GetPixel(y0, x1, c)) +
                        ly * ((1 - lx) * input.GetPixel(y1, x0, c) + lx * input.GetPixel(y1, x1, c));
                }
            }
        }

        return output;
    }

    [Fact(Timeout = 60000)]
    public async Task Resize_Bilinear_MatchesTorchInterpolateAlignCornersFalse()
    {
        await Task.Yield();

        var img = Image(3, 4, 5, (c, y, x) => (c * 37 + y * 11 + x * 7 + y * x * 3) % 256);

        var up = new Resize<double>(8, 10, InterpolationMode.Bilinear).Apply(img, Ctx());

        // F.interpolate(img, size=(8, 10), mode="bilinear", align_corners=False)[0, 0, 0, :4]
        double[] expectedRow = { 0.00, 1.75, 5.25, 8.75 };
        for (int x = 0; x < expectedRow.Length; x++)
            Assert.Equal(expectedRow[x], up.GetPixel(0, x, 0), 10);

        // Whole tensor, upsampling (8x10, 7x9) and downsampling (2x3)
        foreach (var (h, w) in new[] { (8, 10), (7, 9), (2, 3) })
        {
            var actual = new Resize<double>(h, w, InterpolationMode.Bilinear).Apply(img, Ctx());
            var expected = TorchBilinear(img, h, w);
            Assert.Equal(h, actual.Height);
            Assert.Equal(w, actual.Width);
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                        Assert.True(System.Math.Abs(expected[c, y, x] - actual.GetPixel(y, x, c)) < 1e-9,
                            $"{h}x{w} [{c},{y},{x}]: expected {expected[c, y, x]}, got {actual.GetPixel(y, x, c)}");
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Rotation_MultiplesOf90_MatchNumpyRot90AndBoxes()
    {
        await Task.Yield();

        const int n = 5;
        var sq = Image(1, n, n, (c, y, x) => 1 + y * n + x);

        foreach (var border in new[] { BorderMode.Constant, BorderMode.Reflect })
        {
            // 180 degrees: np.rot90(sq, 2)[y, x] = sq[n-1-y, n-1-x] (a flip on both axes)
            var r180 = new Rotation<double>(180, 180, probability: 1.0, border).Apply(sq, Ctx());
            // 90 degrees (clockwise on screen, y down): np.rot90(sq, -1)[y, x] = sq[n-1-x, y]
            var r90 = new Rotation<double>(90, 90, probability: 1.0, border).Apply(sq, Ctx());
            for (int y = 0; y < n; y++)
            {
                for (int x = 0; x < n; x++)
                {
                    Assert.Equal(sq.GetPixel(n - 1 - y, n - 1 - x, 0), r180.GetPixel(y, x, 0), 9);
                    Assert.Equal(sq.GetPixel(n - 1 - x, y, 0), r90.GetPixel(y, x, 0), 9);
                }
            }
        }

        // The box around pixel (x=1, y=0) must land on the pixel that pixel's value moved to:
        // np.rot90(k=-1) sends sq[0, 1] to out[1, 4], i.e. the box [4, 1, 5, 2].
        var sample = new AugmentedSample<double, ImageTensor<double>>(sq)
        {
            BoundingBoxes = new List<BoundingBox<double>> { new BoundingBox<double>(1, 0, 2, 1) },
            Masks = new List<SegmentationMask<double>> { new SegmentationMask<double>(OnePixelMask(n, n, 0, 1)) }
        };
        var rotated = new Rotation<double>(90, 90, probability: 1.0, BorderMode.Constant).ApplyWithTargets(sample, Ctx());
        Assert.Equal(sq.GetPixel(0, 1, 0), rotated.Data.GetPixel(1, 4, 0), 9);
        AssertBox(rotated.BoundingBoxes![0], 4, 1, 5, 2);
        var mask = rotated.Masks![0].ToDense();
        Assert.Equal(1.0, mask[1, 4]);
        Assert.Equal(1.0, SumMask(mask));
    }

    private static double[,] OnePixelMask(int height, int width, int y, int x)
    {
        var mask = new double[height, width];
        mask[y, x] = 1.0;
        return mask;
    }

    private static double SumMask(double[,] mask)
    {
        double sum = 0;
        foreach (var v in mask)
            sum += v;
        return sum;
    }

    private static void AssertBox(BoundingBox<double> box, double x1, double y1, double x2, double y2)
    {
        var (bx1, by1, bx2, by2) = box.ToXYXY();
        Assert.True(
            System.Math.Abs(bx1 - x1) < 1e-9 && System.Math.Abs(by1 - y1) < 1e-9 &&
            System.Math.Abs(bx2 - x2) < 1e-9 && System.Math.Abs(by2 - y2) < 1e-9,
            $"expected [{x1},{y1},{x2},{y2}], got [{bx1},{by1},{bx2},{by2}]");
    }

    [Fact(Timeout = 60000)]
    public async Task ResizeAndPadTransforms_MoveBoxesKeypointsAndMasksWithTheImage()
    {
        await Task.Yield();

        // 3x10x20 image (H=10, W=20) with the box [2, 1, 6, 5]
        var img = Image(3, 10, 20, (c, y, x) => (c + y + x) % 7);
        AugmentedSample<double, ImageTensor<double>> Run(params IAugmentation<double, ImageTensor<double>>[] ops)
        {
            var sample = new AugmentedSample<double, ImageTensor<double>>(img)
            {
                BoundingBoxes = new List<BoundingBox<double>> { new BoundingBox<double>(2, 1, 6, 5) },
                Keypoints = new List<Keypoint<double>> { new Keypoint<double>(3, 2) },
                Masks = new List<SegmentationMask<double>> { new SegmentationMask<double>(OnePixelMask(10, 20, 1, 2)) }
            };
            return new Compose<double, ImageTensor<double>>(ops).ApplyWithTargets(sample, Ctx());
        }

        var resized = Run(new Resize<double>(20, 40));
        AssertBox(resized.BoundingBoxes![0], 4, 2, 12, 10);
        Assert.Equal(6.0, resized.Keypoints![0].X, 9);
        Assert.Equal(4.0, resized.Keypoints![0].Y, 9);
        var resizedMask = resized.Masks![0].ToDense();
        Assert.Equal(20, resizedMask.GetLength(0));
        Assert.Equal(40, resizedMask.GetLength(1));
        Assert.Equal(4.0, SumMask(resizedMask));
        Assert.Equal(1.0, resizedMask[2, 4]);
        Assert.Equal(1.0, resizedMask[3, 5]);

        AssertBox(Run(new Resize<double>(20, 40), new HorizontalFlip<double>(1.0)).BoundingBoxes![0], 28, 2, 36, 10);
        AssertBox(Run(new LongestMaxSize<double>(40)).BoundingBoxes![0], 4, 2, 12, 10);
        AssertBox(Run(new SmallestMaxSize<double>(20)).BoundingBoxes![0], 4, 2, 12, 10);

        // 10x20 to 40x40: scale 2 to 20x40, then 10 rows of padding on top
        var letterboxed = Run(new ResizeWithAspectRatio<double>(40));
        Assert.Equal(40, letterboxed.Data.Height);
        AssertBox(letterboxed.BoundingBoxes![0], 4, 12, 12, 20);

        // 10x20 to 20x20: 5 rows of padding on top
        var squared = Run(new PadToSquare<double>());
        Assert.Equal(20, squared.Data.Height);
        AssertBox(squared.BoundingBoxes![0], 2, 6, 6, 10);
        Assert.Equal(3.0, squared.Keypoints![0].X, 9);
        Assert.Equal(7.0, squared.Keypoints![0].Y, 9);
        var squaredMask = squared.Masks![0].ToDense();
        Assert.Equal(20, squaredMask.GetLength(0));
        Assert.Equal(1.0, squaredMask[6, 2]);
        Assert.Equal(1.0, SumMask(squaredMask));
    }

    [Fact(Timeout = 60000)]
    public async Task Posterize_MatchesPilBitMask()
    {
        await Task.Yield();

        // 1x1x256 ramp, pixel x = x; PIL ImageOps.posterize keeps x & ~(2^(8 - bits) - 1)
        var ramp = Image(1, 1, 256, (c, y, x) => x);
        var normalizedRamp = Image(1, 1, 256, (c, y, x) => x / 255.0);
        normalizedRamp.IsNormalized = true;

        foreach (var (bits, expectedMean, levels) in new[] { (1, 64.0, 2), (2, 96.0, 4), (4, 120.0, 16) })
        {
            int keep = ~((1 << (8 - bits)) - 1);
            var p = new Posterize<double>(bits, bits, probability: 1.0).Apply(ramp, Ctx());
            var pn = new Posterize<double>(bits, bits, probability: 1.0).Apply(normalizedRamp, Ctx());

            double sum = 0;
            var distinct = new HashSet<double>();
            for (int x = 0; x < 256; x++)
            {
                double v = p.GetPixel(0, x, 0);
                Assert.Equal(x & keep, v, 9);
                Assert.Equal((x & keep) / 255.0, pn.GetPixel(0, x, 0), 9);
                sum += v;
                distinct.Add(v);
            }

            Assert.Equal(expectedMean, sum / 256, 9);
            Assert.Equal(levels, distinct.Count);
            Assert.Equal(256 - (1 << (8 - bits)), System.Linq.Enumerable.Max(distinct), 9);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Solarize_InvertsAtOrAboveThreshold()
    {
        await Task.Yield();

        // PIL ImageOps.solarize / torchvision F.solarize invert x >= threshold
        var img = Image(1, 1, 3, (c, y, x) => 127 + x);
        var s = new Solarize<double>(128.0 / 255.0, 1.0).Apply(img, Ctx());

        Assert.Equal(127.0, s.GetPixel(0, 0, 0), 9); // 127 < 128: kept
        Assert.Equal(127.0, s.GetPixel(0, 1, 0), 9); // 128 >= 128: 255 - 128
        Assert.Equal(126.0, s.GetPixel(0, 2, 0), 9); // 129: 255 - 129
    }
}
