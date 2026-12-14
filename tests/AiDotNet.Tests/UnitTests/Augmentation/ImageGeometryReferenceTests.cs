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
}
