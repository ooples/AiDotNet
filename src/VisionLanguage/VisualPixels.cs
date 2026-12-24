using AiDotNet.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.VisionLanguage;

/// <summary>
/// The steps of Hugging Face's image processors, which work on 8-bit images: values stay whole numbers from 0 to 255 until
/// they are normalized.
/// </summary>
internal static class VisualPixels<T>
{
    /// <summary>An image or images <c>[N, 3, H, W]</c> with values from 0 to 1, as whole numbers from 0 to 255.</summary>
    public static Tensor<T> Bytes(IEngine engine, Tensor<T> image) => Whole(engine, engine.TensorMultiplyScalar(image, Number(255)));

    /// <summary>PIL's bicubic resize of 8-bit images <c>[N, 3, H, W]</c>, one axis after the other, each to whole numbers
    /// with PIL's fixed-point weights. Like Pillow 13, it goes down first when that removes more than twice as many rows as
    /// columns, and across first otherwise.</summary>
    public static Tensor<T> Resize(Tensor<T> bytes, int height, int width)
    {
        int images = bytes.Shape[0] * bytes.Shape[1], oldHeight = bytes.Shape[2], oldWidth = bytes.Shape[3];
        if (height == oldHeight && width == oldWidth) return bytes;
        var pixels = bytes.Cast<double>().ToArray();
        bool downFirst = oldHeight > height && oldHeight - height > 2 * (oldWidth - width);
        if (downFirst) pixels = Along(pixels, images, oldHeight, oldWidth, height);
        if (width != oldWidth) pixels = Along(pixels, images * (downFirst ? height : oldHeight), oldWidth, 1, width);
        if (!downFirst && height != oldHeight) pixels = Along(pixels, images, oldHeight, width, height);
        return new Tensor<double>(pixels, new[] { bytes.Shape[0], bytes.Shape[1], height, width }).Cast<T>();
    }

    // Resizes the middle axis of [outer, from, inner].
    private static double[] Along(double[] pixels, int outer, int from, int inner, int to)
    {
        var result = new double[outer * to * inner];
        for (int i = 0; i < to; i++)
        {
            var (first, weights) = Weights(i, from, to);
            for (int o = 0; o < outer; o++)
                for (int k = 0; k < inner; k++)
                {
                    double sum = 0.5;
                    for (int j = 0; j < weights.Length; j++) sum += weights[j] * pixels[((o * from + first + j) * inner) + k];
                    result[((o * to + i) * inner) + k] = Math.Min(255, Math.Max(0, Math.Floor(sum)));
                }
        }
        return result;
    }

    // The weights of the pixels that make up pixel i, in steps of 2^-22 as PIL stores them. Sums of them are exact in double.
    private static (int First, double[] Weights) Weights(int i, int from, int to)
    {
        const double Step = 1 << 22;
        double scale = (double)from / to, reach = Math.Max(scale, 1), support = 2 * reach, center = (i + 0.5) * scale;
        int first = Math.Max((int)(center - support + 0.5), 0), end = Math.Min((int)(center + support + 0.5), from);
        var weights = new double[end - first];
        double total = 0;
        for (int j = 0; j < weights.Length; j++) total += weights[j] = Cubic((j + first - center + 0.5) * (1 / reach));
        double inverse = 1 / total;
        for (int j = 0; j < weights.Length; j++)
            weights[j] = Math.Round(weights[j] * inverse * Step, MidpointRounding.AwayFromZero) / Step;
        return (first, weights);
    }

    // The bicubic kernel with a = -0.5.
    private static double Cubic(double x)
    {
        x = Math.Abs(x);
        return x < 1 ? ((1.5 * x - 2.5) * x * x) + 1 : x < 2 ? ((((x - 5) * x + 8) * x) - 4) * -0.5 : 0;
    }

    /// <summary>Images <c>[N, 3, H, W]</c> with values from 0 to 1, resized as PIL resizes the 8-bit images.</summary>
    public static Tensor<T> ResizeScaled(IEngine engine, Tensor<T> images, int height, int width) =>
        engine.TensorMultiplyScalar(Resize(Bytes(engine, images), height, width), Number(1.0 / 255));

    /// <summary>The 8-bit images scaled to 0 to 1, less the mean, over the deviation of each channel.</summary>
    public static Tensor<T> Normalize(IEngine engine, Tensor<T> bytes, double[] mean, double[] deviation)
    {
        Tensor<T> Channels(double[] values) => engine.TensorBroadcastTo(
            new Tensor<double>(values, new[] { 1, values.Length, 1, 1 }).Cast<T>(), bytes.Shape.ToArray());
        return engine.TensorDivide(
            engine.TensorSubtract(engine.TensorMultiplyScalar(bytes, Number(1.0 / 255)), Channels(mean)), Channels(deviation));
    }

    private static Tensor<T> Whole(IEngine engine, Tensor<T> pixels) => engine.TensorClamp(engine.TensorRound(pixels), Number(0), Number(255));

    private static T Number(double value) => MathHelper.GetNumericOperations<T>().FromDouble(value);
}
