using AiDotNet.ComputerVision.Segmentation;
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

    /// <summary>PIL's bicubic resize of 8-bit images <c>[N, 3, H, W]</c>: across, then down, each to whole numbers.</summary>
    public static Tensor<T> Resize(IEngine engine, Tensor<T> bytes, int height, int width)
    {
        var across = width == bytes.Shape[3] ? bytes
            : Whole(engine, SpatialResampling.ResizeBicubicAntialias(engine, bytes, bytes.Shape[2], width));
        return height == bytes.Shape[2] ? across : Whole(engine, SpatialResampling.ResizeBicubicAntialias(engine, across, height, width));
    }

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
