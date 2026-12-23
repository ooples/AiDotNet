using System;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video;
using AiDotNet.Video.Motion;
using AiDotNet.Video.Options;
using Xunit;

namespace AiDotNet.Tests.Video;

/// <summary>
/// Shared harness for the optical-flow paper tests: optical-flow models whose correspondence stage follows their published code, checked end to end against a
/// float64 PyTorch 2.16 transcription of that code with the same weights. Every layer k gets
/// <c>p[i] = 0.1 sin(0.37 i + 1.3 k + 0.2)</c> in AiDotNet's flat layout (conv [out, in, kh, kw] then bias, dense
/// [in, out] then bias, LayerNorm gamma then beta); the frames are closed-form. Each model also has to see beyond a
/// local neighborhood: editing one corner of the second frame must move the flow in the middle of the image.
/// </summary>
internal static class OpticalFlowReferenceFixture
{
    internal const int Channels = 3;

    internal static NeuralNetworkArchitecture<double> Architecture(int height, int width) => new(
        InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
        inputHeight: height, inputWidth: width, inputDepth: 2 * Channels, outputSize: 2);

    internal static (Tensor<double> Frame0, Tensor<double> Frame1) Frames(int height, int width)
    {
        var f0 = new Tensor<double>([Channels, height, width]);
        var f1 = new Tensor<double>([Channels, height, width]);
        for (int c = 0; c < Channels; c++)
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                {
                    f0[c, y, x] = Math.Sin(0.3 * c + 0.2 * y - 0.15 * x) + 0.5 * Math.Cos(0.11 * x * y + c);
                    int xs = x - 3, ys = y - 1;
                    f1[c, y, x] = Math.Sin(0.3 * c + 0.2 * ys - 0.15 * xs) + 0.5 * Math.Cos(0.11 * xs * ys + c);
                }
        return (f0, f1);
    }

    internal static void SetReferenceWeights(OpticalFlowBase<double> model, int height, int width)
    {
        // Inference mode: BatchNorm reads its (fresh) running statistics, as the reference's eval mode does.
        model.SetTrainingMode(false);
        // The first forward sizes every lazy layer from what it is fed.
        var (f0, f1) = Frames(height, width);
        _ = model.EstimateFlow(f0, f1);
        for (int k = 0; k < model.Layers.Count; k++)
            SetLayerWeights(model.Layers[k], k);
    }

    internal static void SetLayerWeights(ILayer<double> layer, int k)
    {
        var p = new double[layer.ParameterCount];
        // BatchNorm's flat vector also carries its running mean and variance after gamma and beta; those keep
        // their fresh values (0 and 1), as in the reference's freshly built eval-mode BatchNorm.
        int filled = layer is BatchNormalizationLayer<double> ? p.Length / 2 : p.Length;
        for (int i = 0; i < filled; i++) p[i] = 0.1 * Math.Sin(0.37 * i + 1.3 * k + 0.2);
        for (int i = filled + (p.Length - filled) / 2; i < p.Length; i++) p[i] = 1.0;
        layer.SetParameters(new Vector<double>(p));
    }

    // Keep the PyTorch decoder regression inputs fixed while testing the published image encoders
    // independently. The original fixture builds each of the two maps with five fixed filters.
    internal static Tensor<double> ReferenceDecoderFlow(OpticalFlowBase<double> model, int encoderLayers,
        Func<Tensor<double>, Tensor<double>, Tensor<double>> decode)
    {
        model.SetTrainingMode(false);
        var (f0, f1) = Frames(128, 128);
        var features = FixedMap(new Tensor<double>([2, 3, 128, 128],
            new Vector<double>(f0.ToArray().Concat(f1.ToArray()).ToArray())), 0);
        var context = FixedMap(new Tensor<double>([1, 3, 128, 128], f0.ToVector()), 5);
        _ = decode(features, context);
        for (int k = encoderLayers; k < model.Layers.Count; k++)
            SetLayerWeights(model.Layers[k], k - encoderLayers + 10);
        return new Tensor<double>([2, 128, 128], decode(features, context).ToVector());
    }

    private static Tensor<double> FixedMap(Tensor<double> x, int index)
    {
        foreach (var (width, kernel, stride) in new[] { (64, 7, 2), (64, 3, 1), (96, 3, 2), (128, 3, 2), (16, 1, 1) })
        {
            IActivationFunction<double> activation = kernel == 1 ? new IdentityActivation<double>() : new ReLUActivation<double>();
            var filter = new ConvolutionalLayer<double>(width, kernel, stride, kernel / 2, activation);
            _ = filter.Forward(x);
            SetLayerWeights(filter, index++);
            x = filter.Forward(x);
        }
        return x;
    }

    internal static void AssertFlow(Tensor<double> flow, int height, int width, double sum, double sumSq,
        params (int C, int Y, int X, double V)[] points)
    {
        Assert.Equal(new[] { 2, height, width }, flow.Shape.ToArray());
        double s = 0, sq = 0;
        for (int i = 0; i < flow.Length; i++)
        {
            double v = flow.Data.Span[i];
            s += v;
            sq += v * v;
        }
        Assert.Equal(sum, s, 1e-9 * Math.Max(1, Math.Abs(sum)));
        Assert.Equal(sumSq, sq, 1e-9 * Math.Max(1, sumSq));
        foreach (var (c, y, x, v) in points)
            Assert.Equal(v, flow[c, y, x], 1e-10);
    }

    /// <summary>The model at its own initialization: a 4x4 corner edit of frame 2 must move the flow at (16, 16) of a
    /// 32x32 pair, 12 or more pixels away, which a stack of local convolutions cannot reach (its change is exactly 0).</summary>
    internal static void AssertSeesBeyondNeighborhood(OpticalFlowBase<double> model, double minimum = 1e-6)
    {
        model.SetTrainingMode(false);
        var (f0, f1) = Frames(32, 32);
        var flow = model.EstimateFlow(f0, f1);
        var edited = f1.Clone();
        for (int c = 0; c < Channels; c++)
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++)
                    edited[c, y, x] += 1.0;
        var moved = model.EstimateFlow(f0, edited);
        double change = Math.Max(Math.Abs(moved[0, 16, 16] - flow[0, 16, 16]), Math.Abs(moved[1, 16, 16] - flow[1, 16, 16]));
        Assert.True(change > minimum, $"{model.GetType().Name}: a corner edit of frame 2 moved the center flow by {change}");
    }
}
