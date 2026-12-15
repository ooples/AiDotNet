using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.Control;

/// <summary>
/// ControlNeXt's control module (Peng et al. 2024, "ControlNeXt: Powerful and Efficient Control for Image and Video
/// Generation"): a lightweight convolutional network that encodes the control image to the U-Net's base width on the
/// latent grid, whose output is cross-normalized to the U-Net's features and added to them at a single point.
/// </summary>
/// <remarks>
/// <para>
/// ControlNeXt replaces ControlNet's trainable encoder copy with a small convolutional module and injects its output
/// once, into the features after the U-Net's input convolution. Instead of zero convolutions it aligns the two
/// distributions with cross normalization: the control features are normalized with their own mean and standard
/// deviation and rescaled to the U-Net features' (per sample), <c>c' = (c - mean(c)) * std(x) / std(c) + mean(x)</c>,
/// and <c>x + scale * c'</c> continues through the U-Net. The module is not zero-initialized, so a fresh module already
/// changes the prediction; a scale of zero leaves it unchanged.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class ControlNeXtModule<T> : ControlLayerSet<T>
{
    /// <summary>The module's convolution widths and strides: three stride-2 stages bring the image to the latent grid.</summary>
    private static readonly (int Width, int Stride)[] Stages =
    {
        (32, 1), (64, 2), (128, 2), (256, 2), (256, 1),
    };

    private readonly UNetNoisePredictor<T> _unet;
    private readonly List<ConvolutionalLayer<T>> _layers;

    /// <summary>The number of control-image channels the module reads.</summary>
    internal int HintChannels { get; }

    /// <summary>Builds the module for <paramref name="unet"/>, ending at its base width.</summary>
    internal ControlNeXtModule(UNetNoisePredictor<T> unet, int hintChannels)
    {
        _unet = unet ?? throw new ArgumentNullException(nameof(unet));
        if (hintChannels <= 0) throw new ArgumentOutOfRangeException(nameof(hintChannels));
        HintChannels = hintChannels;

        _layers = new List<ConvolutionalLayer<T>>();
        int channels = hintChannels;
        foreach (var (width, stride) in Stages)
        {
            _layers.Add(ControlResiduals.Convolution<T>(channels, width, 3, stride, silu: true));
            channels = width;
        }
        _layers.Add(ControlResiduals.Convolution<T>(channels, unet.BaseChannels, 3, 1, silu: false));
    }

    /// <inheritdoc />
    protected override IEnumerable<ILayer<T>> Layers() => _layers;

    /// <summary>Encodes the control image to [batch, U-Net base width, latent height, latent width].</summary>
    internal Tensor<T> Encode(Tensor<T> controlImage)
    {
        if (controlImage is null) throw new ArgumentNullException(nameof(controlImage));
        if (controlImage.Shape.Length != 4 || controlImage.Shape[1] != HintChannels)
            throw new ArgumentException(
                $"The control image must be [batch, {HintChannels}, height, width]; got [{string.Join(", ", controlImage.Shape)}].",
                nameof(controlImage));
        return ControlResiduals.InInferenceMode(_layers, () =>
        {
            var x = controlImage;
            foreach (var conv in _layers) x = conv.Forward(x);
            return x;
        });
    }

    /// <summary>Predicts noise with the encoded control added, cross-normalized and scaled, after the input convolution.</summary>
    internal Tensor<T> PredictNoise(
        UNetNoisePredictor<T> unet, Tensor<T> noisyLatent, int timestep, Tensor<T>? conditioning, Tensor<T> encodedControl,
        double scale)
    {
        if (!ReferenceEquals(unet, _unet))
            throw new ArgumentException("The control module was built for a different U-Net.", nameof(unet));
        return unet.PredictNoiseWithInputFeatureTransform(
            noisyLatent, timestep, conditioning, features => AddCrossNormalized(features, encodedControl, scale));
    }

    /// <summary>
    /// Returns <c>x + scale * ((c - mean(c)) * std(x) / std(c) + mean(x))</c>, with the statistics per sample over
    /// channels, height and width (ControlNeXt's cross normalization).
    /// </summary>
    internal static Tensor<T> AddCrossNormalized(Tensor<T> features, Tensor<T> control, double scale)
    {
        if (!features.Shape.ToArray().SequenceEqual(control.Shape.ToArray()))
            throw new ArgumentException(
                $"The control features [{string.Join(", ", control.Shape)}] must match the U-Net features " +
                $"[{string.Join(", ", features.Shape)}]; the control image must be 8 times the latent's size.",
                nameof(control));

        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var shape = features.Shape.ToArray();
        int batch = shape[0];
        int perSample = features.Length / batch;
        var rows = new[] { batch, perSample };
        var x = engine.Reshape(features, rows);
        var c = engine.Reshape(control, rows);

        var (meanX, stdX) = Statistics(engine, numOps, x, rows);
        var (meanC, stdC) = Statistics(engine, numOps, c, rows);
        var ratio = engine.TensorDivide(stdX, engine.TensorAddScalar(stdC, numOps.FromDouble(1e-12)));
        var centered = engine.TensorSubtract(c, engine.TensorBroadcastTo(meanC, rows));
        var normalized = engine.TensorAdd(
            engine.TensorMultiply(centered, engine.TensorBroadcastTo(ratio, rows)),
            engine.TensorBroadcastTo(meanX, rows));
        var result = engine.TensorAdd(x, engine.TensorMultiplyScalar(normalized, numOps.FromDouble(scale)));
        return engine.Reshape(result, shape);
    }

    /// <summary>
    /// The mean and (unbiased, as torch.std) standard deviation of each row of [batch, values], each [batch, 1].
    /// </summary>
    private static (Tensor<T> Mean, Tensor<T> Std) Statistics(
        IEngine engine, INumericOperations<T> numOps, Tensor<T> values, int[] rows)
    {
        var mean = engine.ReduceMean(values, new[] { 1 }, keepDims: true);
        var centered = engine.TensorSubtract(values, engine.TensorBroadcastTo(mean, rows));
        var squares = engine.ReduceSum(engine.TensorMultiply(centered, centered), new[] { 1 }, keepDims: true);
        var variance = engine.TensorMultiplyScalar(squares, numOps.FromDouble(1.0 / Math.Max(1, rows[1] - 1)));
        return (mean, engine.TensorSqrt(variance));
    }
}
