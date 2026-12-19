using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Conditional batch normalization (de Vries et al. 2017; the class-conditional form of Miyato and Koyama 2018 and
/// Brock et al. 2019): batch-normalizes a [batch, channels, height, width] feature map, then scales it by
/// 1 + W_γ·c and shifts it by W_β·c, where c is a per-sample conditioning vector.
/// </summary>
/// <remarks>
/// <para>
/// The normalization is an ordinary <see cref="BatchNormalizationLayer{T}"/> (batch statistics while training,
/// running statistics in inference); its own per-channel scale and shift start at 1 and 0, so at initialization the
/// layer computes exactly BigGAN's <c>BN(x)·(1 + gain(c)) + bias(c)</c>. The gain and bias projections are
/// bias-free linear maps from the conditioning vector, so a zero conditioning vector leaves the plain batch norm.
/// </para>
/// <para>
/// <b>For Beginners:</b> Ordinary batch norm uses one learned scale and shift per channel. Here the scale and shift
/// are computed from a conditioning vector (for BigGAN, the class embedding together with the noise), so the same
/// generator can paint a dog or a cat depending on the class it is asked for.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[ElementWiseShape(Note = "Normalises each channel of the first input; its shape is carried through.")]
[AutoParameters]
internal partial class ConditionalBatchNormalizationLayer<T> : LayerBase<T>
{
    private readonly int _channels;
    private readonly int _conditionSize;
    private readonly double _epsilon;
    private readonly BatchNormalizationLayer<T> _normalization;

    [SubLayerInput("_conditionSize")]
    private readonly BiasFreeLinearLayer<T> _gain;
    [SubLayerInput("_conditionSize")]
    private readonly BiasFreeLinearLayer<T> _bias;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public override bool RequiresMultipleInputs => true;

    /// <summary>Creates the layer.</summary>
    /// <param name="channels">The channel count of the normalized feature map.</param>
    /// <param name="conditionSize">The width of the conditioning vector.</param>
    /// <param name="epsilon">The variance floor of the batch normalization.</param>
    public ConditionalBatchNormalizationLayer(
        [LayerState] int channels,
        [LayerState] int conditionSize,
        [LayerState] double epsilon = 1e-5)
        : base(new[] { channels, -1, -1 }, new[] { channels, -1, -1 })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (conditionSize <= 0) throw new ArgumentOutOfRangeException(nameof(conditionSize));
        if (!(epsilon > 0)) throw new ArgumentOutOfRangeException(nameof(epsilon));
        _channels = channels;
        _conditionSize = conditionSize;
        _epsilon = epsilon;
        _normalization = new BatchNormalizationLayer<T>(channels, epsilon);
        _gain = new BiasFreeLinearLayer<T>(conditionSize, channels);
        _bias = new BiasFreeLinearLayer<T>(conditionSize, channels);
        RegisterSubLayer(_normalization);
        RegisterSubLayer(_gain);
        RegisterSubLayer(_bias);
    }

    /// <summary>The channel count of the normalized feature map.</summary>
    public int Channels => _channels;

    /// <summary>The width of the conditioning vector.</summary>
    public int ConditionSize => _conditionSize;

    /// <summary>The projection W_γ of the conditioning vector onto the per-channel gain offsets.</summary>
    public BiasFreeLinearLayer<T> GainProjection => _gain;

    /// <summary>The projection W_β of the conditioning vector onto the per-channel shifts.</summary>
    public BiasFreeLinearLayer<T> BiasProjection => _bias;

    /// <summary>Normalizes <paramref name="input"/> under <paramref name="condition"/>.</summary>
    /// <param name="input">The feature map, [batch, channels, height, width].</param>
    /// <param name="condition">The conditioning vectors, [batch, conditionSize].</param>
    /// <returns>The conditionally normalized feature map.</returns>
    public Tensor<T> Forward(Tensor<T> input, Tensor<T> condition) => Forward(new[] { input, condition });

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
        => throw new InvalidOperationException(
            $"{nameof(ConditionalBatchNormalizationLayer<T>)} needs a conditioning vector; call Forward(input, condition).");

    /// <inheritdoc />
    protected override Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs is null || inputs.Length != 2)
            throw new ArgumentException("Expected two inputs: the feature map and the conditioning vector.", nameof(inputs));
        var input = inputs[0];
        var condition = inputs[1];
        if (input.Rank != 4 || input.Shape[1] != _channels)
            throw new ArgumentException(
                $"Expected a feature map [batch, {_channels}, height, width], got [{string.Join(", ", input.Shape)}].",
                nameof(inputs));
        int batch = input.Shape[0];
        if (condition.Length != batch * _conditionSize)
            throw new ArgumentException(
                $"Expected one condition of width {_conditionSize} per batch row ({batch}), got [{string.Join(", ", condition.Shape)}].",
                nameof(inputs));

        var normalized = _normalization.Forward(input);
        var rows = Engine.Reshape(condition, new[] { batch, _conditionSize });
        var outputShape = input._shape;
        var gain = Engine.TensorBroadcastTo(
            Engine.Reshape(Engine.TensorAddScalar(_gain.Forward(rows), NumOps.One), new[] { batch, _channels, 1, 1 }),
            outputShape);
        var shift = Engine.TensorBroadcastTo(
            Engine.Reshape(_bias.Forward(rows), new[] { batch, _channels, 1, 1 }), outputShape);
        return Engine.TensorAdd(Engine.TensorMultiply(normalized, gain), shift);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _normalization.ResetState();
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        metadata["Channels"] = _channels.ToString(inv);
        metadata["ConditionSize"] = _conditionSize.ToString(inv);
        metadata["Epsilon"] = _epsilon.ToString("R", inv);
        return metadata;
    }
}
