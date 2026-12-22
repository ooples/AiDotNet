using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Speaker;

/// <summary>
/// TitaNet's channel attentive statistics pooling (Koluguri et al. 2022, Sec. 2.2; NeMo's <c>AttentivePoolLayer</c>):
/// <c>[batch, channels, time]</c> to the attention-weighted mean and standard deviation, <c>[batch, 2 x channels]</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Every channel weighs the frames for itself. The weights come from the frame together with the recording's mean
/// and standard deviation, through a 1x1 convolution, ReLU, batch normalization, tanh and a second 1x1 convolution.</para>
/// <para><b>For Beginners:</b> A recording can have any length, but a voice print has a fixed size. This layer summarizes
/// the recording, listening most to the moments that say the most about the speaker.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
internal sealed partial class TitaNetPoolingLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _channels;
    private readonly int _attentionChannels;

    private readonly NormedConv1DLayer<T> _context;
    private readonly BatchNormalizationLayer<T> _norm;
    private readonly NormedConv1DLayer<T> _score;

    /// <summary>Initializes the pooling.</summary>
    /// <param name="channels">Channels in.</param>
    /// <param name="attentionChannels">Width of the attention's hidden layer.</param>
    public TitaNetPoolingLayer([LayerState] int channels, [LayerState] int attentionChannels)
        : base(new[] { channels, -1 }, new[] { 2 * channels })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (attentionChannels <= 0) throw new ArgumentOutOfRangeException(nameof(attentionChannels));
        _channels = channels;
        _attentionChannels = attentionChannels;
        NormedConv1DLayer<T> Pointwise(int input, int output) => new(input, output, 1, stride: 1, dilation: 1, groups: 1,
            padding: 0, transposed: false, ConvolutionNormalization.None, useBias: true);
        _context = Pointwise(3 * channels, attentionChannels);
        _norm = new BatchNormalizationLayer<T>(attentionChannels, epsilon: 1e-5) { Layout = BatchNormDataLayout.ChannelsFirst };
        _score = Pointwise(attentionChannels, channels);
    }

    /// <summary>The weighted layers in NeMo's state-dict order.</summary>
    internal IEnumerable<LayerBase<T>> WeightedLayers()
    {
        yield return _context;
        yield return _norm;
        yield return _score;
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Features, AxisRelation.Fixed(2 * _channels)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _channels)
            throw new ArgumentException($"Expected [batch, {_channels}, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);

        var shape = input.Shape.ToArray();
        var (mean, deviation) = Statistics(input, null);
        var h = Engine.TensorConcatenate(
            new[] { input, Engine.TensorBroadcastTo(mean, shape), Engine.TensorBroadcastTo(deviation, shape) }, 1);
        h = Engine.Tanh(_norm.Forward(Engine.ReLU(_context.Forward(h))));
        (mean, deviation) = Statistics(input, Engine.Softmax(_score.Forward(h), axis: 2));
        return Engine.Reshape(Engine.TensorConcatenate(new[] { mean, deviation }, 1), new[] { shape[0], 2 * _channels });
    }

    /// <summary>Mean and standard deviation over time under weights that sum to one (equal ones when null): [B, C, 1].</summary>
    private (Tensor<T> Mean, Tensor<T> Deviation) Statistics(Tensor<T> x, Tensor<T>? weights)
    {
        var time = new[] { 2 };
        Tensor<T> Average(Tensor<T> values) => weights is null
            ? Engine.ReduceMean(values, time, keepDims: true)
            : Engine.ReduceSum(Engine.TensorMultiply(weights, values), time, keepDims: true);
        var mean = Average(x);
        var centered = Engine.TensorSubtract(x, Engine.TensorBroadcastTo(mean, x.Shape.ToArray()));
        var variance = Average(Engine.TensorMultiply(centered, centered));
        return (mean, Engine.TensorSqrt(Engine.TensorClampMin(variance, NumOps.FromDouble(1e-10))));
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        foreach (var layer in WeightedLayers()) layer.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in WeightedLayers()) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in WeightedLayers()) layer.ResetState();
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        try
        {
            if (disposing) AiDotNet.Helpers.DisposeOnceGuard.DisposeAll(GetSubLayers(), GetType().Name);
        }
        finally
        {
            base.Dispose(disposing);
        }
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(culture);
        metadata["AttentionChannels"] = _attentionChannels.ToString(culture);
        return metadata;
    }
}
