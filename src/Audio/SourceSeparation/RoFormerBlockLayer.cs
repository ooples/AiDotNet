using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// A pre-norm RoFormer block over a sequence <c>[B, N, C]</c>: gated self-attention with rotary positions, then a
/// feed-forward network, each added to its input.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Queries and keys turn by an angle that grows with their position (Su et al. 2021), and a sigmoid gate read from
/// the block's input scales every head. The band-split separators' published weights have this gate.</para>
/// <para><b>For Beginners:</b> Attention lets every step of the sequence look at all others. The rotation tells it how far
/// apart two steps are, and the gate can switch a head off where it has nothing to add.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Channels, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Channels, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class RoFormerBlockLayer<T> : LayerBase<T>, IShapeContract
{
    // Small enough to leave the published normalization, x / |x|, unchanged for any signal, and finite for silence.
    internal const double NormEpsilon = 1e-12;

    private readonly int _channels;
    private readonly int _heads;
    private readonly int _headDim;
    private readonly int _feedForward;
    private readonly bool _rotary;
    private readonly double _dropoutRate;

    private readonly RMSNormalizationLayer<T> _attentionNorm;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _queryKeyValue;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _gates;
    [SubLayerInput("1, 1, _heads * _headDim")]
    private readonly DenseLayer<T> _attentionOut;
    private readonly RMSNormalizationLayer<T> _feedForwardNorm;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _expand;
    [SubLayerInput("1, 1, _feedForward")]
    private readonly DenseLayer<T> _reduce;
    private readonly DropoutLayer<T> _attentionDropout;
    private readonly DropoutLayer<T> _hiddenDropout;
    private readonly DropoutLayer<T> _outputDropout;

    /// <summary>Initializes the block.</summary>
    /// <param name="channels">Input and output channels.</param>
    /// <param name="heads">Attention heads.</param>
    /// <param name="headDim">Width of a head; even, since rotary positions turn pairs of values.</param>
    /// <param name="feedForward">Units of the feed-forward network.</param>
    /// <param name="rotary">Whether queries and keys carry rotary positions.</param>
    /// <param name="dropoutRate">Dropout after the attention and in the feed-forward network.</param>
    public RoFormerBlockLayer([LayerState] int channels, [LayerState] int heads, [LayerState] int headDim,
        [LayerState] int feedForward, [LayerState] bool rotary = true, [LayerState] double dropoutRate = 0)
        : base(new[] { -1, channels }, new[] { -1, channels })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (heads <= 0) throw new ArgumentOutOfRangeException(nameof(heads));
        if (headDim <= 0 || headDim % 2 != 0)
            throw new ArgumentException("Rotary positions turn pairs of values, so a head's width must be even.", nameof(headDim));
        if (feedForward <= 0) throw new ArgumentOutOfRangeException(nameof(feedForward));
        _channels = channels;
        _heads = heads;
        _headDim = headDim;
        _feedForward = feedForward;
        _rotary = rotary;
        _dropoutRate = dropoutRate;

        DenseLayer<T> Linear(int outputs, bool bias) => new(outputs, new IdentityActivation<T>() as IActivationFunction<T>,
            biasMode: bias ? BiasMode.Always : BiasMode.Never);
        _attentionNorm = new RMSNormalizationLayer<T>(channels, NormEpsilon);
        _queryKeyValue = Linear(3 * heads * headDim, bias: false);
        _gates = Linear(heads, bias: true);
        _attentionOut = Linear(channels, bias: false);
        _feedForwardNorm = new RMSNormalizationLayer<T>(channels, NormEpsilon);
        _expand = Linear(feedForward, bias: true);
        _reduce = Linear(channels, bias: true);
        _attentionDropout = new DropoutLayer<T>(dropoutRate);
        _hiddenDropout = new DropoutLayer<T>(dropoutRate);
        _outputDropout = new DropoutLayer<T>(dropoutRate);
    }

    /// <summary>The layers with weights: attention norm, queries/keys/values, gates, output; feed-forward norm, expansion
    /// and reduction.</summary>
    internal IEnumerable<LayerBase<T>> WeightedLayers()
        => new LayerBase<T>[] { _attentionNorm, _queryKeyValue, _gates, _attentionOut, _feedForwardNorm, _expand, _reduce };

    private IEnumerable<LayerBase<T>> SubLayers()
        => WeightedLayers().Concat(new LayerBase<T>[] { _attentionDropout, _hiddenDropout, _outputDropout });

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new(TensorAxis.Channels, AxisRelation.Fixed(_channels)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[2] != _channels)
            throw new ArgumentException($"Expected [batch, length, {_channels}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0], length = input.Shape[1], width = _heads * _headDim;

        var normed = _attentionNorm.Forward(input);
        var all = _queryKeyValue.Forward(normed);
        Tensor<T> Heads(int part) => Engine.TensorPermute(Engine.Reshape(
            Engine.TensorSlice(all, new[] { 0, 0, part * width }, new[] { batch, length, width }),
            new[] { batch, length, _heads, _headDim }), new[] { 0, 2, 1, 3 }).Contiguous();
        Tensor<T> queries = Heads(0), keys = Heads(1), values = Heads(2);
        if (_rotary)
        {
            var (cosine, sine) = Rotation(length, new[] { batch, _heads, length, _headDim });
            queries = Rotate(queries, cosine, sine);
            keys = Rotate(keys, cosine, sine);
        }

        var attended = Engine.ScaledDotProductAttention(queries, keys, values, mask: null, scale: null, out _);
        var gates = Engine.Reshape(Engine.TensorPermute(Engine.Sigmoid(_gates.Forward(normed)), new[] { 0, 2, 1 }),
            new[] { batch, _heads, length, 1 });
        attended = Engine.TensorMultiply(attended, Engine.TensorBroadcastTo(gates, new[] { batch, _heads, length, _headDim }));
        attended = Engine.Reshape(Engine.TensorPermute(attended, new[] { 0, 2, 1, 3 }).Contiguous(), new[] { batch, length, width });
        var x = Engine.TensorAdd(input, _attentionDropout.Forward(_attentionOut.Forward(attended)));

        var h = _hiddenDropout.Forward(ActivationHelper.ExactGelu(_expand.Forward(_feedForwardNorm.Forward(x)), Engine));
        return Engine.TensorAdd(x, _outputDropout.Forward(_reduce.Forward(h)));
    }

    /// <summary>The cosine and sine of every position's angles, each repeated for the two values it turns.</summary>
    private (Tensor<T> Cosine, Tensor<T> Sine) Rotation(int length, int[] shape)
    {
        double[] cosine = new double[length * _headDim], sine = new double[length * _headDim];
        for (int n = 0; n < length; n++)
        {
            for (int d = 0; d < _headDim; d++)
            {
                double angle = n / Math.Pow(10000, (d - (d % 2)) / (double)_headDim);
                cosine[(n * _headDim) + d] = Math.Cos(angle);
                sine[(n * _headDim) + d] = Math.Sin(angle);
            }
        }

        Tensor<T> Expand(double[] values)
            => Engine.TensorBroadcastTo(new Tensor<double>(values, new[] { 1, 1, length, _headDim }).Cast<T>(), shape);
        return (Expand(cosine), Expand(sine));
    }

    /// <summary>Turns each pair of neighboring values: <c>(a, b)</c> to <c>(a cos - b sin, b cos + a sin)</c>.</summary>
    private Tensor<T> Rotate(Tensor<T> x, Tensor<T> cosine, Tensor<T> sine)
    {
        var shape = x.Shape.ToArray();
        var pairs = Engine.Reshape(x, new[] { shape[0] * shape[1] * shape[2], _headDim / 2, 2 });
        var one = new[] { pairs.Shape[0], _headDim / 2, 1 };
        var turned = Engine.TensorConcatenate(new[]
        {
            Engine.TensorNegate(Engine.TensorSlice(pairs, new[] { 0, 0, 1 }, one)),
            Engine.TensorSlice(pairs, new[] { 0, 0, 0 }, one),
        }, 2);
        return Engine.TensorAdd(Engine.TensorMultiply(x, cosine), Engine.TensorMultiply(Engine.Reshape(turned, shape), sine));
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
        foreach (var layer in SubLayers()) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in SubLayers()) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["HeadDim"] = _headDim.ToString(culture);
        metadata["FeedForward"] = _feedForward.ToString(culture);
        metadata["Rotary"] = _rotary.ToString();
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        return metadata;
    }
}
