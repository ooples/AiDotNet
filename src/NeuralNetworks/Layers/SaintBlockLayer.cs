using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// One of SAINT's two transformer blocks: attention between the columns of each row, or between the rows of the batch, then
/// a gated feed-forward network.
/// </summary>
/// <remarks>
/// <para>
/// <c>RowColTransformer</c> of the authors' code (github.com/somepago/saint, models/model.py). Attention between rows joins
/// all tokens of a row into one vector, as section 3.1 of the paper (Somepalli et al. 2021) describes, so there the
/// projections, the norms and the feed-forward network all work on whole rows. The queries, keys and values have no bias
/// and a width per head that does not follow from the token's. The feed-forward network is a GEGLU with dropout after it;
/// the code declares a dropout on the attention too, but never applies it.
/// </para>
/// <para>
/// With <c>normalizeFirst</c> each part is <c>n + f(n)</c> with <c>n = norm(x)</c>, as the code runs; without it,
/// <c>x + norm(f(x))</c>, as equations (1) and (2) of the paper are written.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SaintBlockLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _tokenCount;
    private readonly int _embeddingDimension;
    private readonly bool _betweenRows;
    private readonly int _heads;
    private readonly int _headDimension;
    private readonly int _feedForwardMultiplier;
    private readonly double _dropoutRate;
    private readonly bool _useNorm;
    private readonly bool _normalizeFirst;
    private readonly int _width;
    private readonly int _attentionWidth;
    private readonly int _feedForwardWidth;

    [SubLayerInput("_width")]
    private readonly LayerNormalizationLayer<T>? _attentionNorm;
    [SubLayerInput("_width")]
    private readonly DenseLayer<T> _query;
    [SubLayerInput("_width")]
    private readonly DenseLayer<T> _key;
    [SubLayerInput("_width")]
    private readonly DenseLayer<T> _value;
    [SubLayerInput("_attentionWidth")]
    private readonly DenseLayer<T> _attentionOutput;
    [SubLayerInput("_width")]
    private readonly LayerNormalizationLayer<T>? _feedForwardNorm;
    [SubLayerInput("_width")]
    private readonly DenseLayer<T> _feedForwardIn;
    [SubLayerInput("_feedForwardWidth")]
    private readonly DenseLayer<T> _feedForwardOut;
    private readonly DropoutLayer<T>? _dropout;

    private static readonly ExactGELUActivation<T> Gelu = new();

    /// <summary>Creates the block.</summary>
    /// <param name="tokenCount">The number of tokens per row.</param>
    /// <param name="embeddingDimension">The width of a token.</param>
    /// <param name="betweenRows">Whether the rows attend to each other instead of the tokens of one row.</param>
    /// <param name="heads">The number of attention heads.</param>
    /// <param name="headDimension">The width of each head's queries, keys and values.</param>
    /// <param name="feedForwardMultiplier">How many times wider the feed-forward network is than its input.</param>
    /// <param name="dropoutRate">Dropout in the feed-forward network.</param>
    /// <param name="useNorm">Whether the block has layer norms.</param>
    /// <param name="normalizeFirst">Whether a part normalizes its input rather than its result.</param>
    public SaintBlockLayer(
        [LayerState] int tokenCount,
        [LayerState] int embeddingDimension,
        [LayerState] bool betweenRows,
        [LayerState] int heads,
        [LayerState] int headDimension,
        [LayerState] int feedForwardMultiplier = 4,
        [LayerState] double dropoutRate = 0.0,
        [LayerState] bool useNorm = true,
        [LayerState] bool normalizeFirst = true)
        : base([tokenCount, embeddingDimension], [tokenCount, embeddingDimension])
    {
        if (tokenCount <= 0) throw new ArgumentOutOfRangeException(nameof(tokenCount));
        if (embeddingDimension <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDimension));
        if (heads <= 0) throw new ArgumentOutOfRangeException(nameof(heads));
        if (headDimension <= 0) throw new ArgumentOutOfRangeException(nameof(headDimension));
        if (feedForwardMultiplier <= 0) throw new ArgumentOutOfRangeException(nameof(feedForwardMultiplier));
        if (!(dropoutRate >= 0 && dropoutRate < 1)) throw new ArgumentOutOfRangeException(nameof(dropoutRate));
        _tokenCount = tokenCount;
        _embeddingDimension = embeddingDimension;
        _betweenRows = betweenRows;
        _heads = heads;
        _headDimension = headDimension;
        _feedForwardMultiplier = feedForwardMultiplier;
        _dropoutRate = dropoutRate;
        _useNorm = useNorm;
        _normalizeFirst = normalizeFirst;
        _width = betweenRows ? tokenCount * embeddingDimension : embeddingDimension;
        _attentionWidth = heads * headDimension;
        _feedForwardWidth = _width * feedForwardMultiplier;

        const double torchEpsilon = 1e-5;
        if (useNorm)
        {
            _attentionNorm = new LayerNormalizationLayer<T>(_width, torchEpsilon);
            _feedForwardNorm = new LayerNormalizationLayer<T>(_width, torchEpsilon);
        }
        _query = Linear(_attentionWidth, BiasMode.Never);
        _key = Linear(_attentionWidth, BiasMode.Never);
        _value = Linear(_attentionWidth, BiasMode.Never);
        _attentionOutput = Linear(_width, BiasMode.Always);
        _feedForwardIn = Linear(2 * _feedForwardWidth, BiasMode.Always);
        _feedForwardOut = Linear(_width, BiasMode.Always);
        if (dropoutRate > 0) _dropout = new DropoutLayer<T>(dropoutRate);

        foreach (var child in new LayerBase<T>?[]
                 {
                     _attentionNorm, _query, _key, _value, _attentionOutput, _feedForwardNorm, _feedForwardIn, _feedForwardOut, _dropout,
                 })
        {
            if (child is not null) RegisterSubLayer(child);
        }

        static DenseLayer<T> Linear(int outputs, BiasMode bias)
            => new(outputs, (IActivationFunction<T>)new IdentityActivation<T>(), new TorchDefaultInitializationStrategy<T>(), bias);
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3
            ? null
            :
            [
                new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                new(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
            ];

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _tokenCount || input.Shape[2] != _embeddingDimension)
            throw new ArgumentException(
                $"Expected [rows, {_tokenCount}, {_embeddingDimension}]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        int rows = input.Shape[0];
        var x = _betweenRows ? Engine.Reshape(input, [1, rows, _width]) : input;
        x = Part(x, _attentionNorm, Attend);
        x = Part(x, _feedForwardNorm, FeedForward);
        return _betweenRows ? Engine.Reshape(x, [rows, _tokenCount, _embeddingDimension]) : x;
    }

    private Tensor<T> Part(Tensor<T> x, LayerNormalizationLayer<T>? norm, Func<Tensor<T>, Tensor<T>> part)
    {
        if (norm is null) return Engine.TensorAdd(part(x), x);
        if (!_normalizeFirst) return Engine.TensorAdd(norm.Forward(part(x)), x);
        var normalized = norm.Forward(x);
        return Engine.TensorAdd(part(normalized), normalized);
    }

    private Tensor<T> Attend(Tensor<T> x)
        => _attentionOutput.Forward(TokenAttention.Attend(
            Engine, _query.Forward(x), _key.Forward(x), _value.Forward(x), _heads, dropout: null, out _));

    private Tensor<T> FeedForward(Tensor<T> x)
    {
        var wide = _feedForwardIn.Forward(x);
        int[] half = [wide.Shape[0], wide.Shape[1], _feedForwardWidth];
        var gated = Engine.TensorMultiply(
            Engine.TensorSlice(wide, [0, 0, 0], half),
            Gelu.Activate(Engine.TensorSlice(wide, [0, 0, _feedForwardWidth], half)));
        return _feedForwardOut.Forward(_dropout is null ? gated : _dropout.Forward(gated));
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var child in GetSubLayers()) child.ResetState();
    }
}
