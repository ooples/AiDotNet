using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The transformer block of FT-Transformer, TabTransformer and SAINT: self-attention between the columns of a row, then a
/// feed-forward network on each column's token.
/// </summary>
/// <remarks>
/// <para>
/// Gorishniy et al. 2021, "Revisiting Deep Learning Models for Tabular Data", and the authors' <c>rtdl_revisiting_models</c>
/// package: <c>x = x + drop(attention(norm(x)))</c>, then <c>x = x + drop(ffn(norm(x)))</c>. The first block of a stack
/// leaves out the attention norm, which the authors call crucial. A gated activation (ReGLU, GEGLU) makes the first
/// feed-forward projection twice as wide and multiplies one half by the activated other half.
/// </para>
/// <para>
/// The last block of a stack only has to refine the first token, which the prediction head reads. With
/// <c>firstTokenOnly</c> it computes that token alone, as the authors' code does.
/// </para>
/// <para>
/// With <c>compressedTokenCount</c> the keys and values are projected from all tokens to that many (Linformer, Wang et al.
/// 2020), which makes attention linear in the number of columns.
/// </para>
/// <para>
/// <b>For Beginners:</b> Attention lets every column of a row look at the other columns and pick up what matters to it.
/// The feed-forward part then processes each column on its own. Both parts add their result to what came in, so a block
/// refines the row step by step.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, HasTrainingMode = true, Cost = ComputeCost.High, TestInputShape = "1, 4, 8",
    TestConstructorArgs = "8, 2, 12")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class TabularTransformerBlockLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Time, _firstTokenOnly ? AxisRelation.Fixed(1) : AxisRelation.Same(TensorAxis.Time)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
            };

    private readonly int _embeddingDimension;
    private readonly int _numHeads;
    private readonly int _feedForwardDimension;
    private readonly TabularFeedForwardActivation _feedForwardActivation;
    private readonly bool _normalizeAttentionInput;
    private readonly double _attentionDropoutRate;
    private readonly double _feedForwardDropoutRate;
    private readonly double _residualDropoutRate;
    private readonly double _layerNormEpsilon;
    private readonly int _tokenCount;
    private readonly int _compressedTokenCount;
    private readonly bool _shareKeyValueCompression;
    private readonly bool _normalizeFirst;
    private readonly bool _firstTokenOnly;
    private readonly int _headDimension;
    private readonly bool _useProjectionBias;
    private readonly bool _zeroAttentionBias;
    private readonly bool _addNormalizedInput;
    private readonly int _attentionDimension;

    [SubLayerInput("_embeddingDimension")]
    private readonly LayerNormalizationLayer<T>? _attentionNorm;
    [SubLayerInput("_embeddingDimension")]
    private readonly DenseLayer<T> _query;
    [SubLayerInput("_embeddingDimension")]
    private readonly DenseLayer<T> _key;
    [SubLayerInput("_embeddingDimension")]
    private readonly DenseLayer<T> _value;
    [SubLayerInput("_attentionDimension")]
    private readonly DenseLayer<T>? _attentionOutput;
    [SubLayerInput("_tokenCount")]
    private readonly DenseLayer<T>? _keyCompression;
    [SubLayerInput("_tokenCount")]
    private readonly DenseLayer<T>? _valueCompression;
    [SubLayerInput("_embeddingDimension")]
    private readonly LayerNormalizationLayer<T> _feedForwardNorm;
    [SubLayerInput("_embeddingDimension")]
    private readonly DenseLayer<T> _feedForwardIn;
    [SubLayerInput("_feedForwardDimension")]
    private readonly DenseLayer<T> _feedForwardOut;
    private readonly DropoutLayer<T>? _attentionDropout;
    private readonly DropoutLayer<T>? _feedForwardDropout;
    private readonly DropoutLayer<T>? _attentionResidualDropout;
    private readonly DropoutLayer<T>? _feedForwardResidualDropout;

    /// <summary>Creates the block.</summary>
    /// <param name="embeddingDimension">The width of a token; a multiple of <paramref name="numHeads"/>.</param>
    /// <param name="numHeads">The number of attention heads. A single head has no output projection.</param>
    /// <param name="feedForwardDimension">The feed-forward width after the activation.</param>
    /// <param name="feedForwardActivation">The feed-forward activation.</param>
    /// <param name="normalizeAttentionInput">False for the first block of a stack.</param>
    /// <param name="attentionDropoutRate">Dropout on the attention weights.</param>
    /// <param name="feedForwardDropoutRate">Dropout after the feed-forward activation.</param>
    /// <param name="residualDropoutRate">Dropout on what each part adds to its input.</param>
    /// <param name="layerNormEpsilon">The epsilon of both layer norms.</param>
    /// <param name="tokenCount">The number of tokens per row; only needed with <paramref name="compressedTokenCount"/>.</param>
    /// <param name="compressedTokenCount">The number of tokens the keys and values are compressed to, or 0 for none.</param>
    /// <param name="shareKeyValueCompression">Whether keys and values share one compression matrix.</param>
    /// <param name="normalizeFirst">True to normalize what each part reads, false to normalize its sum with the input.</param>
    /// <param name="firstTokenOnly">Whether the block returns only the refined first token.</param>
    /// <param name="headDimension">
    /// The width of each head, or 0 for the token width divided by the number of heads. With a width given, a single head
    /// has an output projection too.
    /// </param>
    /// <param name="useProjectionBias">Whether the query, key and value projections have a bias.</param>
    /// <param name="zeroAttentionBias">
    /// Whether the biases of the attention start at zero, as in FT-Transformer, or uniform as torch's linear layers do.
    /// </param>
    /// <param name="addNormalizedInput">
    /// Whether each part of a block that normalizes first is added to its normalized input, <c>n + f(n)</c> with
    /// <c>n = norm(x)</c> as in SAINT, instead of <c>x + f(norm(x))</c>.
    /// </param>
    public TabularTransformerBlockLayer(
        [LayerState] int embeddingDimension,
        [LayerState] int numHeads,
        [LayerState] int feedForwardDimension,
        [LayerState] TabularFeedForwardActivation feedForwardActivation = TabularFeedForwardActivation.ReGLU,
        [LayerState] bool normalizeAttentionInput = true,
        [LayerState] double attentionDropoutRate = 0.0,
        [LayerState] double feedForwardDropoutRate = 0.0,
        [LayerState] double residualDropoutRate = 0.0,
        [LayerState] double layerNormEpsilon = 1e-5,
        [LayerState] int tokenCount = 0,
        [LayerState] int compressedTokenCount = 0,
        [LayerState] bool shareKeyValueCompression = false,
        [LayerState] bool normalizeFirst = true,
        [LayerState] bool firstTokenOnly = false,
        [LayerState] int headDimension = 0,
        [LayerState] bool useProjectionBias = true,
        [LayerState] bool zeroAttentionBias = true,
        [LayerState] bool addNormalizedInput = false)
        : base(new[] { -1, embeddingDimension }, new[] { firstTokenOnly ? 1 : -1, embeddingDimension })
    {
        if (embeddingDimension <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDimension));
        if (numHeads <= 0) throw new ArgumentOutOfRangeException(nameof(numHeads));
        if (headDimension < 0) throw new ArgumentOutOfRangeException(nameof(headDimension));
        if (headDimension == 0 && embeddingDimension % numHeads != 0)
            throw new ArgumentException(
                $"The embedding dimension ({embeddingDimension}) must be a multiple of the number of heads ({numHeads}).",
                nameof(embeddingDimension));
        if (feedForwardDimension <= 0) throw new ArgumentOutOfRangeException(nameof(feedForwardDimension));
        if (!Enum.IsDefined(typeof(TabularFeedForwardActivation), feedForwardActivation))
            throw new ArgumentOutOfRangeException(nameof(feedForwardActivation), feedForwardActivation,
                "Choose a defined tabular feed-forward activation.");
        CheckRate(attentionDropoutRate, nameof(attentionDropoutRate));
        CheckRate(feedForwardDropoutRate, nameof(feedForwardDropoutRate));
        CheckRate(residualDropoutRate, nameof(residualDropoutRate));
        if (!(layerNormEpsilon > 0) || double.IsInfinity(layerNormEpsilon))
            throw new ArgumentOutOfRangeException(nameof(layerNormEpsilon), layerNormEpsilon, "Must be positive and finite.");
        if (compressedTokenCount < 0 || (compressedTokenCount > 0 && compressedTokenCount >= tokenCount && tokenCount != 1))
            throw new ArgumentOutOfRangeException(nameof(compressedTokenCount), compressedTokenCount,
                $"Must be 0 or less than the number of tokens ({tokenCount}).");
        if (!normalizeFirst && !normalizeAttentionInput)
            throw new ArgumentException("Only a block that normalizes first can leave out the attention norm.", nameof(normalizeAttentionInput));
        if (!normalizeFirst && addNormalizedInput)
            throw new ArgumentException("Only a block that normalizes first can add the normalized input.", nameof(addNormalizedInput));

        _embeddingDimension = embeddingDimension;
        _numHeads = numHeads;
        _feedForwardDimension = feedForwardDimension;
        _feedForwardActivation = feedForwardActivation;
        _normalizeAttentionInput = normalizeAttentionInput;
        _attentionDropoutRate = attentionDropoutRate;
        _feedForwardDropoutRate = feedForwardDropoutRate;
        _residualDropoutRate = residualDropoutRate;
        _layerNormEpsilon = layerNormEpsilon;
        _tokenCount = tokenCount;
        _compressedTokenCount = compressedTokenCount;
        _shareKeyValueCompression = shareKeyValueCompression;
        _normalizeFirst = normalizeFirst;
        _firstTokenOnly = firstTokenOnly;
        _headDimension = headDimension;
        _useProjectionBias = useProjectionBias;
        _zeroAttentionBias = zeroAttentionBias;
        _addNormalizedInput = addNormalizedInput;
        _attentionDimension = headDimension > 0 ? headDimension * numHeads : embeddingDimension;

        // The authors keep torch's default weights; FT-Transformer's set the biases of the attention projections to zero.
        TorchDefaultInitializationStrategy<T> Start()
            => zeroAttentionBias ? new TorchLinearZeroBiasInitializationStrategy<T>() : new TorchDefaultInitializationStrategy<T>();
        var projectionBias = useProjectionBias ? BiasMode.Always : BiasMode.Never;
        if (normalizeAttentionInput) _attentionNorm = new LayerNormalizationLayer<T>(embeddingDimension, layerNormEpsilon);
        _query = Linear(_attentionDimension, Start(), projectionBias);
        _key = Linear(_attentionDimension, Start(), projectionBias);
        _value = Linear(_attentionDimension, Start(), projectionBias);
        if (numHeads > 1 || headDimension > 0) _attentionOutput = Linear(embeddingDimension, Start());
        if (compressedTokenCount > 0)
        {
            _keyCompression = Linear(compressedTokenCount, new TorchDefaultInitializationStrategy<T>(), BiasMode.Never);
            if (!shareKeyValueCompression)
                _valueCompression = Linear(compressedTokenCount, new TorchDefaultInitializationStrategy<T>(), BiasMode.Never);
        }
        _feedForwardNorm = new LayerNormalizationLayer<T>(embeddingDimension, layerNormEpsilon);
        _feedForwardIn = Linear(IsGated ? 2 * feedForwardDimension : feedForwardDimension, new TorchDefaultInitializationStrategy<T>());
        _feedForwardOut = Linear(embeddingDimension, new TorchDefaultInitializationStrategy<T>());
        if (attentionDropoutRate > 0) _attentionDropout = new DropoutLayer<T>(attentionDropoutRate);
        if (feedForwardDropoutRate > 0) _feedForwardDropout = new DropoutLayer<T>(feedForwardDropoutRate);
        if (residualDropoutRate > 0)
        {
            _attentionResidualDropout = new DropoutLayer<T>(residualDropoutRate);
            _feedForwardResidualDropout = new DropoutLayer<T>(residualDropoutRate);
        }

        foreach (var child in new LayerBase<T>?[]
                 {
                     _attentionNorm, _query, _key, _value, _attentionOutput, _keyCompression, _valueCompression, _feedForwardNorm,
                     _feedForwardIn, _feedForwardOut, _attentionDropout, _feedForwardDropout, _attentionResidualDropout,
                     _feedForwardResidualDropout,
                 })
        {
            if (child is not null) RegisterSubLayer(child);
        }
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    private bool IsGated => _feedForwardActivation is TabularFeedForwardActivation.ReGLU or TabularFeedForwardActivation.GEGLU;

    private static void CheckRate(double rate, string name)
    {
        if (!(rate >= 0 && rate < 1)) throw new ArgumentOutOfRangeException(name, rate, "A dropout rate is at least 0 and below 1.");
    }

    private static DenseLayer<T> Linear(int width, IInitializationStrategy<T> weights, BiasMode bias = BiasMode.Always)
        => new(width, (IActivationFunction<T>)new IdentityActivation<T>(), weights, bias);

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Run(input, out _);

    /// <summary>Runs the block and also returns its attention weights, <c>[rows * heads, queries, tokens]</c>.</summary>
    internal Tensor<T> ForwardWithAttention(Tensor<T> input, out Tensor<T> attention) => Run(input, out attention);

    /// <summary>Whether every attention weight belongs to one token rather than to a compressed mixture.</summary>
    internal bool AttendsToSingleTokens => _keyCompression is null;

    private Tensor<T> Run(Tensor<T> input, out Tensor<T> attention)
    {
        if (input.Rank != 3 || input.Shape[2] != _embeddingDimension)
            throw new ArgumentException(
                $"Expected tokens of [rows, columns, {_embeddingDimension}]; got [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        var read = _normalizeFirst && _attentionNorm is not null ? _attentionNorm.Forward(input) : input;
        var attended = Attend(FirstToken(read), read, out attention);
        var x = Engine.TensorAdd(FirstToken(_addNormalizedInput ? read : input), Drop(_attentionResidualDropout, attended));
        if (!_normalizeFirst && _attentionNorm is not null) x = _attentionNorm.Forward(x);

        var normalized = _normalizeFirst ? _feedForwardNorm.Forward(x) : x;
        var refined = FeedForward(normalized);
        x = Engine.TensorAdd(_addNormalizedInput ? normalized : x, Drop(_feedForwardResidualDropout, refined));
        return _normalizeFirst ? x : _feedForwardNorm.Forward(x);
    }

    private Tensor<T> FirstToken(Tensor<T> x)
        => _firstTokenOnly ? Engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { x.Shape[0], 1, x.Shape[2] }) : x;

    private static Tensor<T> Drop(DropoutLayer<T>? dropout, Tensor<T> x) => dropout is null ? x : dropout.Forward(x);

    private Tensor<T> Attend(Tensor<T> queries, Tensor<T> x, out Tensor<T> attention)
    {
        var query = _query.Forward(queries);
        var key = _key.Forward(x);
        var value = _value.Forward(x);
        if (_keyCompression is not null)
        {
            if (x.Shape[1] != _tokenCount)
                throw new ArgumentException($"The compressed attention was built for {_tokenCount} tokens per row; got {x.Shape[1]}.", nameof(x));
            key = Compress(_keyCompression, key);
            value = Compress(_valueCompression ?? _keyCompression, value);
        }

        var merged = TokenAttention.Attend(Engine, query, key, value, _numHeads, _attentionDropout, out attention);
        return _attentionOutput is null ? merged : _attentionOutput.Forward(merged);
    }

    private Tensor<T> Compress(DenseLayer<T> projection, Tensor<T> x)
    {
        var byToken = Engine.TensorPermute(x, new[] { 0, 2, 1 }).Contiguous();
        return Engine.TensorPermute(projection.Forward(byToken), new[] { 0, 2, 1 }).Contiguous();
    }

    private Tensor<T> FeedForward(Tensor<T> x)
    {
        var hidden = _feedForwardIn.Forward(x);
        Tensor<T> activated;
        if (IsGated)
        {
            int half = hidden.Shape[2] / 2;
            var size = new[] { hidden.Shape[0], hidden.Shape[1], half };
            activated = Engine.TensorMultiply(
                Engine.TensorSlice(hidden, new[] { 0, 0, 0 }, size),
                Activate(Engine.TensorSlice(hidden, new[] { 0, 0, half }, size)));
        }
        else
        {
            activated = Activate(hidden);
        }
        return _feedForwardOut.Forward(Drop(_feedForwardDropout, activated));
    }

    private Tensor<T> Activate(Tensor<T> x)
        => _feedForwardActivation is TabularFeedForwardActivation.ReLU or TabularFeedForwardActivation.ReGLU
            ? Engine.ReLU(x)
            : ExactGelu.Activate(x);

    private static readonly ExactGELUActivation<T> ExactGelu = new();

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var child in GetSubLayers()) child.ResetState();
    }
}
