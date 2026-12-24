using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// T5's encoder (Raffel et al. 2020) as Hugging Face's <c>T5EncoderModel</c> computes it: an unscaled token table,
/// pre-RMSNorm blocks of bias-free self-attention with one shared relative position bias, a bias-free feed-forward
/// network and a final RMSNorm.
/// </summary>
/// <remarks>
/// <para>Token ids <c>[S]</c> or <c>[B, S]</c> give hidden states <c>[S, hidden]</c> or <c>[B, S, hidden]</c>.</para>
/// <para>T5 v1.1 gates its feed-forward network, <c>wo(gelu(wi_0 x) ⊙ wi_1 x)</c> with GELU's tanh form; the original T5
/// computes <c>wo(relu(wi x))</c>.</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 2, Cost = ComputeCost.High, TestInputShape = "1, 4", TestConstructorArgs = "16, 8, 16, 4, 1, 2, true, 32, 128, 1e-6, 0.0")]
[TensorPort("input", TensorPortDirection.Input, LayerInputDomainKind.IntegerIndices, Role = TensorPortRole.TokenIds, MaxExclusiveMember = "_vocabularySize")]
[TensorPort("output", TensorPortDirection.Output, LayerInputDomainKind.Continuous, Role = TensorPortRole.Features)]
[TensorLayout(TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class T5TextEncoderLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _vocabularySize;
    private readonly int _hidden;
    private readonly int _feedForward;
    private readonly int _keyValueWidth;
    private readonly int _innerWidth;
    private readonly int _numLayers;
    private readonly int _numHeads;
    private readonly bool _gated;
    private readonly int _numBuckets;
    private readonly int _maxDistance;
    private readonly double _epsilon;
    private readonly double _dropout;

    // The two tables are bias-free dense weights, so that they stay unallocated until first used.
    [SubLayerInput("_vocabularySize")]
    private readonly DenseLayer<T> _tokens;
    [SubLayerInput("_numBuckets")]
    private readonly DenseLayer<T> _relativeBias;
    [SubLayerInput("_hidden")]
    private readonly List<RMSNormalizationLayer<T>> _attentionNorm = new();
    [SubLayerInput("_hidden")]
    private readonly List<DenseLayer<T>> _query = new();
    [SubLayerInput("_hidden")]
    private readonly List<DenseLayer<T>> _key = new();
    [SubLayerInput("_hidden")]
    private readonly List<DenseLayer<T>> _value = new();
    [SubLayerInput("_innerWidth")]
    private readonly List<DenseLayer<T>> _output = new();
    [SubLayerInput("_hidden")]
    private readonly List<RMSNormalizationLayer<T>> _feedForwardNorm = new();
    [SubLayerInput("_hidden")]
    private readonly List<DenseLayer<T>> _wi = new();
    [SubLayerInput("_hidden")]
    private readonly List<DenseLayer<T>> _wiLinear = new();
    [SubLayerInput("_feedForward")]
    private readonly List<DenseLayer<T>> _wo = new();
    [SubLayerInput("_hidden")]
    private readonly RMSNormalizationLayer<T> _finalNorm;

    /// <summary>Creates the encoder with Hugging Face's initialization (<c>initializer_factor</c> 1).</summary>
    /// <param name="vocabularySize">Rows of the token table, 32128 in the published models.</param>
    /// <param name="hidden">The width (<c>d_model</c>).</param>
    /// <param name="feedForward">The feed-forward width (<c>d_ff</c>).</param>
    /// <param name="keyValueWidth">The width of one head (<c>d_kv</c>); heads times this need not equal the width.</param>
    /// <param name="numLayers">The number of blocks.</param>
    /// <param name="numHeads">The attention heads.</param>
    /// <param name="gated">T5 v1.1's gated GELU instead of the original ReLU.</param>
    /// <param name="numBuckets">Relative position buckets.</param>
    /// <param name="maxDistance">The distance from which every offset shares the last bucket.</param>
    /// <param name="epsilon">The RMSNorm epsilon.</param>
    /// <param name="dropout">The dropout rate while training.</param>
    public T5TextEncoderLayer([LayerState] int vocabularySize, [LayerState] int hidden, [LayerState] int feedForward,
        [LayerState] int keyValueWidth, [LayerState] int numLayers, [LayerState] int numHeads, [LayerState] bool gated,
        [LayerState] int numBuckets, [LayerState] int maxDistance, [LayerState] double epsilon, [LayerState] double dropout)
        : base(new[] { -1 }, new[] { -1, hidden })
    {
        if (vocabularySize <= 0) throw new ArgumentOutOfRangeException(nameof(vocabularySize));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (feedForward <= 0) throw new ArgumentOutOfRangeException(nameof(feedForward));
        if (keyValueWidth <= 0) throw new ArgumentOutOfRangeException(nameof(keyValueWidth));
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        if (numHeads <= 0) throw new ArgumentOutOfRangeException(nameof(numHeads));
        // Two directions with at least one exact bucket each; the logarithmic part needs a farther last distance.
        if (numBuckets < 4 || numBuckets % 2 != 0) throw new ArgumentOutOfRangeException(nameof(numBuckets), "Use an even count of at least 4.");
        if (maxDistance <= numBuckets / 4) throw new ArgumentOutOfRangeException(nameof(maxDistance), $"Use more than a quarter of the {numBuckets} buckets.");
        if (!(epsilon > 0)) throw new ArgumentOutOfRangeException(nameof(epsilon));
        if (!(dropout >= 0 && dropout < 1)) throw new ArgumentOutOfRangeException(nameof(dropout));
        _vocabularySize = vocabularySize;
        _hidden = hidden;
        _feedForward = feedForward;
        _keyValueWidth = keyValueWidth;
        _innerWidth = checked(numHeads * keyValueWidth);
        _numLayers = numLayers;
        _numHeads = numHeads;
        _gated = gated;
        _numBuckets = numBuckets;
        _maxDistance = maxDistance;
        _epsilon = epsilon;
        _dropout = dropout;

        // T5PreTrainedModel._init_weights.
        double modelStd = Math.Pow(hidden, -0.5);
        _tokens = TextEncoderMath<T>.Dense(vocabularySize, hidden, 1.0, bias: false);
        _relativeBias = TextEncoderMath<T>.Dense(numBuckets, numHeads, modelStd, bias: false);
        for (int i = 0; i < numLayers; i++)
        {
            _attentionNorm.Add(new RMSNormalizationLayer<T>(hidden, epsilon));
            _query.Add(TextEncoderMath<T>.Dense(hidden, _innerWidth, Math.Pow((double)hidden * keyValueWidth, -0.5), bias: false));
            _key.Add(TextEncoderMath<T>.Dense(hidden, _innerWidth, modelStd, bias: false));
            _value.Add(TextEncoderMath<T>.Dense(hidden, _innerWidth, modelStd, bias: false));
            _output.Add(TextEncoderMath<T>.Dense(_innerWidth, hidden, Math.Pow(_innerWidth, -0.5), bias: false));
            _feedForwardNorm.Add(new RMSNormalizationLayer<T>(hidden, epsilon));
            _wi.Add(TextEncoderMath<T>.Dense(hidden, feedForward, modelStd, bias: false));
            if (gated) _wiLinear.Add(TextEncoderMath<T>.Dense(hidden, feedForward, modelStd, bias: false));
            _wo.Add(TextEncoderMath<T>.Dense(feedForward, hidden, Math.Pow(feedForward, -0.5), bias: false));
        }
        _finalNorm = new RMSNormalizationLayer<T>(hidden, epsilon);
        foreach (var layer in SubLayers()) RegisterSubLayer(layer);
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    private IEnumerable<LayerBase<T>> SubLayers()
    {
        yield return _tokens;
        yield return _relativeBias;
        for (int i = 0; i < _numLayers; i++)
        {
            yield return _attentionNorm[i];
            yield return _query[i];
            yield return _key[i];
            yield return _value[i];
            yield return _output[i];
            yield return _feedForwardNorm[i];
            yield return _wi[i];
            if (_gated) yield return _wiLinear[i];
            yield return _wo[i];
        }
        yield return _finalNorm;
    }

    /// <inheritdoc/>
    protected override void OnRandomSeedAssigned() => PropagateSeedToSubLayers();

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank switch
    {
        1 => new[]
        {
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_hidden)),
        },
        2 => new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_hidden)),
        },
        _ => null,
    };

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Encode(input, null);

    /// <summary>The normalized final hidden states of <paramref name="ids"/>; <paramref name="attentionMask"/>
    /// (<c>[B, S]</c>, zero = padding) hides positions from every query.</summary>
    internal Tensor<T> Encode(Tensor<T> ids, Tensor<T>? attentionMask)
    {
        if (ids.Rank is not (1 or 2))
            throw new ArgumentException($"T5's encoder reads token ids [S] or [B, S]; got rank {ids.Rank}.", nameof(ids));
        int batch = ids.Rank == 2 ? ids.Shape[0] : 1, length = ids.Shape[ids.Rank - 1];

        Tensor<T> buckets;
        Tensor<T>? padding;
        using (new NoGradScope<T>())
        using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
        {
            var indices = new double[length * length];
            for (int i = 0; i < length; i++)
                for (int j = 0; j < length; j++)
                    indices[i * length + j] = TextToSpeech.CodecBased.T5RelativePosition.Bucket(j - i, true, _numBuckets, _maxDistance);
            buckets = new Tensor<double>(indices, new[] { indices.Length }).Cast<T>();
            padding = TextEncoderMath<T>.PaddingBias(attentionMask, batch, length);
        }

        double dropout = IsTrainingMode && GradientTape<T>.Current is not null ? _dropout : 0.0;
        Tensor<T> Drop(Tensor<T> value) => TextEncoderMath<T>.Dropout(Engine, value, dropout, Random);
        // Every block adds the one table's bias [heads, S, S] to its scores.
        var bias = Engine.TensorPermute(
            Engine.Reshape(TextEncoderMath<T>.Lookup(Engine, _relativeBias, buckets), new[] { length, length, _numHeads }), new[] { 2, 0, 1 });
        if (padding is not null)
            bias = Engine.TensorAdd(padding, Engine.Reshape(TextEncoderMath<T>.BoundMaskedLogits(Engine, bias),
                new[] { 1, _numHeads, length, length }));

        var x = Drop(TextEncoderMath<T>.Lookup(Engine, _tokens, ids));
        for (int i = 0; i < _numLayers; i++)
        {
            var normed = _attentionNorm[i].Forward(x);
            // T5 has no 1/sqrt(d_kv): the query's initialization carries it.
            var attended = TextEncoderMath<T>.Attend(Engine, _query[i].Forward(normed), _key[i].Forward(normed), _value[i].Forward(normed),
                batch, length, _numHeads, _keyValueWidth, 1.0, bias, dropout, Random);
            x = Engine.TensorAdd(x, Drop(_output[i].Forward(attended)));
            normed = _feedForwardNorm[i].Forward(x);
            var h = _gated
                ? Engine.TensorMultiply(Engine.GELU(_wi[i].Forward(normed)), _wiLinear[i].Forward(normed))
                : Engine.ReLU(_wi[i].Forward(normed));
            x = Engine.TensorAdd(x, Drop(_wo[i].Forward(Drop(h))));
        }
        x = Drop(_finalNorm.Forward(x));
        return ids.Rank == 2 ? Engine.Reshape(x, new[] { batch, length, _hidden }) : x;
    }

    /// <summary>Loads the encoder of a Hugging Face T5 state dict; <paramref name="tokenTable"/> names its token table.
    /// Block <c>i</c> takes the checkpoint's block <c>blocks[i]</c>, or block <c>i</c> when null.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, string tokenTable, IReadOnlyList<int>? blocks = null)
    {
        if (blocks is not null && blocks.Count != _numLayers)
            throw new ArgumentException($"{blocks.Count} blocks were chosen for {_numLayers} layers.", nameof(blocks));
        TextEncoderMath<T>.LoadTable(Engine, _tokens, _vocabularySize, _hidden, source, tokenTable);
        TextEncoderMath<T>.LoadTable(Engine, _relativeBias, _numBuckets, _numHeads, source,
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight");
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs) =>
            TextEncoderMath<T>.LoadLinear(Engine, layer, inputs, outputs, source, name);
        void Norm(RMSNormalizationLayer<T> norm, string name)
        {
            var gain = norm.GetGammaTensor();
            source.CopyTo($"{name}.weight", new[] { _hidden }, gain);
            Engine.InvalidatePersistentTensor(gain);
        }
        for (int i = 0; i < _numLayers; i++)
        {
            int block = blocks is null ? i : blocks[i];
            string attention = $"encoder.block.{block}.layer.0", feedForward = $"encoder.block.{block}.layer.1";
            Norm(_attentionNorm[i], $"{attention}.layer_norm");
            Linear(_query[i], $"{attention}.SelfAttention.q", _hidden, _innerWidth);
            Linear(_key[i], $"{attention}.SelfAttention.k", _hidden, _innerWidth);
            Linear(_value[i], $"{attention}.SelfAttention.v", _hidden, _innerWidth);
            Linear(_output[i], $"{attention}.SelfAttention.o", _innerWidth, _hidden);
            Norm(_feedForwardNorm[i], $"{feedForward}.layer_norm");
            Linear(_wi[i], $"{feedForward}.DenseReluDense.{(_gated ? "wi_0" : "wi")}", _hidden, _feedForward);
            if (_gated) Linear(_wiLinear[i], $"{feedForward}.DenseReluDense.wi_1", _hidden, _feedForward);
            Linear(_wo[i], $"{feedForward}.DenseReluDense.wo", _feedForward, _hidden);
        }
        Norm(_finalNorm, "encoder.final_layer_norm");
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var layer in SubLayers()) layer.ResetState();
    }
}
