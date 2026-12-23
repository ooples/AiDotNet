using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// CLIP's text transformer (Radford et al. 2021) as Hugging Face's <c>CLIPTextModel</c> computes it: token and learned
/// position embeddings, pre-norm blocks of causal self-attention and a GELU feed-forward network, and a final LayerNorm.
/// </summary>
/// <remarks>
/// <para>Token ids <c>[S]</c> or <c>[B, S]</c> give hidden states <c>[S, hidden]</c> or <c>[B, S, hidden]</c>.</para>
/// <para>OpenAI's weights use quick GELU, <c>x · sigmoid(1.702 x)</c>; the OpenCLIP weights use the exact GELU. SigLIP's
/// text encoder (Zhai et al. 2023, <c>SiglipTextModel</c>) is the same stack without the causal mask and with the tanh
/// GELU.</para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, ChangesShape = true, ExpectedInputRank = 2, Cost = ComputeCost.High, TestInputShape = "1, 4", TestConstructorArgs = "16, 8, 8, 16, 1, 2, true, false, 1e-5, 0.0")]
[TensorPort("input", TensorPortDirection.Input, LayerInputDomainKind.IntegerIndices, Role = TensorPortRole.TokenIds, MaxExclusiveMember = "_vocabularySize")]
[TensorPort("output", TensorPortDirection.Output, LayerInputDomainKind.Continuous, Role = TensorPortRole.Features)]
[TensorLayout(TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class ClipTextEncoderLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _vocabularySize;
    private readonly int _maxPositions;
    private readonly int _hidden;
    private readonly int _intermediate;
    private readonly int _numLayers;
    private readonly int _numHeads;
    private readonly bool _quickGelu;
    private readonly bool _siglip;
    private readonly double _epsilon;
    private readonly double _attentionDropout;

    // The two tables are bias-free dense weights, so that they stay unallocated until first used.
    [SubLayerInput("_vocabularySize")]
    private readonly DenseLayer<T> _tokens;
    [SubLayerInput("_maxPositions")]
    private readonly DenseLayer<T> _positions;
    [SubLayerInput("_hidden")]
    private readonly List<LayerNormalizationLayer<T>> _norm1 = new();
    [SubLayerInput("_hidden")]
    private readonly List<DenseLayer<T>> _query = new();
    [SubLayerInput("_hidden")]
    private readonly List<DenseLayer<T>> _key = new();
    [SubLayerInput("_hidden")]
    private readonly List<DenseLayer<T>> _value = new();
    [SubLayerInput("_hidden")]
    private readonly List<DenseLayer<T>> _output = new();
    [SubLayerInput("_hidden")]
    private readonly List<LayerNormalizationLayer<T>> _norm2 = new();
    [SubLayerInput("_hidden")]
    private readonly List<DenseLayer<T>> _fc1 = new();
    [SubLayerInput("_intermediate")]
    private readonly List<DenseLayer<T>> _fc2 = new();
    [SubLayerInput("_hidden")]
    private readonly LayerNormalizationLayer<T> _finalNorm;

    private readonly ExactGELUActivation<T> _gelu = new();

    /// <summary>Creates the encoder with Hugging Face's initialization (<c>initializer_factor</c> 1).</summary>
    /// <param name="vocabularySize">Rows of the token table.</param>
    /// <param name="maxPositions">The longest sequence, 77 in the published models.</param>
    /// <param name="hidden">The width.</param>
    /// <param name="intermediate">The feed-forward width.</param>
    /// <param name="numLayers">The number of blocks.</param>
    /// <param name="numHeads">The attention heads; must divide <paramref name="hidden"/>.</param>
    /// <param name="quickGelu">Quick GELU (OpenAI) instead of the exact GELU (OpenCLIP).</param>
    /// <param name="siglip">SigLIP's encoder: no causal mask, tanh GELU, SigLIP's initialization.</param>
    /// <param name="epsilon">The LayerNorm epsilon.</param>
    /// <param name="attentionDropout">Dropout on the attention weights while training.</param>
    public ClipTextEncoderLayer([LayerState] int vocabularySize, [LayerState] int maxPositions, [LayerState] int hidden,
        [LayerState] int intermediate, [LayerState] int numLayers, [LayerState] int numHeads, [LayerState] bool quickGelu,
        [LayerState] bool siglip, [LayerState] double epsilon, [LayerState] double attentionDropout)
        : base(new[] { -1 }, new[] { -1, hidden })
    {
        if (vocabularySize <= 0) throw new ArgumentOutOfRangeException(nameof(vocabularySize));
        if (maxPositions <= 0) throw new ArgumentOutOfRangeException(nameof(maxPositions));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (intermediate <= 0) throw new ArgumentOutOfRangeException(nameof(intermediate));
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        if (numHeads <= 0 || hidden % numHeads != 0)
            throw new ArgumentException($"The width ({hidden}) must be a positive multiple of the head count ({numHeads}).", nameof(numHeads));
        if (quickGelu && siglip) throw new ArgumentException("SigLIP uses the tanh GELU, not quick GELU.", nameof(quickGelu));
        if (!(epsilon > 0)) throw new ArgumentOutOfRangeException(nameof(epsilon));
        if (!(attentionDropout >= 0 && attentionDropout < 1)) throw new ArgumentOutOfRangeException(nameof(attentionDropout));
        _vocabularySize = vocabularySize;
        _maxPositions = maxPositions;
        _hidden = hidden;
        _intermediate = intermediate;
        _numLayers = numLayers;
        _numHeads = numHeads;
        _quickGelu = quickGelu;
        _siglip = siglip;
        _epsilon = epsilon;
        _attentionDropout = attentionDropout;

        // CLIPPreTrainedModel._init_weights.
        double outputStd = Math.Pow(hidden, -0.5);
        double inputStd = outputStd * Math.Pow(2.0 * numLayers, -0.5);
        double feedForwardStd = Math.Pow(2.0 * hidden, -0.5);
        // SigLIP (SiglipPreTrainedModel._init_weights): tables N(0, 1/hidden), every projection Glorot uniform.
        DenseLayer<T> Projection(int inputs, int outputs, double std) => siglip
            ? TextEncoderMath<T>.Dense(inputs, outputs, new GlorotUniformInitializationStrategy<T>(), bias: true)
            : TextEncoderMath<T>.Dense(inputs, outputs, std, bias: true);
        double tableStd = siglip ? outputStd : 0.02;
        _tokens = TextEncoderMath<T>.Dense(vocabularySize, hidden, tableStd, bias: false);
        _positions = TextEncoderMath<T>.Dense(maxPositions, hidden, tableStd, bias: false);
        for (int i = 0; i < numLayers; i++)
        {
            _norm1.Add(new LayerNormalizationLayer<T>(hidden, epsilon));
            _query.Add(Projection(hidden, hidden, inputStd));
            _key.Add(Projection(hidden, hidden, inputStd));
            _value.Add(Projection(hidden, hidden, inputStd));
            _output.Add(Projection(hidden, hidden, outputStd));
            _norm2.Add(new LayerNormalizationLayer<T>(hidden, epsilon));
            _fc1.Add(Projection(hidden, intermediate, feedForwardStd));
            _fc2.Add(Projection(intermediate, hidden, inputStd));
        }
        _finalNorm = new LayerNormalizationLayer<T>(hidden, epsilon);
        foreach (var layer in SubLayers()) RegisterSubLayer(layer);
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    private IEnumerable<LayerBase<T>> SubLayers()
    {
        yield return _tokens;
        yield return _positions;
        for (int i = 0; i < _numLayers; i++)
        {
            yield return _norm1[i];
            yield return _query[i];
            yield return _key[i];
            yield return _value[i];
            yield return _output[i];
            yield return _norm2[i];
            yield return _fc1[i];
            yield return _fc2[i];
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
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Encode(input, null, null);

    /// <summary>
    /// The normalized final hidden states of <paramref name="ids"/>. <paramref name="attentionMask"/> (<c>[B, S]</c>,
    /// zero = padding) hides positions; <paramref name="hiddenStates"/>, when given, receives the embeddings and then
    /// each block's output <c>[B, S, hidden]</c>, Hugging Face's <c>hidden_states</c>; <paramref name="branch"/>, when
    /// given, is applied to both residual branches <c>[B · S, hidden]</c> of block i before they are added (stochastic depth).
    /// </summary>
    internal Tensor<T> Encode(Tensor<T> ids, Tensor<T>? attentionMask, List<Tensor<T>>? hiddenStates,
        Func<int, Tensor<T>, Tensor<T>>? branch = null)
    {
        if (ids.Rank is not (1 or 2))
            throw new ArgumentException($"CLIP's text encoder reads token ids [S] or [B, S]; got rank {ids.Rank}.", nameof(ids));
        int batch = ids.Rank == 2 ? ids.Shape[0] : 1, length = ids.Shape[ids.Rank - 1];
        if (length > _maxPositions)
            throw new ArgumentException($"The sequence has {length} tokens; this CLIP text encoder has {_maxPositions} positions.", nameof(ids));

        Tensor<T> positionIds;
        Tensor<T>? bias;
        using (new NoGradScope<T>())
        using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
        {
            var rows = new double[batch * length];
            for (int i = 0; i < rows.Length; i++) rows[i] = i % length;
            positionIds = new Tensor<double>(rows, new[] { rows.Length }).Cast<T>();
            bias = TextEncoderMath<T>.PaddingBias(attentionMask, batch, length);
            if (!_siglip)
            {
                var causal = TextEncoderMath<T>.CausalBias(length);
                bias = bias is null ? causal : Engine.TensorAdd(bias, causal);
            }
        }

        int headWidth = _hidden / _numHeads;
        double dropout = IsTrainingMode && GradientTape<T>.Current is not null ? _attentionDropout : 0.0;
        Tensor<T> State(Tensor<T> flat) => Engine.Reshape(flat, new[] { batch, length, _hidden });
        var x = Engine.TensorAdd(TextEncoderMath<T>.Lookup(Engine, _tokens, ids), TextEncoderMath<T>.Lookup(Engine, _positions, positionIds));
        hiddenStates?.Add(State(x));
        for (int i = 0; i < _numLayers; i++)
        {
            var normed = _norm1[i].Forward(x);
            var attended = TextEncoderMath<T>.Attend(Engine, _query[i].Forward(normed), _key[i].Forward(normed), _value[i].Forward(normed),
                batch, length, _numHeads, headWidth, 1.0 / Math.Sqrt(headWidth), bias, dropout, Random);
            var residual = _output[i].Forward(attended);
            x = Engine.TensorAdd(x, branch is null ? residual : branch(i, residual));
            var h = _fc1[i].Forward(_norm2[i].Forward(x));
            h = _quickGelu ? MultiHeadAttentionMath<T>.QuickGelu(h) : _siglip ? Engine.GELU(h) : _gelu.Activate(h);
            residual = _fc2[i].Forward(h);
            x = Engine.TensorAdd(x, branch is null ? residual : branch(i, residual));
            hiddenStates?.Add(State(x));
        }
        x = _finalNorm.Forward(x);
        return ids.Rank == 2 ? State(x) : x;
    }

    /// <summary>Loads a Hugging Face <c>CLIPTextModel</c> or <c>SiglipTextModel</c> state dict (names after <c>text_model.</c>).</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        TextEncoderMath<T>.LoadTable(Engine, _tokens, _vocabularySize, _hidden, source, "embeddings.token_embedding.weight");
        TextEncoderMath<T>.LoadTable(Engine, _positions, _maxPositions, _hidden, source, "embeddings.position_embedding.weight");
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs) =>
            TextEncoderMath<T>.LoadLinear(Engine, layer, inputs, outputs, source, name);
        void Norm(LayerNormalizationLayer<T> norm, string name) =>
            TextToSpeech.CodecBased.TorchParameters.LayerNorm(Engine, norm, source, $"{name}.weight", $"{name}.bias");
        for (int i = 0; i < _numLayers; i++)
        {
            string n = $"encoder.layers.{i}";
            Norm(_norm1[i], $"{n}.layer_norm1");
            Linear(_query[i], $"{n}.self_attn.q_proj", _hidden, _hidden);
            Linear(_key[i], $"{n}.self_attn.k_proj", _hidden, _hidden);
            Linear(_value[i], $"{n}.self_attn.v_proj", _hidden, _hidden);
            Linear(_output[i], $"{n}.self_attn.out_proj", _hidden, _hidden);
            Norm(_norm2[i], $"{n}.layer_norm2");
            Linear(_fc1[i], $"{n}.mlp.fc1", _hidden, _intermediate);
            Linear(_fc2[i], $"{n}.mlp.fc2", _intermediate, _hidden);
        }
        Norm(_finalNorm, "final_layer_norm");
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        foreach (var layer in SubLayers()) layer.ResetState();
    }
}
