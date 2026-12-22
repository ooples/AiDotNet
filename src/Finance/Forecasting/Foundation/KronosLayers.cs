using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// Kronos' K-line tokenizer (Shi et al. 2025, Sec. 3.1): a causal transformer autoencoder whose latent values are reduced to
/// their signs, one bit each.
/// </summary>
/// <remarks>
/// The first bits form a candle's coarse code and the rest its fine code. The decoder rebuilds the candle twice, from the
/// coarse bits alone and from all of them, so the coarse code carries most of the information. The plain
/// <see cref="LayerBase{T}.Forward(Tensor{T})"/> returns both reconstructions side by side, <c>[batch, length, 2 * features]</c>.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, HasTrainingMode = true, ChangesShape = true, TestInputShape = "2, 4, 3", TestConstructorArgs = "3, 8, 2, 16, 1, 1, 2, 2")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input,
    Note = "Normalized candles.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output,
    Note = "The coarse reconstruction, then the full one.")]
[AutoParameters]
internal sealed partial class KronosTokenizerLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank == 3
        ? new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(2 * _numFeatures)),
        }
        : null;

    private readonly int _numFeatures;
    private readonly int _modelDimension;
    private readonly int _numHeads;
    private readonly int _feedForwardDimension;
    private readonly int _encoderLayers;
    private readonly int _decoderLayers;
    private readonly int _coarseBits;
    private readonly int _fineBits;

    // Five projections, weight i with bias i: candle to model, model to bits, coarse bits to model, all bits to model,
    // model to candle.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly List<Tensor<T>> _weights = new();
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly List<Tensor<T>> _biases = new();

    private readonly List<RotaryDecoderBlockLayer<T>> _encoder = new();
    private readonly List<RotaryDecoderBlockLayer<T>> _decoder = new();

    public override bool SupportsTraining => true;

    protected override bool ParametersAreConstructionSized => true;

    public KronosTokenizerLayer(
        [LayerState] int numFeatures,
        [LayerState] int modelDimension,
        [LayerState] int numHeads,
        [LayerState] int feedForwardDimension,
        [LayerState] int encoderLayers,
        [LayerState] int decoderLayers,
        [LayerState] int coarseBits,
        [LayerState] int fineBits)
        : base(new[] { -1, numFeatures }, new[] { -1, 2 * numFeatures })
    {
        if (numFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(numFeatures));
        if (encoderLayers <= 0) throw new ArgumentOutOfRangeException(nameof(encoderLayers));
        if (decoderLayers <= 0) throw new ArgumentOutOfRangeException(nameof(decoderLayers));
        if (coarseBits <= 0) throw new ArgumentOutOfRangeException(nameof(coarseBits));
        if (fineBits <= 0) throw new ArgumentOutOfRangeException(nameof(fineBits));
        _numFeatures = numFeatures;
        _modelDimension = modelDimension;
        _numHeads = numHeads;
        _feedForwardDimension = feedForwardDimension;
        _encoderLayers = encoderLayers;
        _decoderLayers = decoderLayers;
        _coarseBits = coarseBits;
        _fineBits = fineBits;

        AddProjection(numFeatures, modelDimension);
        AddProjection(modelDimension, coarseBits + fineBits);
        AddProjection(coarseBits, modelDimension);
        AddProjection(coarseBits + fineBits, modelDimension);
        AddProjection(modelDimension, numFeatures);
        for (int i = 0; i < encoderLayers; i++) _encoder.Add(AddBlock());
        for (int i = 0; i < decoderLayers; i++) _decoder.Add(AddBlock());
    }

    // The released tokenizer keeps PyTorch's default initialization.
    private void AddProjection(int input, int output)
    {
        _weights.Add(DecoderOps<T>.FanInUniform(new[] { input, output }, input, Random));
        _biases.Add(DecoderOps<T>.FanInUniform(new[] { output }, input, Random));
    }

    private RotaryDecoderBlockLayer<T> AddBlock()
    {
        var block = new RotaryDecoderBlockLayer<T>(
            _modelDimension, _numHeads, _feedForwardDimension, rootMeanSquareNorm: true, attentionDropout: 0.0, residualDropout: 0.0);
        block.InitializeFanInUniform();
        RegisterSubLayer(block);
        return block;
    }

    private Tensor<T> Project(Tensor<T> x, int index) => DecoderOps<T>.Linear(x, _weights[index], _biases[index]);

    /// <summary>The latent values of normalized candles <c>[batch, length, features]</c>, one unit vector per candle.</summary>
    internal Tensor<T> Encode(Tensor<T> candles)
    {
        var hidden = Project(candles, 0);
        foreach (var block in _encoder) hidden = block.Forward(hidden);
        var latent = Project(hidden, 1);
        // The offset only guards an all-zero vector; PyTorch's normalize uses a floor of 1e-12 on the length.
        var length = Engine.TensorSqrt(Engine.TensorAddScalar(
            Engine.ReduceSum(Engine.TensorSquare(latent), new[] { 2 }, true), NumOps.FromDouble(1e-24)));
        return Engine.TensorDivide(latent, length);
    }

    /// <summary>
    /// The bits of latent values, <c>+-1 / sqrt(bits)</c>. The gradient passes straight through to the latent values.
    /// </summary>
    internal Tensor<T> Bits(Tensor<T> latent)
    {
        var ones = Engine.TensorOnesLike(latent);
        var signs = Engine.TensorWhere(Engine.TensorGreaterThan(latent, NumOps.Zero), ones, Engine.TensorNegate(ones));
        var straightThrough = Engine.TensorAdd(latent, Engine.StopGradient(Engine.TensorSubtract(signs, latent)));
        return Engine.TensorMultiplyScalar(straightThrough, NumOps.FromDouble(BitValue));
    }

    /// <summary>The size of one bit in the code vectors, which makes them unit vectors.</summary>
    internal double BitValue => 1.0 / Math.Sqrt(_coarseBits + _fineBits);

    /// <summary>
    /// The coarse and fine codes of latent values, each <c>[batch, length]</c>. A code's lowest binary digit is its first bit.
    /// </summary>
    internal (Tensor<T> Coarse, Tensor<T> Fine) Codes(Tensor<T> latent)
    {
        using var noGrad = new NoGradScope<T>();
        int batch = latent.Shape[0], length = latent.Shape[1], width = _coarseBits + _fineBits;
        var ones = Engine.TensorOnesLike(latent);
        var bits = Engine.Reshape(
            Engine.TensorWhere(Engine.TensorGreaterThan(latent, NumOps.Zero), ones, new Tensor<T>(latent.Shape.ToArray())),
            new[] { batch * length, width });
        Tensor<T> Code(int first, int count)
        {
            var places = new Tensor<T>(new[] { count, 1 }, new Vector<T>(
                Enumerable.Range(0, count).Select(i => NumOps.FromDouble(1 << i)).ToArray()));
            return Engine.Reshape(
                Engine.TensorMatMul(Engine.TensorNarrow(bits, 1, first, count).Contiguous(), places), new[] { batch, length });
        }

        return (Code(0, _coarseBits), Code(_coarseBits, _fineBits));
    }

    /// <summary>The bits <c>[batch, length, bits]</c> of codes, as <see cref="Bits"/> gives them.</summary>
    [AiDotNet.Attributes.ScalarKernel("Fills a small table of code bits, one row per code.")]
    internal Tensor<T> BitsOf(Tensor<T> coarse, Tensor<T> fine)
    {
        Tensor<T> Expand(Tensor<T> codes, int count)
        {
            var values = new T[(1 << count) * count];
            for (int i = 0; i < values.Length; i++)
                values[i] = NumOps.FromDouble(((i / count) >> (i % count) & 1) == 1 ? BitValue : -BitValue);
            var table = new Tensor<T>(new[] { 1 << count, count }, new Vector<T>(values));
            return Engine.Reshape(
                Engine.TensorEmbeddingLookupFromFloatIndices(table, Engine.Reshape(codes, new[] { codes.Length })),
                new[] { codes.Shape[0], codes.Shape[1], count });
        }

        return Engine.TensorConcatenate(new[] { Expand(coarse, _coarseBits), Expand(fine, _fineBits) }, 2);
    }

    /// <summary>Normalized candles rebuilt from all bits <c>[batch, length, bits]</c>.</summary>
    internal Tensor<T> Decode(Tensor<T> bits) => RunDecoder(Project(bits, 3));

    /// <summary>Normalized candles rebuilt from the coarse bits of the same codes.</summary>
    internal Tensor<T> DecodeCoarse(Tensor<T> bits) => RunDecoder(Project(Engine.TensorNarrow(bits, 2, 0, _coarseBits), 2));

    private Tensor<T> RunDecoder(Tensor<T> hidden)
    {
        foreach (var block in _decoder) hidden = block.Forward(hidden);
        return Project(hidden, 4);
    }

    /// <summary>
    /// The regularizer of binary spherical codes: a commitment term, plus the entropy of each candle's code less the entropy
    /// of the average code.
    /// </summary>
    internal Tensor<T> CodeLoss(
        Tensor<T> latent, Tensor<T> bits, double commitmentWeight, double sampleEntropyWeight, double codebookEntropyWeight, double entropyScale)
    {
        int width = _coarseBits + _fineBits, rows = latent.Length / width;
        var flat = Engine.Reshape(latent, new[] { rows, width });
        var gap = Engine.TensorSubtract(Engine.StopGradient(Engine.Reshape(bits, new[] { rows, width })), flat);
        // The mean over candles of a sum over bits.
        double perCandle = 1.0 / rows;
        var commitment = Engine.TensorMultiplyScalar(
            Engine.ReduceSum(Engine.TensorSquare(gap), new[] { 0, 1 }, false), NumOps.FromDouble(commitmentWeight * perCandle));

        var negative = Engine.Sigmoid(Engine.TensorMultiplyScalar(flat, NumOps.FromDouble(-4.0 * BitValue)));
        var sampleEntropy = Engine.TensorMultiplyScalar(
            BitEntropy(negative), NumOps.FromDouble(entropyScale * sampleEntropyWeight * perCandle));
        var codebookEntropy = Engine.TensorMultiplyScalar(
            BitEntropy(Engine.ReduceMean(negative, new[] { 0 }, true)), NumOps.FromDouble(entropyScale * codebookEntropyWeight));
        return Engine.TensorAdd(commitment, Engine.TensorSubtract(sampleEntropy, codebookEntropy));
    }

    // The summed entropy of two-way choices with probabilities p and 1 - p.
    private Tensor<T> BitEntropy(Tensor<T> probability)
    {
        var floor = NumOps.FromDouble(1e-8);
        Tensor<T> Term(Tensor<T> p) => Engine.TensorMultiply(p, Engine.TensorLog(Engine.TensorAddScalar(p, floor)));
        var other = Engine.TensorAddScalar(Engine.TensorNegate(probability), NumOps.One);
        return Engine.TensorNegate(Engine.ReduceSum(Engine.TensorAdd(Term(probability), Term(other)), new[] { 0, 1 }, false));
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[2] != _numFeatures)
            throw new ArgumentException($"The tokenizer reads [batch, length, {_numFeatures}] candles.", nameof(input));
        var bits = Bits(Encode(input));
        return Engine.TensorConcatenate(new[] { DecodeCoarse(bits), Decode(bits) }, 2);
    }

    public override void ResetState()
    {
        foreach (var block in _encoder) block.ResetState();
        foreach (var block in _decoder) block.ResetState();
    }

    /// <summary>The five projections in declaration order, each weight then bias, then the encoder and decoder blocks.</summary>
    internal IEnumerable<Tensor<T>> ReferenceParameters()
    {
        for (int i = 0; i < _weights.Count; i++)
        {
            yield return _weights[i];
            yield return _biases[i];
        }

        foreach (var block in _encoder.Concat(_decoder))
            foreach (var parameter in block.ReferenceParameters()) yield return parameter;
    }
}

/// <summary>
/// Kronos' token embedding: a candle's coarse and fine codes are looked up, scaled, joined and projected, and the
/// embeddings of its minute, hour, weekday, day and month are added.
/// </summary>
/// <remarks>
/// Reads rows of <c>[coarse, fine]</c>, or <c>[coarse, fine, minute, hour, weekday, day, month]</c> when the candles are dated.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[LayerCategory(LayerCategory.Embedding)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, HasTrainingMode = true, ChangesShape = true, TestInputShape = "2, 3, 7", TestConstructorArgs = "4, 4, 8, true, 0.0")]
[TensorPort("input", TensorPortDirection.Input, LayerInputDomainKind.IntegerIndices,
    Role = TensorPortRole.TokenIds, MaxExclusiveMember = "_smallestTable")]
[TensorPort("output", TensorPortDirection.Output, LayerInputDomainKind.Continuous,
    Role = TensorPortRole.Features)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class KronosTokenEmbeddingLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank == 3
        ? new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_modelDimension)),
        }
        : null;

    /// <summary>The number of calendar columns.</summary>
    internal const int CalendarColumns = 5;

    // Minute, hour, weekday, day (1 to 31) and month (1 to 12).
    private static readonly int[] CalendarSizes = { 60, 24, 7, 32, 13 };

    private readonly int _coarseCodes;
    private readonly int _fineCodes;
    private readonly int _modelDimension;
    private readonly bool _timeFeatures;
    private readonly double _dropout;
    private readonly int _smallestTable;

    [TrainableParameter(Role = PersistentTensorRole.Embeddings)]
    private Tensor<T> _coarseTable;
    [TrainableParameter(Role = PersistentTensorRole.Embeddings)]
    private Tensor<T> _fineTable;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _fusionWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _fusionBias;
    // One table per calendar column, or none.
    [TrainableParameter(Role = PersistentTensorRole.Embeddings)]
    private readonly List<Tensor<T>> _calendarTables = new();

    private readonly DropoutLayer<T> _dropoutLayer;

    public override bool SupportsTraining => true;

    protected override bool ParametersAreConstructionSized => true;

    public KronosTokenEmbeddingLayer(
        [LayerState] int coarseCodes,
        [LayerState] int fineCodes,
        [LayerState] int modelDimension,
        [LayerState] bool timeFeatures,
        [LayerState] double dropout)
        : base(new[] { -1, timeFeatures ? 2 + CalendarColumns : 2 }, new[] { -1, modelDimension })
    {
        if (coarseCodes <= 1) throw new ArgumentOutOfRangeException(nameof(coarseCodes));
        if (fineCodes <= 1) throw new ArgumentOutOfRangeException(nameof(fineCodes));
        if (modelDimension <= 0) throw new ArgumentOutOfRangeException(nameof(modelDimension));
        _coarseCodes = coarseCodes;
        _fineCodes = fineCodes;
        _modelDimension = modelDimension;
        _timeFeatures = timeFeatures;
        _dropout = dropout;
        _smallestTable = Math.Min(coarseCodes, fineCodes);
        if (timeFeatures) _smallestTable = Math.Min(_smallestTable, CalendarSizes.Min());

        double spread = 1.0 / Math.Sqrt(modelDimension);
        _coarseTable = DecoderOps<T>.Normal(new[] { coarseCodes, modelDimension }, spread, Random);
        _fineTable = DecoderOps<T>.Normal(new[] { fineCodes, modelDimension }, spread, Random);
        _fusionWeights = DecoderOps<T>.Normal(new[] { 2 * modelDimension, modelDimension }, Math.Sqrt(2.0 / (3 * modelDimension)), Random);
        _fusionBias = new Tensor<T>(new[] { modelDimension });
        if (timeFeatures)
            foreach (int size in CalendarSizes) _calendarTables.Add(DecoderOps<T>.Normal(new[] { size, modelDimension }, spread, Random));

        _dropoutLayer = new DropoutLayer<T>(dropout);
        RegisterSubLayer(_dropoutLayer);
    }

    private Tensor<T> Lookup(Tensor<T> table, Tensor<T> codes)
        => Engine.Reshape(
            Engine.TensorEmbeddingLookupFromFloatIndices(table, Engine.Reshape(codes, new[] { codes.Length })),
            new[] { codes.Shape[0], codes.Shape[1], _modelDimension });

    /// <summary>The unscaled embedding of coarse codes <c>[batch, length]</c>, which the fine head is conditioned on.</summary>
    internal Tensor<T> EmbedCoarse(Tensor<T> codes) => Lookup(_coarseTable, codes);

    /// <summary>The embedding of codes <c>[batch, length]</c> and, when given, calendar columns <c>[batch, length, 5]</c>.</summary>
    internal Tensor<T> Embed(Tensor<T> coarse, Tensor<T> fine, Tensor<T>? calendar)
    {
        var scale = NumOps.FromDouble(Math.Sqrt(_modelDimension));
        var joined = Engine.TensorConcatenate(new[]
        {
            Engine.TensorMultiplyScalar(Lookup(_coarseTable, coarse), scale),
            Engine.TensorMultiplyScalar(Lookup(_fineTable, fine), scale),
        }, 2);
        var hidden = DecoderOps<T>.Linear(joined, _fusionWeights, _fusionBias);
        if (calendar is not null)
        {
            if (!_timeFeatures) throw new InvalidOperationException("This model was built without calendar embeddings.");
            for (int column = 0; column < CalendarColumns; column++)
                hidden = Engine.TensorAdd(hidden, Lookup(_calendarTables[column], Column(calendar, column)));
        }

        return _dropoutLayer.Forward(hidden);
    }

    private Tensor<T> Column(Tensor<T> rows, int column)
        => Engine.Reshape(Engine.TensorNarrow(rows, 2, column, 1), new[] { rows.Shape[0], rows.Shape[1] });

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        bool dated = _timeFeatures && input.Rank == 3 && input.Shape[2] == 2 + CalendarColumns;
        if (input.Rank != 3 || (input.Shape[2] != 2 && !dated))
            throw new ArgumentException("The embedding reads [batch, length, 2] codes, with 5 more calendar columns when it has them.", nameof(input));
        return Embed(Column(input, 0), Column(input, 1), dated ? Engine.TensorNarrow(input, 2, 2, CalendarColumns) : null);
    }

    public override void ResetState() => _dropoutLayer.ResetState();

    /// <summary>The coarse and fine tables, the fusion weight and bias, then the calendar tables in column order.</summary>
    internal IEnumerable<Tensor<T>> ReferenceParameters()
        => new[] { _coarseTable, _fineTable, _fusionWeights, _fusionBias }.Concat(_calendarTables);
}

/// <summary>
/// Kronos' output: the last norm, the head for the coarse code, and the head for the fine code, which first attends from the
/// chosen coarse code to the history (Shi et al. 2025, Sec. 3.2).
/// </summary>
/// <remarks>
/// The plain <see cref="LayerBase{T}.Forward(Tensor{T})"/> takes <c>[hidden, coarse embedding]</c> joined on the last axis and
/// returns both heads' logits joined on the last axis.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "2, 3, 16", TestConstructorArgs = "8, 4, 4")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class KronosOutputLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank == 3
        ? new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_coarseCodes + _fineCodes)),
        }
        : null;

    private const int DependencyHeads = 4;

    private readonly int _modelDimension;
    private readonly int _coarseCodes;
    private readonly int _fineCodes;

    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _hiddenNorm;
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _dependencyNorm;
    // One row per code, so the loss can look up the target codes' rows. The biases are [codes, 1] for the same reason.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _coarseWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _coarseBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _fineWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _fineBias;

    private readonly RotaryAttentionLayer<T> _dependency;

    public override bool SupportsTraining => true;

    protected override bool ParametersAreConstructionSized => true;

    public KronosOutputLayer([LayerState] int modelDimension, [LayerState] int coarseCodes, [LayerState] int fineCodes)
        : base(new[] { -1, 2 * modelDimension }, new[] { -1, coarseCodes + fineCodes })
    {
        if (coarseCodes <= 1) throw new ArgumentOutOfRangeException(nameof(coarseCodes));
        if (fineCodes <= 1) throw new ArgumentOutOfRangeException(nameof(fineCodes));
        _dependency = new RotaryAttentionLayer<T>(modelDimension, DependencyHeads, outputBias: true, attentionDropout: 0.0, outputDropout: 0.0);
        _dependency.InitializeNormal(Math.Sqrt(1.0 / modelDimension));
        _modelDimension = modelDimension;
        _coarseCodes = coarseCodes;
        _fineCodes = fineCodes;
        _hiddenNorm = DecoderOps<T>.Constant(new[] { modelDimension }, 1.0);
        _dependencyNorm = DecoderOps<T>.Constant(new[] { modelDimension }, 1.0);
        _coarseWeights = DecoderOps<T>.Normal(new[] { coarseCodes, modelDimension }, Math.Sqrt(2.0 / (coarseCodes + modelDimension)), Random);
        _coarseBias = new Tensor<T>(new[] { coarseCodes, 1 });
        _fineWeights = DecoderOps<T>.Normal(new[] { fineCodes, modelDimension }, Math.Sqrt(2.0 / (fineCodes + modelDimension)), Random);
        _fineBias = new Tensor<T>(new[] { fineCodes, 1 });
        RegisterSubLayer(_dependency);
    }

    private Tensor<T> Norm(Tensor<T> x, Tensor<T> scale) => Engine.RMSNorm(x, scale, RotaryDecoderBlockLayer<T>.NormEpsilon, out _);

    private Tensor<T> Logits(Tensor<T> rows, Tensor<T> weights, Tensor<T> bias)
        => Engine.TensorAdd(
            Engine.TensorMatMul(rows, Engine.TensorTranspose(weights)), Engine.Reshape(bias, new[] { 1, bias.Length }));

    private Tensor<T> Rows(Tensor<T> x) => Engine.Reshape(x, new[] { x.Length / _modelDimension, _modelDimension });

    /// <summary>The final representation of the blocks' output; both heads read it.</summary>
    internal Tensor<T> Normalize(Tensor<T> hidden) => Norm(hidden, _hiddenNorm);

    /// <summary>
    /// The input of the fine head while training: normalized states <c>[batch, length, d]</c> plus what each coarse code's
    /// embedding attends to, which is the states up to its own, with rotary positions.
    /// </summary>
    internal Tensor<T> Condition(Tensor<T> states, Tensor<T> coarseEmbedding)
        => Norm(Engine.TensorAdd(states, _dependency.Attend(coarseEmbedding, states, rotate: true, causal: true)), _dependencyNorm);

    /// <summary>Adds normalized states to what <see cref="ConditionNext"/> attends to.</summary>
    internal void Remember(Tensor<T> states, AttentionCache<T> cache) => _dependency.Remember(states, null, cache);

    /// <summary>
    /// The input of the fine head while sampling, for the newest state <c>[batch, 1, d]</c> and its drawn coarse code. The
    /// released code then queries with one coarse code, which gives that query and every key position 0 and no mask.
    /// </summary>
    internal Tensor<T> ConditionNext(Tensor<T> state, Tensor<T> coarseEmbedding, AttentionCache<T> cache)
        => Norm(Engine.TensorAdd(state, _dependency.Recall(coarseEmbedding, cache)), _dependencyNorm);

    /// <summary>Logits <c>[rows, codes]</c> of the coarse code, for states <c>[..., d]</c>.</summary>
    internal Tensor<T> CoarseLogits(Tensor<T> states) => Logits(Rows(states), _coarseWeights, _coarseBias);

    /// <summary>Logits <c>[rows, codes]</c> of the fine code, for conditioned states <c>[..., d]</c>.</summary>
    internal Tensor<T> FineLogits(Tensor<T> conditioned) => Logits(Rows(conditioned), _fineWeights, _fineBias);

    /// <summary>The mean cross-entropy of the coarse head against target codes, one per state.</summary>
    internal Tensor<T> CoarseLoss(Tensor<T> states, Tensor<T> codes) => CrossEntropy(Rows(states), _coarseWeights, _coarseBias, codes);

    /// <summary>The mean cross-entropy of the fine head against target codes, one per conditioned state.</summary>
    internal Tensor<T> FineLoss(Tensor<T> conditioned, Tensor<T> codes) => CrossEntropy(Rows(conditioned), _fineWeights, _fineBias, codes);

    // log-sum-exp of the logits less the target's logit. The first is any logit less its log-probability; the second comes
    // from the target code's weight row, so no one-hot table of [rows, codes] is needed.
    private Tensor<T> CrossEntropy(Tensor<T> rows, Tensor<T> weights, Tensor<T> bias, Tensor<T> codes)
    {
        int count = rows.Shape[0];
        var logits = Logits(rows, weights, bias);
        var normalizer = Engine.TensorSubtract(
            Engine.TensorNarrow(logits, 1, 0, 1), Engine.TensorNarrow(Engine.TensorLogSoftmax(logits, 1), 1, 0, 1));
        var flat = Engine.Reshape(codes, new[] { count });
        var target = Engine.TensorAdd(
            Engine.ReduceSum(Engine.TensorMultiply(rows, Engine.TensorEmbeddingLookupFromFloatIndices(weights, flat)), new[] { 1 }, true),
            Engine.TensorEmbeddingLookupFromFloatIndices(bias, flat));
        return Engine.ReduceMean(Engine.TensorSubtract(normalizer, target), new[] { 0, 1 }, false);
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[2] != 2 * _modelDimension)
            throw new ArgumentException($"The output layer reads [batch, length, {2 * _modelDimension}] states with coarse embeddings.", nameof(input));
        var states = Normalize(Engine.TensorNarrow(input, 2, 0, _modelDimension));
        var conditioned = Condition(states, Engine.TensorNarrow(input, 2, _modelDimension, _modelDimension));
        return Engine.Reshape(
            Engine.TensorConcatenate(new[] { CoarseLogits(states), FineLogits(conditioned) }, 1),
            new[] { input.Shape[0], input.Shape[1], _coarseCodes + _fineCodes });
    }

    public override void ResetState() => _dependency.ResetState();

    /// <summary>
    /// The first norm, the coarse head's weight and bias, the attention's projections, the second norm, then the fine head's
    /// weight and bias.
    /// </summary>
    internal IEnumerable<Tensor<T>> ReferenceParameters()
        => new[] { _hiddenNorm, _coarseWeights, _coarseBias }
            .Concat(_dependency.ReferenceParameters())
            .Concat(new[] { _dependencyNorm, _fineWeights, _fineBias });
}
