using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// De-stationary attention (Liu et al. 2022, Eq. 5): multi-head attention whose scores are rescaled by the learned
/// de-stationary factors, <c>Softmax((tau Q K^T + 1 delta^T) / sqrt(d_k)) V</c>, the reference <c>AttentionLayer</c>
/// around <c>DSAttention</c>.
/// </summary>
/// <remarks>
/// tau (one positive scalar per series) and delta (one value per key position per series) are recomputed from each
/// input window by the model's projectors and handed in through <see cref="Attend"/>. Without them (the plain
/// <see cref="LayerBase{T}.Forward(Tensor{T})"/> path) the layer is ordinary self-attention, tau = 1 and delta = 0.
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, TestInputShape = "2, 5, 8", TestConstructorArgs = "8, 2, false")]
[ElementWiseShape(Note = "Self-attention maps [batch, length, modelDim] to the same shape.")]
[AutoParameters]
internal sealed partial class DeStationaryAttentionLayer<T> : LayerBase<T>
{
    private readonly int _modelDimension;
    private readonly int _numHeads;
    private readonly bool _causal;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _queryWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _queryBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _keyWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _keyBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _valueWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _valueBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outputWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _outputBias;

    public override bool SupportsTraining => true;

    /// <summary>The weights are sized by the constructor, so no input shape is needed.</summary>
    protected override bool ParametersAreConstructionSized => true;

    /// <param name="modelDimension">Model width d.</param>
    /// <param name="numHeads">Attention heads; must divide <paramref name="modelDimension"/>.</param>
    /// <param name="causal">Mask future keys (the decoder self-attention).</param>
    public DeStationaryAttentionLayer([LayerState] int modelDimension, [LayerState] int numHeads, [LayerState] bool causal)
        : base(new[] { -1, modelDimension }, new[] { -1, modelDimension })
    {
        if (modelDimension <= 0) throw new ArgumentOutOfRangeException(nameof(modelDimension));
        if (numHeads <= 0 || modelDimension % numHeads != 0)
            throw new ArgumentException("The model dimension must be a positive multiple of the number of heads.", nameof(numHeads));
        _modelDimension = modelDimension;
        _numHeads = numHeads;
        _causal = causal;

        // nn.Linear's default initialization: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weight and bias.
        _queryWeights = Uniform(new[] { modelDimension, modelDimension }, modelDimension);
        _queryBias = Uniform(new[] { modelDimension }, modelDimension);
        _keyWeights = Uniform(new[] { modelDimension, modelDimension }, modelDimension);
        _keyBias = Uniform(new[] { modelDimension }, modelDimension);
        _valueWeights = Uniform(new[] { modelDimension, modelDimension }, modelDimension);
        _valueBias = Uniform(new[] { modelDimension }, modelDimension);
        _outputWeights = Uniform(new[] { modelDimension, modelDimension }, modelDimension);
        _outputBias = Uniform(new[] { modelDimension }, modelDimension);
    }

    private Tensor<T> Uniform(int[] shape, int fanIn)
    {
        int count = 1;
        foreach (int d in shape) count *= d;
        double bound = 1.0 / Math.Sqrt(fanIn);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = (2.0 * Random.NextDouble() - 1.0) * bound;
        return new Tensor<double>(values, shape).Cast<T>();
    }

    /// <summary>Plain self-attention (tau = 1, delta = 0).</summary>
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Attend(input, input, null, null);

    /// <summary>
    /// Attention of <paramref name="queries"/> [B, L, d] over <paramref name="keysValues"/> [B, S, d] with the
    /// de-stationary factors <paramref name="tau"/> [B] and <paramref name="delta"/> [B, S] (either may be null).
    /// </summary>
    internal Tensor<T> Attend(Tensor<T> queries, Tensor<T> keysValues, Tensor<T>? tau, Tensor<T>? delta)
    {
        if (queries.Rank != 3 || keysValues.Rank != 3)
            throw new ArgumentException("De-stationary attention expects [batch, length, modelDim] inputs.");
        int batch = queries.Shape[0], length = queries.Shape[1], source = keysValues.Shape[1];
        int heads = _numHeads, headDim = _modelDimension / _numHeads;

        Tensor<T> Project(Tensor<T> x, Tensor<T> w, Tensor<T> b, int steps)
        {
            var flat = Engine.Reshape(x, new[] { batch * steps, _modelDimension });
            var projected = Engine.TensorAdd(Engine.TensorMatMul(flat, w), Engine.Reshape(b, new[] { 1, _modelDimension }));
            // [B, steps, H, E] -> [B, H, steps, E] -> [B*H, steps, E]
            return Engine.Reshape(
                Engine.TensorPermute(Engine.Reshape(projected, new[] { batch, steps, heads, headDim }), new[] { 0, 2, 1, 3 }),
                new[] { batch * heads, steps, headDim });
        }

        var q = Project(queries, _queryWeights, _queryBias, length);
        var k = Project(keysValues, _keyWeights, _keyBias, source);
        var v = Project(keysValues, _valueWeights, _valueBias, source);

        var scores = Engine.Reshape(
            Engine.BatchMatMul(q, Engine.TensorPermute(k, new[] { 0, 2, 1 })), new[] { batch, heads, length, source });
        if (tau is not null)
            scores = Engine.TensorMultiply(scores, Engine.Reshape(tau, new[] { batch, 1, 1, 1 }));
        if (delta is not null)
            scores = Engine.TensorAdd(scores, Engine.Reshape(delta, new[] { batch, 1, 1, source }));
        if (_causal)
            scores = Engine.TensorAdd(scores, CausalMask(length, source));

        var weights = Engine.Softmax(Engine.TensorMultiplyScalar(scores, NumOps.FromDouble(1.0 / Math.Sqrt(headDim))), -1);
        var attended = Engine.BatchMatMul(Engine.Reshape(weights, new[] { batch * heads, length, source }), v);
        var merged = Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(attended, new[] { batch, heads, length, headDim }), new[] { 0, 2, 1, 3 }),
            new[] { batch * length, _modelDimension });
        var output = Engine.TensorAdd(Engine.TensorMatMul(merged, _outputWeights), Engine.Reshape(_outputBias, new[] { 1, _modelDimension }));
        return Engine.Reshape(output, new[] { batch, length, _modelDimension });
    }

    // -inf above the diagonal (key s > query l), as the reference TriangularCausalMask with masked_fill(-inf).
    private static Tensor<T> CausalMask(int length, int source)
    {
        var values = new double[length * source];
        for (int l = 0; l < length; l++)
            for (int s = l + 1; s < source; s++)
                values[l * source + s] = double.NegativeInfinity;
        return new Tensor<double>(values, new[] { 1, 1, length, source }).Cast<T>();
    }

    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["ModelDimension"] = _modelDimension.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["NumHeads"] = _numHeads.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["Causal"] = _causal ? "true" : "false";
        return metadata;
    }

    internal Tensor<T> QueryWeights => _queryWeights;
    internal Tensor<T> QueryBias => _queryBias;
    internal Tensor<T> KeyWeights => _keyWeights;
    internal Tensor<T> KeyBias => _keyBias;
    internal Tensor<T> ValueWeights => _valueWeights;
    internal Tensor<T> ValueBias => _valueBias;
    internal Tensor<T> OutputWeights => _outputWeights;
    internal Tensor<T> OutputBias => _outputBias;
}

/// <summary>
/// The de-stationary factor projector of Liu et al. 2022 (Sec. 3.2, the reference <c>Projector</c>): a circular
/// convolution over the variables that collapses the raw window to one row, concatenated with a statistic of the
/// window (its std for tau, its mean for delta), then an MLP with ReLU.
/// </summary>
/// <remarks>
/// The input is the raw window with the statistic appended as one extra step, <c>[B, S + 1, E]</c>; the output is
/// <c>[B, outputDim]</c>. The model takes tau = exp(output) from one projector (outputDim 1) and delta from another
/// (outputDim S).
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, TestInputShape = "2, 7, 3", TestConstructorArgs = "6, 3, 8, 2, 1")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input,
    Note = "The window with its statistic appended as one more step: [batch, sequenceLength + 1, numFeatures].")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output,
    Note = "[batch, outputDimension]: tau's logarithm (1) or delta (sequenceLength).")]
[AutoParameters]
internal sealed partial class DeStationaryProjectorLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank == 3
        ? new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputDimension)),
        }
        : null;

    private readonly int _sequenceLength;
    private readonly int _numFeatures;
    private readonly int _hiddenDimension;
    private readonly int _hiddenLayers;
    private readonly int _outputDimension;

    // Conv1d(seq_len, 1, kernel_size=3, padding=1, padding_mode='circular', bias=False): [S, 3].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _seriesConv;

    // The MLP: Linear(2E, h), ReLU, (Linear(h, h), ReLU) x (hiddenLayers - 1), Linear(h, outputDim, bias=False).
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly List<Tensor<T>> _weights = new();
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly List<Tensor<T>> _biases = new();

    public override bool SupportsTraining => true;

    protected override bool ParametersAreConstructionSized => true;

    /// <param name="sequenceLength">Input window length S.</param>
    /// <param name="numFeatures">Variables E.</param>
    /// <param name="hiddenDimension">Width of every hidden layer (128 in the reference).</param>
    /// <param name="hiddenLayers">Hidden layers (2 in the reference).</param>
    /// <param name="outputDimension">1 for tau, S for delta.</param>
    public DeStationaryProjectorLayer(
        [LayerState] int sequenceLength,
        [LayerState] int numFeatures,
        [LayerState] int hiddenDimension,
        [LayerState] int hiddenLayers,
        [LayerState] int outputDimension)
        : base(new[] { sequenceLength + 1, numFeatures }, new[] { outputDimension })
    {
        if (sequenceLength <= 0) throw new ArgumentOutOfRangeException(nameof(sequenceLength));
        if (numFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(numFeatures));
        if (hiddenDimension <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenDimension));
        if (hiddenLayers <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenLayers));
        if (outputDimension <= 0) throw new ArgumentOutOfRangeException(nameof(outputDimension));
        _sequenceLength = sequenceLength;
        _numFeatures = numFeatures;
        _hiddenDimension = hiddenDimension;
        _hiddenLayers = hiddenLayers;
        _outputDimension = outputDimension;

        // nn.Conv1d / nn.Linear defaults: U(-1/sqrt(fan_in), 1/sqrt(fan_in)).
        _seriesConv = Uniform(new[] { sequenceLength, 3 }, sequenceLength * 3);
        int fanIn = 2 * numFeatures;
        for (int layer = 0; layer < hiddenLayers; layer++)
        {
            _weights.Add(Uniform(new[] { fanIn, hiddenDimension }, fanIn));
            _biases.Add(Uniform(new[] { hiddenDimension }, fanIn));
            fanIn = hiddenDimension;
        }

        _weights.Add(Uniform(new[] { hiddenDimension, outputDimension }, hiddenDimension));
    }

    private Tensor<T> Uniform(int[] shape, int fanIn)
    {
        int count = 1;
        foreach (int d in shape) count *= d;
        double bound = 1.0 / Math.Sqrt(fanIn);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = (2.0 * Random.NextDouble() - 1.0) * bound;
        return new Tensor<double>(values, shape).Cast<T>();
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _sequenceLength + 1 || input.Shape[2] != _numFeatures)
            throw new ArgumentException(
                $"The projector expects [batch, {_sequenceLength + 1}, {_numFeatures}] (the window plus one statistics row).",
                nameof(input));
        int batch = input.Shape[0], steps = _sequenceLength, e = _numFeatures;
        var series = Engine.TensorNarrow(input, 1, 0, steps);                                // [B, S, E]
        var statistic = Engine.Reshape(Engine.TensorNarrow(input, 1, steps, 1), new[] { batch, e });

        // Circular convolution over the variable axis: out[b, e] = sum_t sum_k w[t, k] x[b, t, (e + k - 1) mod E].
        Tensor<T> Shift(int offset)
        {
            int start = ((offset % e) + e) % e;
            if (start == 0) return series;
            return Engine.TensorConcatenate(new[]
            {
                Engine.TensorNarrow(series, 2, start, e - start),
                Engine.TensorNarrow(series, 2, 0, start),
            }, 2);
        }

        var stacked = Engine.TensorConcatenate(new[]
        {
            Engine.Reshape(Shift(-1), new[] { batch, steps, e, 1 }),
            Engine.Reshape(Shift(0), new[] { batch, steps, e, 1 }),
            Engine.Reshape(Shift(1), new[] { batch, steps, e, 1 }),
        }, 3);                                                                                // [B, S, E, 3]
        var unfolded = Engine.Reshape(Engine.TensorPermute(stacked, new[] { 0, 2, 1, 3 }), new[] { batch * e, steps * 3 });
        var convolved = Engine.Reshape(
            Engine.TensorMatMul(unfolded, Engine.Reshape(_seriesConv, new[] { steps * 3, 1 })), new[] { batch, e });

        var hidden = Engine.TensorConcatenate(new[] { convolved, statistic }, 1);           // [B, 2E]
        for (int layer = 0; layer < _hiddenLayers; layer++)
        {
            hidden = Engine.TensorAdd(Engine.TensorMatMul(hidden, _weights[layer]), Engine.Reshape(_biases[layer], new[] { 1, _hiddenDimension }));
            hidden = Engine.ReLU(hidden);
        }

        return Engine.TensorMatMul(hidden, _weights[_hiddenLayers]);                        // [B, outputDim]
    }

    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["OutputDimension"] = _outputDimension.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }

    internal Tensor<T> SeriesConvolution => _seriesConv;
    internal IReadOnlyList<Tensor<T>> Weights => _weights;
    internal IReadOnlyList<Tensor<T>> Biases => _biases;
}
