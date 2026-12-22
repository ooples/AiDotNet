using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// One layer of the Toto 1.0 transformer (Cohen et al. 2025, the reference <c>TransformerLayer</c>): RMS normalization,
/// attention, RMS normalization, SwiGLU, each half with a residual connection. The attention runs either along time
/// (causal, with xPos rotary positions) or across the series of one sample (no mask, no positions).
/// </summary>
/// <remarks>The input and output are [batch x series, patches, modelDimension], with the series of a sample adjacent.</remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, TestInputShape = "2, 5, 8", TestConstructorArgs = "8, 2, 12, 1, false, 0.0")]
[ElementWiseShape(Note = "[batch x series, patches, modelDimension] keeps its shape: both halves are residual.")]
[AutoParameters]
internal sealed partial class TotoTransformerLayer<T> : LayerBase<T>
{
    // rotary_embedding_torch: theta, xpos_scale_base and the 0.4 / 1.4 of the xPos scale.
    private const double RotaryBase = 10000.0;
    private const double XposScaleBase = 512.0;
    private const double NormEpsilon = 1e-8;

    private readonly int _modelDimension;
    private readonly int _numHeads;
    private readonly int _feedForwardDimension;
    private readonly int _numSeries;
    private readonly bool _acrossSeries;
    private readonly double _dropoutRate;

    [SubLayerInput("_modelDimension")]
    private readonly RMSNormalizationLayer<T> _attentionNorm;
    [SubLayerInput("_modelDimension")]
    private readonly DenseLayer<T> _queryKeyValue;
    [SubLayerInput("_modelDimension")]
    private readonly DenseLayer<T> _attentionOutput;
    [SubLayerInput("_modelDimension")]
    private readonly RMSNormalizationLayer<T> _feedForwardNorm;
    [SubLayerInput("_modelDimension")]
    private readonly DenseLayer<T> _expand;
    [SubLayerInput("_feedForwardDimension")]
    private readonly DenseLayer<T> _contract;
    private readonly DropoutLayer<T>? _attentionDropout;
    private readonly DropoutLayer<T>? _outputDropout;

    public override bool SupportsTraining => true;

    /// <summary>The weights are sized by the constructor, so no input shape is needed.</summary>
    protected override bool ParametersAreConstructionSized => true;

    /// <param name="modelDimension">Model width.</param>
    /// <param name="numHeads">Attention heads; each must get an even width.</param>
    /// <param name="feedForwardDimension">Width inside the SwiGLU.</param>
    /// <param name="numSeries">Series per sample.</param>
    /// <param name="acrossSeries">Attend across the series of a sample instead of along time.</param>
    /// <param name="dropoutRate">Dropout of the attention weights and of the SwiGLU output.</param>
    public TotoTransformerLayer(
        [LayerState] int modelDimension,
        [LayerState] int numHeads,
        [LayerState] int feedForwardDimension,
        [LayerState] int numSeries,
        [LayerState] bool acrossSeries,
        [LayerState] double dropoutRate)
        : base(new[] { -1, modelDimension }, new[] { -1, modelDimension })
    {
        if (modelDimension <= 0) throw new ArgumentOutOfRangeException(nameof(modelDimension));
        if (numHeads <= 0 || modelDimension % (2 * numHeads) != 0)
            throw new ArgumentException(
                $"The model dimension {modelDimension} must be a multiple of twice the number of heads ({numHeads}): rotary positions turn pairs of values.",
                nameof(numHeads));
        if (feedForwardDimension <= 0) throw new ArgumentOutOfRangeException(nameof(feedForwardDimension));
        if (numSeries <= 0) throw new ArgumentOutOfRangeException(nameof(numSeries));

        _modelDimension = modelDimension;
        _numHeads = numHeads;
        _feedForwardDimension = feedForwardDimension;
        _numSeries = numSeries;
        _acrossSeries = acrossSeries;
        _dropoutRate = dropoutRate;

        _attentionNorm = new RMSNormalizationLayer<T>(modelDimension, NormEpsilon);
        _queryKeyValue = Linear(modelDimension, 3 * modelDimension);
        _attentionOutput = Linear(modelDimension, modelDimension);
        _feedForwardNorm = new RMSNormalizationLayer<T>(modelDimension, NormEpsilon);
        _expand = Linear(modelDimension, 2 * feedForwardDimension);
        _contract = Linear(feedForwardDimension, modelDimension);
        RegisterSubLayer(_attentionNorm);
        RegisterSubLayer(_queryKeyValue);
        RegisterSubLayer(_attentionOutput);
        RegisterSubLayer(_feedForwardNorm);
        RegisterSubLayer(_expand);
        RegisterSubLayer(_contract);
        if (dropoutRate > 0)
        {
            _attentionDropout = new DropoutLayer<T>(dropoutRate);
            _outputDropout = new DropoutLayer<T>(dropoutRate);
            RegisterSubLayer(_attentionDropout);
            RegisterSubLayer(_outputDropout);
        }
    }

    /// <summary>A linear layer with bias whose shape is known now and whose weights are allocated on first use.</summary>
    internal static DenseLayer<T> Linear(int inputs, int outputs)
    {
        var layer = new DenseLayer<T>(outputs, new IdentityActivation<T>(), null, BiasMode.Always);
        layer.ResolveShapesOnly(new[] { inputs });
        return layer;
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[2] != _modelDimension)
            throw new ArgumentException(
                $"A Toto layer needs [batch x series, patches, {_modelDimension}], not [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        EnsureInitializedFromInput(input);
        return Transform(input, null);
    }

    /// <summary>
    /// The forward pass of patches that follow the ones already in <paramref name="memory"/>, for sampling. The first call
    /// takes the history of the series; each later call takes one new patch for every sample path, [paths x series, 1,
    /// modelDimension]. The outputs equal those of the whole sequence, because time attention looks only backward and xPos
    /// depends only on distances.
    /// </summary>
    internal Tensor<T> Continue(Tensor<T> input, TotoAttentionMemory<T> memory) => Transform(input, memory);

    private Tensor<T> Transform(Tensor<T> input, TotoAttentionMemory<T>? memory)
    {
        var hidden = Engine.TensorAdd(input, Attention(_attentionNorm.Forward(input), memory));
        return Engine.TensorAdd(hidden, FeedForward(_feedForwardNorm.Forward(hidden)));
    }

    private Tensor<T> Attention(Tensor<T> input, TotoAttentionMemory<T>? memory)
    {
        int rows = input.Shape[0], patches = input.Shape[1];
        if (!_acrossSeries) return Attend(input, alongTime: true, memory);

        if (rows % _numSeries != 0)
            throw new ArgumentException($"{rows} rows do not hold {_numSeries} series per sample.", nameof(input));
        int batch = rows / _numSeries;
        // [B x V, S, D] -> [B, V, S, D] -> [B x S, V, D], and back.
        var bySeries = Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(input, new[] { batch, _numSeries, patches, _modelDimension }), new[] { 0, 2, 1, 3 }),
            new[] { batch * patches, _numSeries, _modelDimension });
        var attended = Engine.Reshape(Attend(bySeries, alongTime: false, null), new[] { batch, patches, _numSeries, _modelDimension });
        return Engine.Reshape(Engine.TensorPermute(attended, new[] { 0, 2, 1, 3 }), new[] { rows, patches, _modelDimension });
    }

    private Tensor<T> Attend(Tensor<T> input, bool alongTime, TotoAttentionMemory<T>? memory)
    {
        int rows = input.Shape[0], length = input.Shape[1];
        int heads = _numHeads, headDim = _modelDimension / _numHeads;
        var projected = _queryKeyValue.Forward(Engine.Reshape(input, new[] { rows * length, _modelDimension }));

        // The reference lays each third of the projection out as (head_dim n_heads), not (n_heads head_dim).
        Tensor<T> Part(int index) => Engine.TensorPermute(
            Engine.Reshape(
                Engine.TensorNarrow(projected, 1, index * _modelDimension, _modelDimension),
                new[] { rows, length, headDim, heads }),
            new[] { 0, 3, 1, 2 });

        var queries = Part(0);
        var keys = Part(1);
        var values = Part(2);
        if (alongTime)
        {
            int start = memory?.Length ?? 0;
            // Only the distance between two patches matters for xPos, so a growing sequence can keep its center at zero.
            var (cosine, sine, scale, inverseScale) = RotaryTables(start, length, headDim, memory is null ? (length - 1) / 2 : 0);
            queries = Rotate(queries, cosine, sine, scale);
            keys = Rotate(keys, cosine, sine, inverseScale);
        }

        Tensor<T> attended;
        if (memory is { Length: > 0 })
        {
            attended = memory.Attend(queries, keys, values);
        }
        else
        {
            var grouped = new[] { rows * heads, length, headDim };
            var flatKeys = Engine.TensorPermute(Engine.Reshape(keys, grouped), new[] { 0, 2, 1 });
            var flatValues = Engine.Reshape(values, grouped);
            memory?.Remember(flatKeys, flatValues);
            var scores = Engine.TensorMultiplyScalar(
                Engine.BatchMatMul(Engine.Reshape(queries, grouped), flatKeys), NumOps.FromDouble(1.0 / Math.Sqrt(headDim)));
            if (alongTime) scores = Engine.TensorAdd(scores, CausalMask(rows * heads, length));
            var weights = Engine.Softmax(scores, -1);
            if (_attentionDropout is not null) weights = _attentionDropout.Forward(weights);
            attended = Engine.Reshape(Engine.BatchMatMul(weights, flatValues), new[] { rows, heads, length, headDim });
        }

        // The output projection reads (n_heads head_dim).
        var merged = Engine.Reshape(
            Engine.TensorPermute(attended, new[] { 0, 2, 1, 3 }), new[] { rows * length, _modelDimension });
        return Engine.Reshape(_attentionOutput.Forward(merged), new[] { rows, length, _modelDimension });
    }

    private Tensor<T> FeedForward(Tensor<T> input)
    {
        int rows = input.Shape[0] * input.Shape[1];
        var expanded = _expand.Forward(Engine.Reshape(input, new[] { rows, _modelDimension }));
        // Reshape copies a slice out and records it; Tensor.Contiguous would cut the slice off the gradient tape.
        var half = new[] { rows, _feedForwardDimension };
        var gate = Engine.Reshape(Engine.TensorNarrow(expanded, 1, 0, _feedForwardDimension), half);
        var value = Engine.Reshape(Engine.TensorNarrow(expanded, 1, _feedForwardDimension, _feedForwardDimension), half);
        var output = _contract.Forward(Engine.TensorMultiply(Engine.Swish(gate), value));
        if (_outputDropout is not null) output = _outputDropout.Forward(output);
        return Engine.Reshape(output, new[] { input.Shape[0], input.Shape[1], _modelDimension });
    }

    /// <summary>x cos s + rotate_half(x) sin s over the pairs of neighboring values of the last axis.</summary>
    private Tensor<T> Rotate(Tensor<T> x, Tensor<T> cosine, Tensor<T> sine, Tensor<T> scale)
    {
        var shape = x.Shape.ToArray();
        var pairs = Engine.Reshape(x, new[] { shape[0], shape[1], shape[2], shape[3] / 2, 2 });
        var single = new[] { shape[0], shape[1], shape[2], shape[3] / 2, 1 };
        var first = Engine.Reshape(Engine.TensorNarrow(pairs, 4, 0, 1), single);
        var second = Engine.Reshape(Engine.TensorNarrow(pairs, 4, 1, 1), single);
        var half = Engine.Reshape(Engine.TensorConcatenate(new[] { Engine.TensorNegate(second), first }, 4), shape);
        Tensor<T> Table(Tensor<T> table) => Engine.TensorBroadcastTo(table, shape).Contiguous();
        return Engine.TensorMultiply(
            Engine.TensorAdd(Engine.TensorMultiply(x, Table(cosine)), Engine.TensorMultiply(half, Table(sine))), Table(scale));
    }

    /// <summary>
    /// The tables [1, 1, length, headDim] of the reference <c>TimeAwareRotaryEmbedding</c>. Its angles repeat each frequency
    /// for two neighboring values, while its xPos scale is the whole scale vector twice in a row; both are kept.
    /// </summary>
    private static (Tensor<T> Cosine, Tensor<T> Sine, Tensor<T> Scale, Tensor<T> InverseScale) RotaryTables(
        int start, int length, int headDim, int center)
    {
        int pairs = headDim / 2;
        var cosine = new double[length * headDim];
        var sine = new double[length * headDim];
        var scale = new double[length * headDim];
        var inverse = new double[length * headDim];
        for (int t = 0; t < length; t++)
        {
            double power = (start + t - center) / XposScaleBase;
            for (int d = 0; d < headDim; d++)
            {
                int at = t * headDim + d;
                double angle = (start + t) / Math.Pow(RotaryBase, 2.0 * (d / 2) / headDim);
                cosine[at] = Math.Cos(angle);
                sine[at] = Math.Sin(angle);
                double basis = (2.0 * (d % pairs) + 0.4 * headDim) / (1.4 * headDim);
                scale[at] = Math.Pow(basis, power);
                inverse[at] = 1.0 / scale[at];
            }
        }

        Tensor<T> Table(double[] values) => new Tensor<double>(values, new[] { 1, 1, length, headDim }).Cast<T>();
        return (Table(cosine), Table(sine), Table(scale), Table(inverse));
    }

    /// <summary>A large negative score for every later patch, which the softmax turns into a weight of exactly zero.</summary>
    private Tensor<T> CausalMask(int groups, int length)
    {
        var values = new double[length * length];
        for (int query = 0; query < length; query++)
            for (int key = query + 1; key < length; key++)
                values[query * length + key] = -1e9;
        return Engine.TensorBroadcastTo(
            new Tensor<double>(values, new[] { 1, length, length }).Cast<T>(), new[] { groups, length, length }).Contiguous();
    }

    public override void ResetState()
    {
        _attentionDropout?.ResetState();
        _outputDropout?.ResetState();
    }

    /// <summary>The layers with weights, in the order norm, query-key-value, output, norm, expand, contract.</summary>
    internal IReadOnlyList<LayerBase<T>> WeightedLayers
        => new LayerBase<T>[] { _attentionNorm, _queryKeyValue, _attentionOutput, _feedForwardNorm, _expand, _contract };
}

/// <summary>
/// The keys and values one time-attention layer has seen while sampling. Every sample path of a series continues the same
/// history, so the history is stored once and only the sampled patches are stored per path.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class TotoAttentionMemory<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;

    // [series x heads, headDim, history] and [series x heads, history, headDim].
    private Tensor<T>? _historyKeys;
    private Tensor<T>? _historyValues;

    // [paths x series x heads, sampled, headDim].
    private Tensor<T>? _sampledKeys;
    private Tensor<T>? _sampledValues;

    /// <summary>The number of patches seen.</summary>
    public int Length => (_historyKeys?.Shape[2] ?? 0) + (_sampledKeys?.Shape[1] ?? 0);

    /// <summary>Stores the history.</summary>
    public void Remember(Tensor<T> keys, Tensor<T> values)
    {
        _historyKeys = keys.Contiguous();
        _historyValues = values.Contiguous();
    }

    /// <summary>Attention of one new patch per path, [paths x series, heads, 1, headDim], to the history, the path's own
    /// sampled patches and itself.</summary>
    public Tensor<T> Attend(Tensor<T> queries, Tensor<T> keys, Tensor<T> values)
    {
        if (_historyKeys is not { } historyKeys || _historyValues is not { } historyValues)
            throw new InvalidOperationException("The history must be seen before a sampled patch.");
        if (queries.Shape[2] != 1)
            throw new ArgumentException("After the history, patches are sampled one at a time.", nameof(queries));

        int groups = historyKeys.Shape[0], headDim = queries.Shape[3];
        int all = queries.Shape[0] * queries.Shape[1], paths = all / groups;
        var single = new[] { all, 1, headDim };
        _sampledKeys = Append(_sampledKeys, Engine.Reshape(keys.Contiguous(), single));
        _sampledValues = Append(_sampledValues, Engine.Reshape(values.Contiguous(), single));
        int history = historyKeys.Shape[2], sampled = _sampledKeys.Shape[1];

        // [paths x groups, 1, n] and [groups, paths, n] hold the same numbers in two orders.
        Tensor<T> ByGroup(Tensor<T> x, int width) => Engine.TensorPermute(
            Engine.Reshape(x, new[] { paths, groups, width }), new[] { 1, 0, 2 }).Contiguous();
        Tensor<T> ByPath(Tensor<T> x, int width) => Engine.Reshape(
            Engine.TensorPermute(x, new[] { 1, 0, 2 }).Contiguous(), new[] { all, 1, width });

        var flatQueries = Engine.Reshape(queries.Contiguous(), single);
        var scores = Engine.TensorConcatenate(new[]
        {
            Engine.BatchMatMul(ByGroup(flatQueries, headDim), historyKeys),
            ByGroup(Engine.BatchMatMul(flatQueries, Engine.TensorPermute(_sampledKeys, new[] { 0, 2, 1 }).Contiguous()), sampled),
        }, 2);
        var weights = Engine.Softmax(Engine.TensorMultiplyScalar(
            scores, MathHelper.GetNumericOperations<T>().FromDouble(1.0 / Math.Sqrt(headDim))), -1);

        var fromHistory = ByPath(
            Engine.BatchMatMul(Engine.TensorNarrow(weights, 2, 0, history).Contiguous(), historyValues), headDim);
        var fromSampled = Engine.BatchMatMul(
            ByPath(Engine.TensorNarrow(weights, 2, history, sampled).Contiguous(), sampled), _sampledValues);
        return Engine.Reshape(Engine.TensorAdd(fromHistory, fromSampled), queries.Shape.ToArray());
    }

    private static Tensor<T> Append(Tensor<T>? seen, Tensor<T> next)
        => seen is null ? next : Engine.TensorConcatenate(new[] { seen, next }, 1);
}

/// <summary>
/// The output of Toto 1.0 (the reference <c>unembed</c> and <c>MixtureOfStudentTsOutput</c>): each patch token becomes one
/// vector per time step of the next patch, and each vector the parameters of a mixture of Student-t distributions.
/// </summary>
/// <remarks>
/// [rows, patches, modelDimension] becomes [rows, patches x patchLength, 4 x components]: raw degrees of freedom, locations,
/// raw scales and weight logits, in that order.
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, TestInputShape = "2, 5, 8", TestConstructorArgs = "8, 4, 3")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output,
    Note = "patchLength steps per input patch, 4 x components values per step.")]
[AutoParameters]
internal sealed partial class TotoMixtureLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank == 3
        ? new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Scaled(TensorAxis.Time, _patchLength)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(4 * _components)),
        }
        : null;

    private readonly int _modelDimension;
    private readonly int _patchLength;
    private readonly int _components;

    [SubLayerInput("_modelDimension")]
    private readonly DenseLayer<T> _unembed;
    [SubLayerInput("_modelDimension")]
    private readonly DenseLayer<T> _parameters;

    public override bool SupportsTraining => true;

    /// <summary>The weights are sized by the constructor, so no input shape is needed.</summary>
    protected override bool ParametersAreConstructionSized => true;

    /// <param name="modelDimension">Model width.</param>
    /// <param name="patchLength">Time steps per patch.</param>
    /// <param name="components">Student-t distributions in the mixture.</param>
    public TotoMixtureLayer([LayerState] int modelDimension, [LayerState] int patchLength, [LayerState] int components)
        : base(new[] { -1, modelDimension }, new[] { -1, 4 * components })
    {
        if (modelDimension <= 0) throw new ArgumentOutOfRangeException(nameof(modelDimension));
        if (patchLength <= 0) throw new ArgumentOutOfRangeException(nameof(patchLength));
        if (components <= 0) throw new ArgumentOutOfRangeException(nameof(components));
        _modelDimension = modelDimension;
        _patchLength = patchLength;
        _components = components;
        _unembed = TotoTransformerLayer<T>.Linear(modelDimension, modelDimension * patchLength);
        _parameters = TotoTransformerLayer<T>.Linear(modelDimension, 4 * components);
        RegisterSubLayer(_unembed);
        RegisterSubLayer(_parameters);
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[2] != _modelDimension)
            throw new ArgumentException(
                $"The Toto output needs [rows, patches, {_modelDimension}], not [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        EnsureInitializedFromInput(input);

        int rows = input.Shape[0], patches = input.Shape[1];
        var steps = _unembed.Forward(Engine.Reshape(input, new[] { rows * patches, _modelDimension }));
        var parameters = _parameters.Forward(Engine.Reshape(steps, new[] { rows * patches * _patchLength, _modelDimension }));
        return Engine.Reshape(parameters, new[] { rows, patches * _patchLength, 4 * _components });
    }

    public override void ResetState()
    {
    }

    /// <summary>The layers with weights: unembedding, then distribution parameters.</summary>
    internal IReadOnlyList<LayerBase<T>> WeightedLayers => new LayerBase<T>[] { _unembed, _parameters };
}
