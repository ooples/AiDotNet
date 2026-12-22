using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// Sundial's patch embedding (Liu et al. 2025, Sec. 4.1.1): each patch joined with its mask passes a two-layer SiLU network
/// with dropout, plus a linear shortcut.
/// </summary>
/// <remarks>Maps <c>[batch, patches, 2 * patchLength]</c> to <c>[batch, patches, modelDimension]</c>.</remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, HasTrainingMode = true, ChangesShape = true, TestInputShape = "2, 3, 8", TestConstructorArgs = "4, 16, 8, 0.0")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input,
    Note = "One row per patch: its values, then its mask.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SundialPatchEmbeddingLayer<T> : LayerBase<T>, IShapeContract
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

    private readonly int _patchLength;
    private readonly int _intermediateDimension;
    private readonly int _modelDimension;
    private readonly double _dropout;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _hiddenWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _hiddenBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _outputWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _outputBias;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _shortcutWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _shortcutBias;

    private readonly DropoutLayer<T> _dropoutLayer;

    public override bool SupportsTraining => true;

    protected override bool ParametersAreConstructionSized => true;

    public SundialPatchEmbeddingLayer(
        [LayerState] int patchLength,
        [LayerState] int intermediateDimension,
        [LayerState] int modelDimension,
        [LayerState] double dropout)
        : base(new[] { -1, 2 * patchLength }, new[] { -1, modelDimension })
    {
        if (patchLength <= 0) throw new ArgumentOutOfRangeException(nameof(patchLength));
        if (intermediateDimension <= 0) throw new ArgumentOutOfRangeException(nameof(intermediateDimension));
        if (modelDimension <= 0) throw new ArgumentOutOfRangeException(nameof(modelDimension));
        _patchLength = patchLength;
        _intermediateDimension = intermediateDimension;
        _modelDimension = modelDimension;
        _dropout = dropout;
        _hiddenWeights = DecoderOps<T>.Normal(new[] { 2 * patchLength, intermediateDimension }, 0.02, Random);
        _hiddenBias = new Tensor<T>(new[] { intermediateDimension });
        _outputWeights = DecoderOps<T>.Normal(new[] { intermediateDimension, modelDimension }, 0.02, Random);
        _outputBias = new Tensor<T>(new[] { modelDimension });
        _shortcutWeights = DecoderOps<T>.Normal(new[] { 2 * patchLength, modelDimension }, 0.02, Random);
        _shortcutBias = new Tensor<T>(new[] { modelDimension });
        _dropoutLayer = new DropoutLayer<T>(dropout);
        RegisterSubLayer(_dropoutLayer);
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var hidden = Engine.Swish(DecoderOps<T>.Linear(input, _hiddenWeights, _hiddenBias));
        var output = _dropoutLayer.Forward(DecoderOps<T>.Linear(hidden, _outputWeights, _outputBias));
        return Engine.TensorAdd(output, DecoderOps<T>.Linear(input, _shortcutWeights, _shortcutBias));
    }

    public override void ResetState() => _dropoutLayer.ResetState();

    /// <summary>The hidden, output and shortcut projections, each weight then bias.</summary>
    internal IEnumerable<Tensor<T>> ReferenceParameters()
        => new[] { _hiddenWeights, _hiddenBias, _outputWeights, _outputBias, _shortcutWeights, _shortcutBias };
}

/// <summary>
/// Sundial's flow-matching network (Liu et al. 2025, eq. 7; <c>SimpleMLPAdaLN</c> in the released code): a residual network
/// over a noised forecast, conditioned on the flow time and on a token's representation through adaptive layer norm.
/// </summary>
/// <remarks>
/// The plain <see cref="LayerBase{T}.Forward(Tensor{T})"/> takes rows <c>[noised forecast, flow time, condition]</c>.
/// Sampling calls <see cref="EmbedCondition"/> once and <see cref="Evaluate"/> per step.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "2, 13", TestConstructorArgs = "4, 8, 8, 2")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input,
    Note = "One row per draw: the noised forecast, the flow time in [0, 1], the condition.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class SundialFlowNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank == 2
        ? new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_predictionLength)),
        }
        : null;

    private const int FrequencyDimension = 256;
    private const double NormEpsilon = 1e-6;

    private readonly int _predictionLength;
    private readonly int _conditionDimension;
    private readonly int _flowDimension;
    private readonly int _depth;

    // Two time projections, the condition and input projections, three per block (two hidden, one modulation), then the
    // output projection and its modulation. Weight i and bias i belong together.
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly List<Tensor<T>> _weights = new();
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly List<Tensor<T>> _biases = new();
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private readonly List<Tensor<T>> _normScales = new();
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private readonly List<Tensor<T>> _normShifts = new();

    public override bool SupportsTraining => true;

    protected override bool ParametersAreConstructionSized => true;

    public SundialFlowNetworkLayer(
        [LayerState] int predictionLength,
        [LayerState] int conditionDimension,
        [LayerState] int flowDimension,
        [LayerState] int depth)
        : base(new[] { predictionLength + 1 + conditionDimension }, new[] { predictionLength })
    {
        if (predictionLength <= 0) throw new ArgumentOutOfRangeException(nameof(predictionLength));
        if (conditionDimension <= 0) throw new ArgumentOutOfRangeException(nameof(conditionDimension));
        if (flowDimension <= 0) throw new ArgumentOutOfRangeException(nameof(flowDimension));
        if (depth <= 0) throw new ArgumentOutOfRangeException(nameof(depth));
        _predictionLength = predictionLength;
        _conditionDimension = conditionDimension;
        _flowDimension = flowDimension;
        _depth = depth;

        AddProjection(FrequencyDimension, flowDimension);
        AddProjection(flowDimension, flowDimension);
        AddProjection(conditionDimension, flowDimension);
        AddProjection(predictionLength, flowDimension);
        for (int block = 0; block < depth; block++)
        {
            AddProjection(flowDimension, flowDimension);
            AddProjection(flowDimension, flowDimension);
            AddProjection(flowDimension, 3 * flowDimension);
            _normScales.Add(DecoderOps<T>.Constant(new[] { flowDimension }, 1.0));
            _normShifts.Add(new Tensor<T>(new[] { flowDimension }));
        }

        AddProjection(flowDimension, predictionLength);
        AddProjection(flowDimension, 2 * flowDimension);
    }

    // The released model re-draws every projection from normal(0, 0.02) after building this network, which replaces the
    // zero initialization its flow-loss file asks for. This follows what the released code ends up with.
    private void AddProjection(int input, int output)
    {
        _weights.Add(DecoderOps<T>.Normal(new[] { input, output }, 0.02, Random));
        _biases.Add(new Tensor<T>(new[] { output }));
    }

    private Tensor<T> Project(Tensor<T> x, int index) => DecoderOps<T>.Linear(x, _weights[index], _biases[index]);

    /// <summary>The part of the conditioning that does not change with the flow time: <c>[rows, flowDimension]</c>.</summary>
    internal Tensor<T> EmbedCondition(Tensor<T> condition) => Project(condition, 2);

    /// <summary>The network's output for noised forecasts [rows, F] at flow times [rows, 1] in [0, 1].</summary>
    internal Tensor<T> Evaluate(Tensor<T> noised, Tensor<T> time, Tensor<T> embeddedCondition)
    {
        int half = FrequencyDimension / 2, width = _flowDimension;
        var frequencies = new Tensor<T>(new[] { 1, half }, new Vector<T>(Enumerable.Range(0, half)
            .Select(i => NumOps.FromDouble(1000.0 * Math.Pow(10000.0, -(double)i / half))).ToArray()));
        var angles = Engine.TensorMatMul(time, frequencies);
        var waves = Engine.TensorConcatenate(new[] { Engine.TensorCos(angles), Engine.TensorSin(angles) }, 1);
        var conditioning = Engine.Swish(Engine.TensorAdd(Project(Engine.Swish(Project(waves, 0)), 1), embeddedCondition));

        var hidden = Project(noised, 3);
        for (int block = 0; block < _depth; block++)
        {
            int first = 4 + 3 * block;
            var modulation = Project(conditioning, first + 2);
            var normalized = Engine.LayerNorm(hidden, _normScales[block], _normShifts[block], NormEpsilon, out _, out _);
            var update = Modulate(normalized, modulation);
            update = Project(Engine.Swish(Project(update, first)), first + 1);
            hidden = Engine.TensorAdd(hidden, Engine.TensorMultiply(Engine.TensorNarrow(modulation, 1, 2 * width, width), update));
        }

        int last = 4 + 3 * _depth;
        var plain = Engine.LayerNorm(
            hidden, DecoderOps<T>.Constant(new[] { width }, 1.0), new Tensor<T>(new[] { width }), NormEpsilon, out _, out _);
        return Project(Modulate(plain, Project(conditioning, last + 1)), last);
    }

    // x * (1 + scale) + shift, with the shift in the first columns and the scale in the next.
    private Tensor<T> Modulate(Tensor<T> x, Tensor<T> modulation)
        => Engine.TensorAdd(
            Engine.TensorMultiply(x, Engine.TensorAddScalar(Engine.TensorNarrow(modulation, 1, _flowDimension, _flowDimension), NumOps.One)),
            Engine.TensorNarrow(modulation, 1, 0, _flowDimension));

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] != _predictionLength + 1 + _conditionDimension)
            throw new ArgumentException(
                $"The flow network reads rows of {_predictionLength} noised values, one time and {_conditionDimension} condition values.",
                nameof(input));
        return Evaluate(
            Engine.TensorNarrow(input, 1, 0, _predictionLength),
            Engine.TensorNarrow(input, 1, _predictionLength, 1),
            EmbedCondition(Engine.TensorNarrow(input, 1, _predictionLength + 1, _conditionDimension)));
    }

    public override void ResetState()
    {
    }

    /// <summary>Every projection's weight and bias in construction order, then each block's norm scale and shift.</summary>
    internal IEnumerable<Tensor<T>> ReferenceParameters()
    {
        for (int i = 0; i < _weights.Count; i++)
        {
            yield return _weights[i];
            yield return _biases[i];
        }

        for (int block = 0; block < _depth; block++)
        {
            yield return _normScales[block];
            yield return _normShifts[block];
        }
    }
}
