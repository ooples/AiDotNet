using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// One block of iTransformer (Liu et al. 2024, Sec. 3.2), the reference <c>EncoderLayer</c>: attention between the variate
/// tokens and a feed-forward network on each token, each added to its input and normalized.
/// </summary>
/// <remarks>It takes and returns <c>[batch, tokens, modelDimension]</c>, for any number of tokens.</remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, TestInputShape = "2, 5, 8", TestConstructorArgs = "8, 2, 16, 0.0, 0.0, AiDotNet.Enums.ActivationFunction.GELU, false, true")]
[ElementWiseShape(Note = "[batch, tokens, modelDimension] keeps its shape.")]
[AutoParameters]
internal sealed partial class ITransformerEncoderLayer<T> : LayerBase<T>
{
    private readonly int _modelDimension;
    private readonly int _numHeads;
    private readonly int _feedForwardDimension;
    private readonly double _dropout;
    private readonly double _attentionDropout;
    private readonly ActivationFunction _activation;
    private readonly bool _preNorm;
    private readonly bool _useAttention;

    // With attention: query, key, value, output, then the two feed-forward maps; without it, only those two. Each weight is
    // [in, out].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly List<Tensor<T>> _weights = new();
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly List<Tensor<T>> _biases = new();

    // One normalization for each part of the block.
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private readonly List<Tensor<T>> _gains = new();
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private readonly List<Tensor<T>> _offsets = new();

    private long _dropoutCalls;

    public override bool SupportsTraining => true;

    /// <summary>The weights are sized by the constructor, so no input shape is needed.</summary>
    protected override bool ParametersAreConstructionSized => true;

    /// <param name="modelDimension">The width of a token.</param>
    /// <param name="numHeads">The attention heads; must divide <paramref name="modelDimension"/>.</param>
    /// <param name="feedForwardDimension">The hidden width of the feed-forward network.</param>
    /// <param name="dropout">Dropout after the attention, the activation and the feed-forward network.</param>
    /// <param name="attentionDropout">Dropout of the attention weights.</param>
    /// <param name="activation">GELU (exact) or ReLU.</param>
    /// <param name="preNorm">Normalize before each part, not after it.</param>
    /// <param name="useAttention">Whether the tokens attend to each other.</param>
    public ITransformerEncoderLayer(
        [LayerState] int modelDimension, [LayerState] int numHeads, [LayerState] int feedForwardDimension, [LayerState] double dropout,
        [LayerState] double attentionDropout, [LayerState] ActivationFunction activation, [LayerState] bool preNorm,
        [LayerState] bool useAttention)
        : base(new[] { -1, modelDimension }, new[] { -1, modelDimension })
    {
        if (modelDimension <= 0) throw new ArgumentOutOfRangeException(nameof(modelDimension));
        if (feedForwardDimension <= 0) throw new ArgumentOutOfRangeException(nameof(feedForwardDimension));
        if (numHeads <= 0 || modelDimension % numHeads != 0)
            throw new ArgumentException("The model dimension must be a positive multiple of the number of heads.", nameof(numHeads));
        if (activation is not (ActivationFunction.GELU or ActivationFunction.ReLU))
            throw new ArgumentOutOfRangeException(nameof(activation), activation, "Use GELU or ReLU.");
        _modelDimension = modelDimension;
        _numHeads = numHeads;
        _feedForwardDimension = feedForwardDimension;
        _dropout = dropout;
        _attentionDropout = attentionDropout;
        _activation = activation;
        _preNorm = preNorm;
        _useAttention = useAttention;

        for (int i = 0; i < (useAttention ? 4 : 0); i++) AddLinear(modelDimension, modelDimension);
        AddLinear(modelDimension, feedForwardDimension);
        AddLinear(feedForwardDimension, modelDimension);
        for (int i = 0; i < (useAttention ? 2 : 1); i++)
        {
            _gains.Add(Tensor<T>.CreateDefault(new[] { modelDimension }, NumOps.One));
            _offsets.Add(new Tensor<T>(new[] { modelDimension }));
        }
    }

    // nn.Linear and a 1x1 nn.Conv1d start alike: weight and bias uniform in ±1/√inputs.
    private void AddLinear(int inputs, int outputs)
    {
        _weights.Add(Uniform(new[] { inputs, outputs }, inputs));
        _biases.Add(Uniform(new[] { outputs }, inputs));
    }

    private Tensor<T> Uniform(int[] shape, int inputs)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        double bound = 1.0 / Math.Sqrt(inputs);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = (2.0 * Random.NextDouble() - 1.0) * bound;
        return new Tensor<double>(values, shape).Cast<T>();
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank is not (2 or 3) || input.Shape[input.Rank - 1] != _modelDimension)
            throw new ArgumentException(
                $"This block takes [batch, tokens, {_modelDimension}]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        var x = input.Rank == 2 ? Engine.Reshape(input, new[] { 1, input.Shape[0], _modelDimension }) : input;
        int feedForward = _weights.Count - 2, norm = _gains.Count - 1;

        if (_useAttention)
            x = _preNorm
                ? Engine.TensorAdd(x, Drop(Attend(Normalize(x, 0)), _dropout))
                : Normalize(Engine.TensorAdd(x, Drop(Attend(x), _dropout)), 0);

        var hidden = Drop(Activate(Linear(_preNorm ? Normalize(x, norm) : x, feedForward)), _dropout);
        x = Engine.TensorAdd(x, Drop(Linear(hidden, feedForward + 1), _dropout));
        if (!_preNorm) x = Normalize(x, norm);
        return input.Rank == 2 ? Engine.Reshape(x, new[] { input.Shape[0], _modelDimension }) : x;
    }

    private Tensor<T> Attend(Tensor<T> x)
    {
        int batch = x.Shape[0], tokens = x.Shape[1], width = _modelDimension / _numHeads;
        Tensor<T> Heads(int map) => Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(Linear(x, map), new[] { batch, tokens, _numHeads, width }), new[] { 0, 2, 1, 3 }),
            new[] { batch * _numHeads, tokens, width });

        var scores = Engine.BatchMatMul(Heads(0), Engine.TensorPermute(Heads(1), new[] { 0, 2, 1 }));
        var weights = Drop(Engine.Softmax(Engine.TensorMultiplyScalar(scores, NumOps.FromDouble(1.0 / Math.Sqrt(width))), -1), _attentionDropout);
        var attended = Engine.Reshape(Engine.BatchMatMul(weights, Heads(2)), new[] { batch, _numHeads, tokens, width });
        return Linear(
            Engine.Reshape(Engine.TensorPermute(attended, new[] { 0, 2, 1, 3 }), new[] { batch, tokens, _modelDimension }), 3);
    }

    private Tensor<T> Linear(Tensor<T> x, int map)
    {
        int batch = x.Shape[0], tokens = x.Shape[1], rows = batch * tokens;
        int inputs = _weights[map].Shape[0], outputs = _weights[map].Shape[1];
        var y = Engine.TensorMatMul(Engine.Reshape(x, new[] { rows, inputs }), _weights[map]);
        y = Engine.TensorAdd(y, Engine.TensorBroadcastTo(Engine.Reshape(_biases[map], new[] { 1, outputs }), new[] { rows, outputs }));
        return Engine.Reshape(y, new[] { batch, tokens, outputs });
    }

    private Tensor<T> Normalize(Tensor<T> x, int norm) => Engine.LayerNorm(x, _gains[norm], _offsets[norm], 1e-5, out _, out _);

    // GELU is F.gelu's exact form, x/2 · (1 + erf(x/√2)).
    private Tensor<T> Activate(Tensor<T> x) => _activation == ActivationFunction.ReLU
        ? Engine.ReLU(x)
        : Engine.TensorMultiply(
            Engine.TensorMultiplyScalar(x, NumOps.FromDouble(0.5)),
            Engine.TensorAddScalar(Engine.TensorErf(Engine.TensorMultiplyScalar(x, NumOps.FromDouble(1.0 / Math.Sqrt(2.0)))), NumOps.One));

    // nn.Dropout. The mask is drawn through CompiledStepRandom, so a compiled training plan draws a new one for every step.
    private Tensor<T> Drop(Tensor<T> x, double rate)
    {
        if (!IsTrainingMode || rate <= 0) return x;
        return Engine.TensorMultiply(x, AiDotNet.Training.CompiledStepRandom<T>.Draw(x._shape, mask =>
        {
            ulong call = unchecked((ulong)System.Threading.Interlocked.Increment(ref _dropoutCalls) - 1);
            int? seed = RandomSeed is int own ? unchecked((int)(((uint)own * 2654435761u) ^ (uint)call)) : null;
            Engine.TensorDropoutMask<T>(mask._shape, NumOps.FromDouble(rate), NumOps.FromDouble(1.0 / (1.0 - rate)), seed)
                .AsSpan().CopyTo(mask.AsWritableSpan());
        }));
    }

    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["ModelDimension"] = _modelDimension.ToString(culture);
        metadata["NumHeads"] = _numHeads.ToString(culture);
        metadata["FeedForwardDimension"] = _feedForwardDimension.ToString(culture);
        metadata["Dropout"] = _dropout.ToString("R", culture);
        metadata["AttentionDropout"] = _attentionDropout.ToString("R", culture);
        metadata["Activation"] = _activation.ToString();
        metadata["PreNorm"] = _preNorm ? "true" : "false";
        metadata["UseAttention"] = _useAttention ? "true" : "false";
        return metadata;
    }

    /// <summary>The weights and biases by the reference's names, for loading and comparing them.</summary>
    internal IEnumerable<(string Name, Tensor<T> Tensor)> NamedTensors()
    {
        string[] maps = _useAttention
            ? new[] { "attention.query_projection", "attention.key_projection", "attention.value_projection", "attention.out_projection", "conv1", "conv2" }
            : new[] { "conv1", "conv2" };
        for (int i = 0; i < maps.Length; i++)
        {
            yield return (maps[i] + ".weight", _weights[i]);
            yield return (maps[i] + ".bias", _biases[i]);
        }

        for (int i = 0; i < _gains.Count; i++)
        {
            string name = $"norm{i + 3 - _gains.Count}";
            yield return (name + ".weight", _gains[i]);
            yield return (name + ".bias", _offsets[i]);
        }
    }
}
