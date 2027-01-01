using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// What the forecasting networks written after their authors' PyTorch code share: weights kept in PyTorch's layout under
/// the reference's state-dict names, PyTorch's initializations, and the operations those networks are made of.
/// </summary>
/// <remarks>
/// Every weight is registered in the order it is added, so the parameter vector follows the reference's
/// <c>parameters()</c>. Every operation is an engine op the gradient tape records.
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal abstract partial class ForecastNetworkLayer<T> : LayerBase<T>
{
    private readonly List<(string Name, Tensor<T> Tensor)> _named = new();
    private readonly Dictionary<string, Tensor<T>> _weightByName = new(StringComparer.Ordinal);

    // How each weight was drawn: above 0 uniform within that bound, below 0 normal with that deviation, 0 a constant.
    private readonly List<double> _draws = new();

    private long _dropoutCalls;

    protected ForecastNetworkLayer(int[] inputShape, int[] outputShape)
        : base(inputShape, outputShape)
    {
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>The weights are sized by the constructor, so no input shape is needed.</summary>
    protected override bool ParametersAreConstructionSized => true;

    /// <inheritdoc />
    internal override long? StochasticDrawCounter
    {
        get => System.Threading.Interlocked.Read(ref _dropoutCalls);
        set => System.Threading.Interlocked.Exchange(ref _dropoutCalls, value ?? 0L);
    }

    /// <summary>
    /// The horizon a network forecasts: the options' <paramref name="predictionHorizon"/>, unless the architecture states an
    /// output size that is neither that horizon, the number of features nor their product, which is then the horizon.
    /// </summary>
    internal static int HorizonFor(NeuralNetworkArchitecture<T> architecture, int predictionHorizon, int features)
    {
        int stated = architecture.OutputSize;
        return stated <= 0 || stated == predictionHorizon || stated == features || stated == predictionHorizon * features
            ? predictionHorizon
            : stated;
    }

    /// <summary>Every weight under its reference state-dict name, in the order of the parameter vector.</summary>
    internal IReadOnlyList<(string Name, Tensor<T> Tensor)> NamedTensors => _named;

    /// <summary>The reference's name of every tensor in the flat parameter vector, saved state included, in its order.</summary>
    internal virtual IEnumerable<string> StateNames => _named.Select(entry => entry.Name);

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    /// <inheritdoc />
    /// <remarks>
    /// The networks read their weights by name, which the base class's field rebinding cannot reach; a replaced tensor
    /// (a copy-on-write clone's shared storage, a parameter buffer's view) replaces its entry here.
    /// </remarks>
    public override void SetTrainableParameters(IReadOnlyList<Tensor<T>> parameters)
    {
        var previous = GetTrainableParameters().ToArray();
        base.SetTrainableParameters(parameters);
        if (previous.Length != parameters.Count) return;
        for (int i = 0; i < _named.Count; i++)
            for (int j = 0; j < previous.Length; j++)
                if (ReferenceEquals(previous[j], _named[i].Tensor))
                {
                    _named[i] = (_named[i].Name, parameters[j]);
                    _weightByName[_named[i].Name] = parameters[j];
                    break;
                }
    }

    /// <summary>Redraws weights a constructor drew without a seed, once the model assigns one.</summary>
    protected override void OnRandomSeedAssigned()
    {
        var tensors = _named.Select(entry => entry.Tensor).ToArray();
        if (tensors.Length == 0 || !TryBeginSeededReinitialization(tensors, out var stream)) return;
        for (int i = 0; i < tensors.Length; i++)
            if (_draws[i] != 0)
                Draw(stream, tensors[i].Shape.ToArray(), _draws[i]).AsSpan().CopyTo(tensors[i].AsWritableSpan());
        CompleteSeededReinitialization(tensors);
    }

    /// <summary>Ends construction: every weight has been added.</summary>
    protected void CompleteConstruction() => NoteConstructorInitialization(_named.Select(entry => entry.Tensor).ToArray());

    /// <summary>The weight registered under <paramref name="name"/>.</summary>
    protected Tensor<T> Weight(string name)
    {
        if (_weightByName.TryGetValue(name, out var tensor))
            return tensor;
        throw new InvalidOperationException($"{GetType().Name} has no weight named '{name}'.");
    }

    /// <summary>Adds a weight drawn uniformly within plus or minus <paramref name="bound"/>.</summary>
    protected void AddUniform(string name, int[] shape, double bound) => Add(name, Draw(Random, shape, bound), bound);

    /// <summary>Adds a weight drawn from a normal distribution of mean 0 and the given standard deviation.</summary>
    protected void AddNormal(string name, int[] shape, double deviation) => Add(name, Draw(Random, shape, -deviation), -deviation);

    /// <summary>Adds a weight whose every value is <paramref name="value"/>.</summary>
    protected void AddConstant(string name, int[] shape, double value)
    {
        var tensor = new Tensor<T>(shape);
        tensor.Fill(NumOps.FromDouble(value));
        Add(name, tensor, 0);
    }

    /// <summary>nn.Linear ([out, in] weight and bias), or a Conv1d of kernel 1, with PyTorch's default initialization.</summary>
    protected void AddLinear(string name, int inFeatures, int outFeatures, bool bias = true)
    {
        double bound = 1.0 / Math.Sqrt(inFeatures);
        AddUniform(name + ".weight", new[] { outFeatures, inFeatures }, bound);
        if (bias) AddUniform(name + ".bias", new[] { outFeatures }, bound);
    }

    /// <summary>nn.LayerNorm over the last axis.</summary>
    protected void AddLayerNorm(string name, int features)
    {
        AddConstant(name + ".weight", new[] { features }, 1);
        AddConstant(name + ".bias", new[] { features }, 0);
    }

    private void Add(string name, Tensor<T> tensor, double draw)
    {
        RegisterTrainableParameter(tensor, PersistentTensorRole.Weights);
        _named.Add((name, tensor));
        _weightByName[name] = tensor;
        _draws.Add(draw);
    }

    private static Tensor<T> Draw(Random random, int[] shape, double draw)
    {
        int count = 1;
        foreach (int d in shape) count *= d;
        var values = new double[count];
        for (int i = 0; i < count; i++)
            values[i] = draw > 0 ? (2.0 * random.NextDouble() - 1.0) * draw : random.NextGaussian() * -draw;
        return new Tensor<double>(values, shape).Cast<T>();
    }

    /// <summary>nn.Dropout: inverted dropout in training mode only.</summary>
    /// <remarks>
    /// The mask is drawn through CompiledStepRandom, so a compiled training plan refills it before every replay instead
    /// of reusing the traced step's mask.
    /// </remarks>
    protected Tensor<T> Drop(Tensor<T> x, double rate)
    {
        if (!IsTrainingMode || rate <= 0) return x;
        var mask = AiDotNet.Training.CompiledStepRandom<T>.Draw(x._shape, target => FillDropoutMask(target, rate));
        return Engine.TensorMultiply(x, mask);
    }

    private void FillDropoutMask(Tensor<T> mask, double rate)
    {
        ulong call = unchecked((ulong)System.Threading.Interlocked.Increment(ref _dropoutCalls) - 1);
        var drawn = Engine.TensorDropoutMask<T>(
            mask._shape, NumOps.FromDouble(rate), NumOps.FromDouble(1.0 / (1.0 - rate)), StochasticDrawSeed(call));
        drawn.AsSpan().CopyTo(mask.AsWritableSpan());
    }

    /// <summary>The linear map <paramref name="name"/> over the last axis of <paramref name="x"/>.</summary>
    protected Tensor<T> Linear(Tensor<T> x, string name, bool bias = true)
    {
        var weight = Weight(name + ".weight");
        int inFeatures = weight.Shape[1], outFeatures = weight.Shape[0];
        int rows = x.Length / inFeatures;
        var y = Engine.TensorMatMul(Engine.Reshape(x, new[] { rows, inFeatures }), Engine.TensorPermute(weight, new[] { 1, 0 }));
        if (bias)
            y = Engine.TensorAdd(y, Engine.Reshape(Weight(name + ".bias"), new[] { 1, outFeatures }));
        var shape = x.Shape.ToArray();
        shape[shape.Length - 1] = outFeatures;
        return Engine.Reshape(y, shape);
    }

    /// <summary>nn.LayerNorm over the last axis, epsilon 1e-5.</summary>
    protected Tensor<T> Norm(Tensor<T> x, string name) =>
        Engine.LayerNorm(x, Weight(name + ".weight"), Weight(name + ".bias"), 1e-5, out _, out _);

    /// <summary>PyTorch's default GELU, x times the normal distribution function, not its tanh approximation.</summary>
    protected Tensor<T> Gelu(Tensor<T> x) => ActivationHelper.ExactGelu(x, Engine);

    /// <summary>Adds the four projections of an attention layer, each a biased linear map of the model width.</summary>
    protected void AddAttention(string prefix, int width, string[] projections)
    {
        foreach (string projection in projections) AddLinear(prefix + projection, width, width);
    }

    /// <summary>The projection names of the thuml and Crossformer <c>AttentionLayer</c>.</summary>
    protected static string[] AttentionLayerProjections => new[] { "query_projection", "key_projection", "value_projection", "out_projection" };

    /// <summary>
    /// Multi-head attention of <paramref name="queries"/> [B, L, d] over <paramref name="keys"/> [B, S, d], with dropout on
    /// the attention weights. <paramref name="previousScores"/> are added to the scores before the softmax (RealFormer's
    /// residual attention); the scores used are returned.
    /// </summary>
    protected (Tensor<T> Output, Tensor<T> Scores) Attend(Tensor<T> queries, Tensor<T> keys, string prefix, string[] projections,
        int heads, double dropout, Tensor<T>? previousScores = null)
    {
        int batch = queries.Shape[0], length = queries.Shape[1], source = keys.Shape[1], width = queries.Shape[2];
        int headWidth = width / heads;

        // [B, steps, d] -> [B, steps, H, E] -> [B * H, steps, E].
        Tensor<T> Split(Tensor<T> x, int steps) => Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(x, new[] { batch, steps, heads, headWidth }), new[] { 0, 2, 1, 3 }),
            new[] { batch * heads, steps, headWidth });

        var q = Split(Linear(queries, prefix + projections[0]), length);
        var k = Split(Linear(keys, prefix + projections[1]), source);
        var v = Split(Linear(keys, prefix + projections[2]), source);
        var scores = Engine.TensorMultiplyScalar(
            Engine.BatchMatMul(q, Engine.TensorPermute(k, new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(headWidth)));
        if (previousScores is not null) scores = Engine.TensorAdd(scores, previousScores);
        var attended = Engine.BatchMatMul(Drop(Engine.Softmax(scores, -1), dropout), v);
        var merged = Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(attended, new[] { batch, heads, length, headWidth }), new[] { 0, 2, 1, 3 }),
            new[] { batch, length, width });
        return (Linear(merged, prefix + projections[3]), scores);
    }
}
