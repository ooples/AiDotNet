using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// The shared parts of a forecasting network that is written out after its authors' PyTorch code: weights kept in the
/// PyTorch layout under their state-dict names, PyTorch's default initializations and the operations those networks use.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// A derived network registers every weight in its constructor and reads it back by name, so replacing the tensors (a
/// copy-on-write clone, a parameter buffer's view) needs no further bookkeeping. Every operation is an engine op the
/// gradient tape records.
/// </remarks>
internal abstract partial class PublishedNetworkLayer<T> : LayerBase<T>
{
    private protected static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    private readonly List<(string Name, Tensor<T> Tensor)> _named = new();

    private protected PublishedNetworkLayer(int[] inputShape, int[] outputShape)
        : base(inputShape, outputShape)
    {
    }

    /// <summary>Every weight under its state-dict name, in registration order.</summary>
    internal IReadOnlyList<(string Name, Tensor<T> Tensor)> NamedTensors => _named;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>The constructor sizes every weight, so no input shape is needed.</summary>
    protected override bool ParametersAreConstructionSized => true;

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    #region Weights

    private protected void Register(string name, Tensor<T> tensor)
    {
        RegisterTrainableParameter(tensor, PersistentTensorRole.Weights);
        _named.Add((name, tensor));
    }

    /// <summary>The weight registered under <paramref name="name"/>.</summary>
    private protected Tensor<T> Weight(string name)
    {
        foreach (var (key, tensor) in _named)
            if (string.Equals(key, name, StringComparison.Ordinal)) return tensor;
        throw new InvalidOperationException($"{GetType().Name} has no weight '{name}'.");
    }

    /// <inheritdoc />
    public override void SetTrainableParameters(IReadOnlyList<Tensor<T>> parameters)
    {
        var previous = GetTrainableParameters().ToArray();
        base.SetTrainableParameters(parameters);
        if (previous.Length != parameters.Count) return;
        for (int i = 0; i < _named.Count; i++)
        {
            for (int j = 0; j < previous.Length; j++)
            {
                if (!ReferenceEquals(previous[j], _named[i].Tensor)) continue;
                _named[i] = (_named[i].Name, parameters[j]);
                break;
            }
        }
    }

    // torch.nn.Linear and Conv1d's default initialization: weight and bias uniform in +-1/sqrt(fan_in).
    private protected void RegisterLinear(string name, int inputs, int outputs, bool bias = true)
    {
        Register(name + ".weight", Uniform(new[] { outputs, inputs }, 1.0 / Math.Sqrt(inputs)));
        if (bias) Register(name + ".bias", Uniform(new[] { outputs }, 1.0 / Math.Sqrt(inputs)));
    }

    private protected void RegisterLayerNorm(string name, int size)
    {
        Register(name + ".weight", Filled(new[] { size }, 1.0));
        Register(name + ".bias", Filled(new[] { size }, 0.0));
    }

    private protected static Tensor<T> FromValues(double[] values, params int[] shape) => new Tensor<double>(values, shape).Cast<T>();

    private protected static int Count(int[] shape) => shape.Aggregate(1, (product, size) => product * size);

    private protected static Tensor<T> Filled(int[] shape, double value) => FromValues(Enumerable.Repeat(value, Count(shape)).ToArray(), shape);

    private protected static Tensor<T> Uniform(int[] shape, double bound)
    {
        var random = LayerInitializationSeedScope.NextRandom();
        var values = new double[Count(shape)];
        for (int i = 0; i < values.Length; i++) values[i] = ((random.NextDouble() * 2.0) - 1.0) * bound;
        return FromValues(values, shape);
    }

    private protected static Tensor<T> Gaussian(int[] shape, double deviation)
    {
        var random = LayerInitializationSeedScope.NextRandom();
        var values = new double[Count(shape)];
        for (int i = 0; i < values.Length; i++) values[i] = random.NextGaussian() * deviation;
        return FromValues(values, shape);
    }

    #endregion

    #region Seeding

    [Scratch]
    private bool _initializedWithoutSeed;

    [Scratch]
    private long _unseededInitFingerprint;

    /// <summary>A network with this one's configuration, whose fresh weights a seed assigned after construction copies.</summary>
    private protected abstract PublishedNetworkLayer<T> CreateTwin();

    private Tensor<T>[] InitializedTensors() => _named.Select(entry => entry.Tensor).ToArray();

    /// <summary>Called at the end of the derived constructor: records an initialization that ran without a seed.</summary>
    private protected void NoteConstructorInitialization()
    {
        if (RandomSeed.HasValue && !RandomSeedCameFromConstructionScope) return;
        _initializedWithoutSeed = true;
        _unseededInitFingerprint = ComputeParameterFingerprint(InitializedTensors());
    }

    /// <inheritdoc />
    /// <remarks>
    /// The weights are drawn in the constructor; a seed assigned afterwards redoes that draw, as FedformerNetwork does.
    /// Weights that were trained, loaded or set since are left alone.
    /// </remarks>
    protected override void OnRandomSeedAssigned()
    {
        if (!_initializedWithoutSeed) return;
        _initializedWithoutSeed = false;
        if (!RandomSeed.HasValue) return;

        var ours = InitializedTensors();
        if (ComputeParameterFingerprint(ours) != _unseededInitFingerprint) return;

        var capturedScope = LayerInitializationSeedScope.CaptureScope();
        try
        {
            LayerInitializationSeedScope.ResumeSequence(RandomHelper.CreateSeededRandom(RandomSeed.Value));
            var theirs = CreateTwin().InitializedTensors();
            if (theirs.Length != ours.Length) return;
            for (int i = 0; i < ours.Length; i++)
                if (ours[i].Length != theirs[i].Length) return;
            for (int i = 0; i < ours.Length; i++)
                theirs[i].AsSpan().CopyTo(ours[i].AsWritableSpan());
        }
        finally
        {
            LayerInitializationSeedScope.RestoreScope(capturedScope);
        }
    }

    #endregion

    #region Operations

    // x [..., in] times a PyTorch [out, in] weight plus its bias, over the last axis.
    private protected Tensor<T> Linear(Tensor<T> x, string name, bool bias = true)
        => Affine(x, Engine.TensorPermute(Weight(name + ".weight"), new[] { 1, 0 }), bias ? Weight(name + ".bias") : null);

    // x [..., in] times an [in, out] matrix plus a bias, over the last axis.
    private protected Tensor<T> Affine(Tensor<T> x, Tensor<T> matrix, Tensor<T>? bias)
    {
        int inputs = matrix.Shape[0], outputs = matrix.Shape[1], rows = x.Length / inputs;
        var y = Engine.TensorMatMul(Engine.Reshape(x, new[] { rows, inputs }), matrix);
        if (bias is not null)
            y = Engine.TensorAdd(y, Engine.TensorBroadcastTo(Engine.Reshape(bias, new[] { 1, outputs }), new[] { rows, outputs }));
        var shape = x.Shape.ToArray();
        shape[shape.Length - 1] = outputs;
        return Engine.Reshape(y, shape);
    }

    private protected Tensor<T> LayerNormalize(Tensor<T> x, string name)
        => Engine.LayerNorm(x, Weight(name + ".weight"), Weight(name + ".bias"), 1e-5, out _, out _);

    // F.gelu: 0.5 x (1 + erf(x / sqrt 2)).
    private protected Tensor<T> Gelu(Tensor<T> x) => Engine.TensorMultiply(Engine.TensorMultiplyScalar(x, Ops.FromDouble(0.5)),
        Engine.TensorAddScalar(Engine.TensorErf(Engine.TensorMultiplyScalar(x, Ops.FromDouble(1.0 / Math.Sqrt(2.0)))), Ops.One));

    /// <summary>
    /// Scaled dot-product attention of [B, L, d] queries over [B, S, d] keys and values split into heads;
    /// <paramref name="mask"/> [1, L, S] is added to the scores.
    /// </summary>
    private protected Tensor<T> Attend(Tensor<T> queries, Tensor<T> keys, Tensor<T> values, int heads, Tensor<T>? mask, double dropout)
    {
        int batch = queries.Shape[0], length = queries.Shape[1], width = queries.Shape[2], size = width / heads;
        Tensor<T> Split(Tensor<T> x) => Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(x, new[] { batch, x.Shape[1], heads, size }), new[] { 0, 2, 1, 3 }),
            new[] { batch * heads, x.Shape[1], size });

        var scores = Engine.TensorMultiplyScalar(
            Engine.BatchMatMul(Split(queries), Engine.TensorPermute(Split(keys), new[] { 0, 2, 1 })),
            Ops.FromDouble(1.0 / Math.Sqrt(size)));
        if (mask is not null) scores = Engine.TensorAdd(scores, Engine.TensorBroadcastTo(mask, scores.Shape.ToArray()));
        var attended = Engine.BatchMatMul(Drop(Engine.Softmax(scores, -1), dropout), Split(values));
        return Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(attended, new[] { batch, heads, length, size }), new[] { 0, 2, 1, 3 }),
            new[] { batch, length, width });
    }

    /// <summary>Steps [start, start + count) of [B, L, F].</summary>
    private protected Tensor<T> Steps(Tensor<T> x, int start, int count)
        => Engine.TensorSlice(x, new[] { 0, start, 0 }, new[] { x.Shape[0], count, x.Shape[2] });

    // nn.Dropout. The mask is drawn through CompiledStepRandom, so a compiled training plan refills it before every replay,
    // and its seed mixes the layer's RandomSeed with a call counter, so two runs at one seed drop the same elements.
    private protected Tensor<T> Drop(Tensor<T> x, double rate)
    {
        if (!IsTrainingMode || rate <= 0) return x;
        return Engine.TensorMultiply(x, AiDotNet.Training.CompiledStepRandom<T>.Draw(x._shape, mask => FillDropoutMask(mask, rate)));
    }

    private void FillDropoutMask(Tensor<T> mask, double rate)
    {
        ulong call = unchecked((ulong)System.Threading.Interlocked.Increment(ref _dropoutCalls) - 1);
        int? seed = RandomSeed.HasValue ? unchecked((int)(((uint)RandomSeed.Value * 2654435761u) ^ (uint)call)) : (int?)null;
        var drawn = Engine.TensorDropoutMask<T>(mask._shape, Ops.FromDouble(rate), Ops.FromDouble(1.0 / (1.0 - rate)), seed);
        drawn.AsSpan().CopyTo(mask.AsWritableSpan());
    }

    [Scratch]
    private long _dropoutCalls;

    #endregion
}
