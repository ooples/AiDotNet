using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// Base of the forecasting networks that restate a published PyTorch implementation as one layer: every weight is kept
/// in PyTorch's layout under its state-dict name, and every operation is an engine op the gradient tape records.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal abstract class PublishedForecastNetwork<T> : LayerBase<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    // Added to the score of a hidden position; its softmax weight is then exactly zero.
    private static readonly double HiddenScore = typeof(T) == typeof(Half) ? -24576.0 : -1e9;

    private readonly List<(string Name, Tensor<T> Tensor)> _named = new();
    private readonly Dictionary<string, int> _index = new(StringComparer.Ordinal);

    protected PublishedForecastNetwork(int[] inputShape, int[] outputShape) : base(inputShape, outputShape)
    {
    }

    /// <summary>Every weight under its state-dict name, in registration order (the order of the parameter vector).</summary>
    internal IReadOnlyList<(string Name, Tensor<T> Tensor)> NamedTensors => _named;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public override void ResetState()
    {
    }

    /// <summary>The same network built anew, for redoing the initial draw from a seed assigned after construction.</summary>
    private protected abstract PublishedForecastNetwork<T> Rebuild();

    /// <summary>The weight registered as <paramref name="name"/>.</summary>
    private protected Tensor<T> Weight(string name) => _named[_index[name]].Tensor;

    private protected bool HasWeight(string name) => _index.ContainsKey(name);

    private protected void Register(string name, Tensor<T> tensor)
    {
        RegisterTrainableParameter(tensor, PersistentTensorRole.Weights);
        _index.Add(name, _named.Count);
        _named.Add((name, tensor));
    }

    private Tensor<T>[] Tensors()
    {
        var tensors = new Tensor<T>[_named.Count];
        for (int i = 0; i < tensors.Length; i++) tensors[i] = _named[i].Tensor;
        return tensors;
    }

    /// <summary>To be called at the end of the derived constructor.</summary>
    private protected void CompleteConstruction() => NoteConstructorInitialization(Tensors());

    /// <inheritdoc />
    /// <remarks>Redoes the constructor's draw when the weights are still untouched, as FEDformer's network does.</remarks>
    protected override void OnRandomSeedAssigned()
    {
        // The base constructor assigns a seed before the derived constructor has registered any weight.
        if (_named.Count == 0) return;
        var ours = Tensors();
        if (!TryBeginSeededReinitialization(ours, out var stream)) return;

        var scope = LayerInitializationSeedScope.CaptureScope();
        try
        {
            LayerInitializationSeedScope.ResumeSequence(stream);
            var theirs = Rebuild().Tensors();
            for (int i = 0; i < ours.Length; i++) theirs[i].AsSpan().CopyTo(ours[i].AsWritableSpan());
        }
        finally
        {
            LayerInitializationSeedScope.RestoreScope(scope);
        }

        CompleteSeededReinitialization(ours);
    }

    /// <inheritdoc />
    /// <remarks>The forward reads the weights by name, so a replaced tensor must replace the named one as well.</remarks>
    public override void SetTrainableParameters(IReadOnlyList<Tensor<T>> parameters)
    {
        var previous = GetTrainableParameters().ToArray();
        base.SetTrainableParameters(parameters);
        if (previous.Length != parameters.Count) return;
        for (int n = 0; n < _named.Count; n++)
            for (int i = 0; i < previous.Length; i++)
                if (ReferenceEquals(previous[i], _named[n].Tensor))
                {
                    _named[n] = (_named[n].Name, parameters[i]);
                    break;
                }
    }

    // ---- initial values ----

    private protected static Tensor<T> Normal(double std, params int[] shape)
    {
        var random = LayerInitializationSeedScope.NextRandom();
        return Drawn(shape, () => random.NextGaussian() * std);
    }

    /// <summary>torch.nn.Linear's default: uniform in +-1/sqrt(fanIn), for the weight and the bias.</summary>
    private protected static Tensor<T> Uniform(int fanIn, params int[] shape)
    {
        var random = LayerInitializationSeedScope.NextRandom();
        double bound = 1.0 / Math.Sqrt(fanIn);
        return Drawn(shape, () => (random.NextDouble() * 2 - 1) * bound);
    }

    private static Tensor<T> Drawn(int[] shape, Func<double> draw)
    {
        var values = new double[shape.Aggregate(1, (product, size) => product * size)];
        for (int i = 0; i < values.Length; i++) values[i] = draw();
        return new Tensor<double>(values, shape).Cast<T>();
    }

    private protected static Tensor<T> Ones(params int[] shape)
    {
        var tensor = new Tensor<T>(shape);
        tensor.Fill(Ops.One);
        return tensor;
    }

    // ---- operations ----

    private protected static T Number(double value) => Ops.FromDouble(value);

    /// <summary>nn.Linear over the last axis with the weight <c>name.weight</c> [out, in] and, if there is one, the
    /// bias <c>name.bias</c>.</summary>
    private protected Tensor<T> Linear(Tensor<T> x, string name)
    {
        var weight = Weight(name + ".weight");
        int inputs = weight.Shape[1], outputs = weight.Shape[0], rows = x.Length / inputs;
        var y = Engine.TensorMatMul(Engine.Reshape(x, new[] { rows, inputs }), Engine.TensorPermute(weight, new[] { 1, 0 }));
        if (HasWeight(name + ".bias"))
            y = Engine.TensorAdd(y, Engine.TensorBroadcastTo(
                Engine.Reshape(Weight(name + ".bias"), new[] { 1, outputs }), new[] { rows, outputs }));
        var shape = x.Shape.ToArray();
        shape[shape.Length - 1] = outputs;
        return Engine.Reshape(y, shape);
    }

    /// <summary>gain * x / sqrt(mean(x^2) + epsilon) over the last axis (T5LayerNorm, LlamaRMSNorm).</summary>
    private protected Tensor<T> RmsNorm(Tensor<T> x, string gain, double epsilon)
    {
        var shape = x.Shape.ToArray();
        int width = shape[shape.Length - 1], rows = x.Length / width;
        var flat = Engine.Reshape(x, new[] { rows, width });
        var meanSquare = Engine.ReduceMean(Engine.TensorMultiply(flat, flat), new[] { 1 }, true);
        var scale = Engine.TensorSqrt(Engine.TensorAddScalar(meanSquare, Ops.FromDouble(epsilon)));
        var normed = Engine.TensorDivide(flat, Engine.TensorBroadcastTo(scale, new[] { rows, width }));
        return Engine.Reshape(Engine.TensorMultiply(normed, Engine.TensorBroadcastTo(
            Engine.Reshape(Weight(gain), new[] { 1, width }), new[] { rows, width })), shape);
    }

    /// <summary>
    /// Splits [B, S, H * D] into heads [B, H, S, D].
    /// </summary>
    private protected Tensor<T> Heads(Tensor<T> x, int batch, int length, int heads, int width) =>
        Engine.TensorPermute(Engine.Reshape(x, new[] { batch, length, heads, width }), new[] { 0, 2, 1, 3 });

    /// <summary>
    /// dropout(softmax(scale * q k^T + bias)) v for heads [B, H, S, D], joined to [B, S, H * D]. The bias broadcasts to
    /// [B, H, query length, key length].
    /// </summary>
    private protected Tensor<T> Attend(Tensor<T> q, Tensor<T> k, Tensor<T> v, double scale, Tensor<T>? bias, double dropout)
    {
        int batch = q.Shape[0], heads = q.Shape[1], length = q.Shape[2], width = v.Shape[3];
        var scores = Engine.TensorMatMul(q, Engine.TensorPermute(k, new[] { 0, 1, 3, 2 }));
        if (scale != 1.0) scores = Engine.TensorMultiplyScalar(scores, Ops.FromDouble(scale));
        if (bias is not null) scores = Engine.TensorAdd(scores, bias);
        var weights = Drop(Engine.TensorSoftmax(scores, axis: 3), dropout);
        var context = Engine.TensorMatMul(weights, v);
        return Engine.Reshape(Engine.TensorPermute(context, new[] { 0, 2, 1, 3 }), new[] { batch, length, heads * width });
    }

    /// <summary>The score bias [1, 1, S, S] that hides every later position from each query.</summary>
    private protected static Tensor<T> CausalBias(int length)
    {
        var values = new double[length * length];
        for (int i = 0; i < length; i++)
            for (int j = i + 1; j < length; j++) values[i * length + j] = HiddenScore;
        return new Tensor<double>(values, new[] { 1, 1, length, length }).Cast<T>();
    }

    /// <summary>The rotary tables cos and sin, each [1, 1, S, D], in the Hugging Face (half-split) arrangement.</summary>
    private protected static (Tensor<T> Cos, Tensor<T> Sin) RotaryTables(int length, int width, double theta)
    {
        if (width % 2 != 0) throw new ArgumentException($"Rotary positions need an even head width; got {width}.", nameof(width));
        var cos = new double[length * width];
        var sin = new double[length * width];
        for (int s = 0; s < length; s++)
            for (int d = 0; d < width / 2; d++)
            {
                double angle = s / Math.Pow(theta, 2.0 * d / width);
                cos[s * width + d] = cos[s * width + d + width / 2] = Math.Cos(angle);
                sin[s * width + d] = sin[s * width + d + width / 2] = Math.Sin(angle);
            }

        var shape = new[] { 1, 1, length, width };
        return (new Tensor<double>(cos, shape).Cast<T>(), new Tensor<double>(sin, shape).Cast<T>());
    }

    /// <summary>x cos + rotate_half(x) sin for heads [B, H, S, D].</summary>
    private protected Tensor<T> Rotate(Tensor<T> x, (Tensor<T> Cos, Tensor<T> Sin) tables)
    {
        var shape = x.Shape.ToArray();
        int half = shape[3] / 2;
        var part = new[] { shape[0], shape[1], shape[2], half };
        var first = Engine.TensorSlice(x, new[] { 0, 0, 0, 0 }, part);
        var second = Engine.TensorSlice(x, new[] { 0, 0, 0, half }, part);
        var turned = Engine.TensorConcatenate(new[] { Engine.TensorNegate(second), first }, 3);
        return Engine.TensorAdd(
            Engine.TensorMultiply(x, Engine.TensorBroadcastTo(tables.Cos, shape)),
            Engine.TensorMultiply(turned, Engine.TensorBroadcastTo(tables.Sin, shape)));
    }

    /// <summary>Inverted dropout while training; the mask is redrawn on every replay of a compiled step.</summary>
    private protected Tensor<T> Drop(Tensor<T> x, double rate) =>
        TextEncoderMath<T>.Dropout(Engine, x, TextEncoderMath<T>.TrainingDropout(IsTrainingMode, rate), Random);
}
