using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>An affine map over the last axis whose weight and bias are separate parameters.</summary>
internal sealed class SpeechAffine<T>
{
    private readonly IEngine _engine;
    private readonly BiasFreeLinearLayer<T> _weight;
    private readonly BiasFreeLinearLayer<T>? _bias;

    /// <param name="engine">The engine.</param>
    /// <param name="layers">Receives this map's parameters.</param>
    /// <param name="inputs">The input width.</param>
    /// <param name="outputs">The output width.</param>
    /// <param name="deviation">The standard deviation of the starting weights; the bias starts at zero.</param>
    /// <param name="random">The stream of the starting weights.</param>
    /// <param name="bias">Whether to add a bias.</param>
    public SpeechAffine(IEngine engine, List<LayerBase<T>> layers, int inputs, int outputs, double deviation, Random random, bool bias = true)
    {
        _engine = engine;
        _weight = SpeechParameters<T>.Normal(layers, inputs, outputs, deviation, random);
        _bias = bias ? SpeechParameters<T>.Constant(layers, outputs, 0.0) : null;
    }

    /// <summary>Maps <c>[..., inputs]</c> to <c>[..., outputs]</c>.</summary>
    public Tensor<T> Forward(Tensor<T> x)
    {
        var y = _weight.Forward(x);
        return _bias is null ? y : _engine.TensorAdd(y, SpeechParameters<T>.Row(_engine, _bias, y));
    }
}

/// <summary>Layer normalization over the last axis with a learned gain and bias.</summary>
internal sealed class SpeechNorm<T>
{
    private const double Epsilon = 1e-5;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly BiasFreeLinearLayer<T> _gain;
    private readonly BiasFreeLinearLayer<T> _bias;

    public SpeechNorm(IEngine engine, List<LayerBase<T>> layers, int width)
    {
        _engine = engine;
        _gain = SpeechParameters<T>.Constant(layers, width, 1.0);
        _bias = SpeechParameters<T>.Constant(layers, width, 0.0);
    }

    public Tensor<T> Forward(Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        var last = new[] { shape.Length - 1 };
        var centred = _engine.TensorSubtract(x, _engine.TensorBroadcastTo(_engine.ReduceMean(x, last, true), shape));
        var variance = _engine.ReduceMean(_engine.TensorMultiply(centred, centred), last, true);
        var inverse = _engine.TensorPower(_engine.TensorAddScalar(variance, NumOps.FromDouble(Epsilon)), NumOps.FromDouble(-0.5));
        var unit = _engine.TensorMultiply(centred, _engine.TensorBroadcastTo(inverse, shape));
        return _engine.TensorAdd(_engine.TensorMultiply(unit, SpeechParameters<T>.Row(_engine, _gain, x)),
            SpeechParameters<T>.Row(_engine, _bias, x));
    }
}

/// <summary>Creates and reads the parameters of the parts in this file.</summary>
internal static class SpeechParameters<T>
{
    /// <summary>A <c>[rows, columns]</c> parameter drawn from a normal distribution.</summary>
    public static BiasFreeLinearLayer<T> Normal(List<LayerBase<T>> layers, int rows, int columns, double deviation, Random random)
    {
        var holder = new BiasFreeLinearLayer<T>(rows, columns);
        holder.Reinitialize(() => deviation * StandardNormal(random));
        layers.Add(holder);
        return holder;
    }

    /// <summary>A <c>[1, width]</c> parameter with every value the same.</summary>
    public static BiasFreeLinearLayer<T> Constant(List<LayerBase<T>> layers, int width, double value)
    {
        var holder = new BiasFreeLinearLayer<T>(1, width);
        holder.Reinitialize(() => value);
        layers.Add(holder);
        return holder;
    }

    /// <summary>The parameter's tensor.</summary>
    public static Tensor<T> Read(BiasFreeLinearLayer<T> holder) => LlamaNetwork<T>.Paged(holder.Weights);

    /// <summary>A <c>[1, width]</c> parameter repeated to the shape of <paramref name="like"/>.</summary>
    public static Tensor<T> Row(IEngine engine, BiasFreeLinearLayer<T> holder, Tensor<T> like)
    {
        var shape = like.Shape.ToArray();
        var row = Enumerable.Repeat(1, shape.Length).ToArray();
        row[shape.Length - 1] = shape[shape.Length - 1];
        return engine.TensorBroadcastTo(engine.Reshape(Read(holder), row), shape);
    }

    /// <summary>The table's rows for <paramref name="ids"/>, as <c>[ids, width]</c>.</summary>
    public static Tensor<T> Look(IEngine engine, BiasFreeLinearLayer<T> table, int[] ids) =>
        engine.TensorIndexSelect(Read(table), new Tensor<int>(ids, new[] { ids.Length }), 0);

    private static double StandardNormal(Random random) =>
        Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
}

/// <summary>The keys and values an attention layer has already computed.</summary>
internal sealed class SpeechAttentionCache<T>
{
    internal Tensor<T>? Keys { get; set; }
    internal Tensor<T>? Values { get; set; }
}

/// <summary>Multi-head scaled dot-product attention.</summary>
internal sealed class SpeechAttention<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly int _heads;
    private readonly int _headWidth;
    private readonly SpeechAffine<T> _query;
    private readonly SpeechAffine<T> _key;
    private readonly SpeechAffine<T> _value;
    private readonly SpeechAffine<T> _output;

    public SpeechAttention(IEngine engine, List<LayerBase<T>> layers, int width, int heads, double deviation, double outputDeviation, Random random)
    {
        if (heads <= 0 || width % heads != 0)
            throw new ArgumentException($"The width {width} can't be split into {heads} heads.", nameof(heads));
        _engine = engine;
        _heads = heads;
        _headWidth = width / heads;
        _query = new SpeechAffine<T>(engine, layers, width, width, deviation, random);
        _key = new SpeechAffine<T>(engine, layers, width, width, deviation, random);
        _value = new SpeechAffine<T>(engine, layers, width, width, deviation, random);
        _output = new SpeechAffine<T>(engine, layers, width, width, outputDeviation, random);
    }

    /// <summary>Reads <paramref name="source"/> <c>[batch, sources, width]</c> with <paramref name="x"/> <c>[batch, length, width]</c>.</summary>
    /// <param name="x">The queries' input.</param>
    /// <param name="source">The input of the keys and values.</param>
    /// <param name="bias">Added to the scores, <c>[1, length, all keys]</c>, or null.</param>
    /// <param name="cache">Earlier keys and values, which this call extends, or null.</param>
    public Tensor<T> Forward(Tensor<T> x, Tensor<T> source, Tensor<T>? bias = null, SpeechAttentionCache<T>? cache = null)
    {
        int batch = x.Shape[0], length = x.Shape[1], width = _heads * _headWidth;
        var query = Split(_query.Forward(x));
        var key = Split(_key.Forward(source));
        var value = Split(_value.Forward(source));
        if (cache is not null)
        {
            if (cache.Keys is { } keys && cache.Values is { } values)
            {
                key = _engine.TensorConcatenate(new[] { keys, key }, 1);
                value = _engine.TensorConcatenate(new[] { values, value }, 1);
            }
            cache.Keys = key;
            cache.Values = value;
        }
        var scores = _engine.TensorMultiplyScalar(_engine.BatchMatMul(query, _engine.TensorPermute(key, new[] { 0, 2, 1 })),
            NumOps.FromDouble(1.0 / Math.Sqrt(_headWidth)));
        if (bias is not null) scores = _engine.TensorAdd(scores, _engine.TensorBroadcastTo(bias, scores.Shape.ToArray()));
        var read = _engine.BatchMatMul(_engine.Softmax(scores, axis: 2), value);
        var joined = _engine.TensorPermute(_engine.Reshape(read, new[] { batch, _heads, length, _headWidth }), new[] { 0, 2, 1, 3 });
        return _output.Forward(_engine.Reshape(joined, new[] { batch, length, width }));
    }

    // [batch, length, width] to [batch * heads, length, headWidth].
    private Tensor<T> Split(Tensor<T> x)
    {
        int batch = x.Shape[0], length = x.Shape[1];
        var heads = _engine.TensorPermute(_engine.Reshape(x, new[] { batch, length, _heads, _headWidth }), new[] { 0, 2, 1, 3 });
        return _engine.Reshape(heads, new[] { batch * _heads, length, _headWidth });
    }

    /// <summary>The bias that keeps <paramref name="length"/> new positions from reading later ones, after <paramref name="past"/> earlier ones.</summary>
    public static Tensor<T> CausalBias(int past, int length)
    {
        int total = past + length;
        var blocked = NumOps.FromDouble(-1e9);
        if (typeof(T) == typeof(Half)) blocked = NumOps.FromDouble(-6e4);
        var values = new T[length * total];
        for (int q = 0; q < length; q++)
            for (int k = 0; k < total; k++) values[q * total + k] = k > past + q ? blocked : NumOps.Zero;
        return new Tensor<T>(values, new[] { 1, length, total });
    }
}
