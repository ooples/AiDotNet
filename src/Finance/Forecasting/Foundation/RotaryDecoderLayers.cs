using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// The operations the rotary decoders share. Weights are stored <c>[in, out]</c>, the transpose of PyTorch's
/// <c>nn.Linear</c>.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal static class DecoderOps<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary><c>x W + b</c> over the last axis; the leading axes are kept.</summary>
    public static Tensor<T> Linear(Tensor<T> x, Tensor<T> weights, Tensor<T>? bias)
    {
        int width = weights.Shape[0], output = weights.Shape[1];
        int rows = x.Length / width;
        var projected = Engine.TensorMatMul(Engine.Reshape(x, new[] { rows, width }), weights);
        if (bias is not null) projected = Engine.TensorAdd(projected, Engine.Reshape(bias, new[] { 1, output }));
        var shape = x.Shape.ToArray();
        shape[shape.Length - 1] = output;
        return Engine.Reshape(projected, shape);
    }

    public static Tensor<T> Normal(int[] shape, double standardDeviation, Random random)
    {
        var result = new Tensor<T>(shape);
        SeededNoiseTensors.WriteStandardNormal(result.AsWritableSpan(), random, standardDeviation);
        return result;
    }

    /// <summary>PyTorch's default for a linear layer's weight and bias: uniform within 1 / sqrt(inputs) of zero.</summary>
    [AiDotNet.Attributes.ScalarKernel("Fills a parameter once, at construction, from a sequential random stream.")]
    public static void FillFanInUniform(Tensor<T> parameter, int inputs, Random random)
    {
        double bound = 1.0 / Math.Sqrt(inputs);
        var values = parameter.AsWritableSpan();
        for (int i = 0; i < values.Length; i++) values[i] = NumOps.FromDouble((2.0 * random.NextDouble() - 1.0) * bound);
    }

    public static Tensor<T> FanInUniform(int[] shape, int inputs, Random random)
    {
        var result = new Tensor<T>(shape);
        FillFanInUniform(result, inputs, random);
        return result;
    }

    public static Tensor<T> Constant(int[] shape, double value)
    {
        var result = new Tensor<T>(shape);
        result.AsWritableSpan().Fill(NumOps.FromDouble(value));
        return result;
    }
}

/// <summary>
/// Position tables of one sequence length: the rotary cosines and sines <c>[1, length, headDimension]</c> and the causal
/// mask <c>[1, length, length]</c>.
/// </summary>
/// <remarks>
/// Pairs dimension i with dimension i + headDimension / 2, as the Hugging Face and Kronos code does. The library's own
/// rotary layer pairs neighbors, which would need the released weights reordered.
/// </remarks>
internal sealed class RotaryTables<T>
{
    private RotaryTables(int length, Tensor<T> cos, Tensor<T> sin, Tensor<T> mask)
    {
        Length = length;
        Cos = cos;
        Sin = sin;
        CausalMask = mask;
    }

    public int Length { get; }

    public Tensor<T> Cos { get; }

    public Tensor<T> Sin { get; }

    public Tensor<T> CausalMask { get; }

    /// <summary>Builds the tables outside any step's memory arena, because a layer keeps them between steps.</summary>
    [AiDotNet.Attributes.ScalarKernel("Fills small position tables once per sequence length; the cosine and sine calls dominate.")]
    public static RotaryTables<T> Build(int length, int headDimension)
    {
        using var arena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGrad = new NoGradScope<T>();
        var ops = MathHelper.GetNumericOperations<T>();
        int half = headDimension / 2;
        var cos = new Tensor<T>(new[] { 1, length, headDimension });
        var sin = new Tensor<T>(new[] { 1, length, headDimension });
        var mask = new Tensor<T>(new[] { 1, length, length });
        var c = cos.AsWritableSpan();
        var s = sin.AsWritableSpan();
        var m = mask.AsWritableSpan();
        for (int position = 0; position < length; position++)
        {
            for (int i = 0; i < half; i++)
            {
                double angle = position * Math.Pow(10000.0, -2.0 * i / headDimension);
                int slot = position * headDimension + i;
                c[slot] = c[slot + half] = ops.FromDouble(Math.Cos(angle));
                s[slot] = s[slot + half] = ops.FromDouble(Math.Sin(angle));
            }

            m.Slice(position * length, position + 1).Fill(ops.Zero);
            m.Slice(position * length + position + 1, length - position - 1).Fill(ops.FromDouble(double.NegativeInfinity));
        }

        return new RotaryTables<T>(length, cos, sin, mask);
    }

    /// <summary>Rotates <c>[rows, length, headDimension]</c> by position.</summary>
    public Tensor<T> Rotate(Tensor<T> x, int first = 0)
    {
        var engine = AiDotNetEngine.Current;
        int steps = x.Shape[1], half = x.Shape[2] / 2;
        bool whole = steps == Length;
        var cos = whole ? Cos : engine.TensorNarrow(Cos, 1, first, steps).Contiguous();
        var sin = whole ? Sin : engine.TensorNarrow(Sin, 1, first, steps).Contiguous();
        var turned = engine.TensorConcatenate(new[]
        {
            engine.TensorNegate(engine.TensorNarrow(x, 2, half, half)),
            engine.TensorNarrow(x, 2, 0, half),
        }, 2);
        return engine.TensorAdd(engine.TensorMultiply(x, cos), engine.TensorMultiply(turned, sin));
    }

    /// <summary>
    /// The causal mask of <paramref name="steps"/> positions that follow <paramref name="first"/> earlier ones,
    /// <c>[1, steps, first + steps]</c>.
    /// </summary>
    public Tensor<T> MaskOf(int steps, int first = 0)
    {
        if (steps == Length) return CausalMask;
        var engine = AiDotNetEngine.Current;
        return engine.TensorNarrow(engine.TensorNarrow(CausalMask, 1, first, steps), 2, 0, first + steps).Contiguous();
    }
}

/// <summary>
/// Multi-head attention with rotary positions, for self-attention and for queries from another sequence.
/// </summary>
/// <remarks>Shared by Sundial (no output bias) and Kronos (every bias, output dropout).</remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, HasTrainingMode = true, TestInputShape = "2, 5, 8", TestConstructorArgs = "8, 2, true, 0.0, 0.0")]
[ElementWiseShape(Note = "Self-attention maps [batch, length, modelDimension] to the same shape.")]
[AutoParameters]
internal sealed partial class RotaryAttentionLayer<T> : LayerBase<T>
{
    private readonly int _modelDimension;
    private readonly int _numHeads;
    private readonly bool _outputBias;
    private readonly double _attentionDropout;
    private readonly double _outputDropout;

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
    // One list entry when the output projection has a bias, none otherwise.
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly List<Tensor<T>> _outputBiases = new();

    private readonly DropoutLayer<T> _weightDropoutLayer;
    private readonly DropoutLayer<T> _outputDropoutLayer;

    [Scratch]
    private volatile RotaryTables<T>? _tables;

    public override bool SupportsTraining => true;

    protected override bool ParametersAreConstructionSized => true;

    public RotaryAttentionLayer(
        [LayerState] int modelDimension,
        [LayerState] int numHeads,
        [LayerState] bool outputBias,
        [LayerState] double attentionDropout,
        [LayerState] double outputDropout)
        : base(new[] { -1, modelDimension }, new[] { -1, modelDimension })
    {
        if (modelDimension <= 0) throw new ArgumentOutOfRangeException(nameof(modelDimension));
        if (numHeads <= 0 || modelDimension % numHeads != 0 || modelDimension / numHeads % 2 != 0)
            throw new ArgumentException(
                $"The width ({modelDimension}) divided by the number of heads ({numHeads}) must be a whole, even number, "
                + "because rotary positions turn pairs of values.", nameof(numHeads));
        _modelDimension = modelDimension;
        _numHeads = numHeads;
        _outputBias = outputBias;
        _attentionDropout = attentionDropout;
        _outputDropout = outputDropout;

        _queryWeights = new Tensor<T>(new[] { modelDimension, modelDimension });
        _keyWeights = new Tensor<T>(new[] { modelDimension, modelDimension });
        _valueWeights = new Tensor<T>(new[] { modelDimension, modelDimension });
        _outputWeights = new Tensor<T>(new[] { modelDimension, modelDimension });
        _queryBias = new Tensor<T>(new[] { modelDimension });
        _keyBias = new Tensor<T>(new[] { modelDimension });
        _valueBias = new Tensor<T>(new[] { modelDimension });
        if (outputBias) _outputBiases.Add(new Tensor<T>(new[] { modelDimension }));
        InitializeNormal(0.02);

        _weightDropoutLayer = new DropoutLayer<T>(attentionDropout);
        _outputDropoutLayer = new DropoutLayer<T>(outputDropout);
        RegisterSubLayer(_weightDropoutLayer);
        RegisterSubLayer(_outputDropoutLayer);
    }

    /// <summary>Draws every weight from a normal distribution and clears the biases.</summary>
    internal void InitializeNormal(double standardDeviation)
    {
        foreach (var weights in new[] { _queryWeights, _keyWeights, _valueWeights, _outputWeights })
            SeededNoiseTensors.WriteStandardNormal(weights.AsWritableSpan(), Random, standardDeviation);
    }

    /// <summary>Draws every weight and bias as PyTorch's linear layer does by default.</summary>
    internal void InitializeFanInUniform()
    {
        foreach (var parameter in ReferenceParameters())
            DecoderOps<T>.FillFanInUniform(parameter, _modelDimension, Random);
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Attend(input, input, rotate: true, causal: true);

    /// <summary>Attention of <paramref name="queries"/> [B, L, d] over <paramref name="context"/> [B, S, d].</summary>
    internal Tensor<T> Attend(Tensor<T> queries, Tensor<T> context, bool rotate, bool causal)
    {
        if (queries.Rank != 3 || context.Rank != 3)
            throw new ArgumentException($"Attention expects [batch, length, {_modelDimension}] tensors.");
        int length = queries.Shape[1];
        if ((rotate || causal) && length != context.Shape[1])
            throw new ArgumentException("Rotary and causal attention need as many queries as keys.");
        RotaryTables<T>? tables = null;
        if (rotate || causal)
        {
            tables = _tables;
            if (tables is null || tables.Length != length)
                _tables = tables = RotaryTables<T>.Build(length, _modelDimension / _numHeads);
        }

        var rotary = rotate ? tables : null;
        var (keys, values) = KeysAndValues(context, rotary, 0);
        return Read(queries, keys, values, rotary, 0, causal ? tables?.CausalMask : null);
    }

    /// <summary>
    /// Causal rotary self-attention of the positions that follow the cached ones. The result equals the last rows of
    /// <see cref="Attend"/> over the whole sequence.
    /// </summary>
    internal Tensor<T> Continue(Tensor<T> input, RotaryTables<T> tables, AttentionCache<T> cache)
    {
        int first = cache.Length, length = input.Shape[1];
        Remember(input, tables, cache);
        // One new position may read everything before it, so it needs no mask.
        return Read(input, cache.Keys, cache.Values, tables, first, length > 1 ? tables.MaskOf(length, first) : null);
    }

    /// <summary>Adds the keys and values of <paramref name="context"/> to the cache; no rotation when the tables are null.</summary>
    internal void Remember(Tensor<T> context, RotaryTables<T>? tables, AttentionCache<T> cache)
    {
        var (keys, values) = KeysAndValues(context, tables, cache.Length);
        cache.Append(keys, values);
    }

    /// <summary>Attends from <paramref name="queries"/> to everything in the cache, without positions or a mask.</summary>
    internal Tensor<T> Recall(Tensor<T> queries, AttentionCache<T> cache) => Read(queries, cache.Keys, cache.Values, null, 0, null);

    private Tensor<T> Heads(Tensor<T> x, Tensor<T> weights, Tensor<T> bias)
    {
        int batch = x.Shape[0], steps = x.Shape[1], headDimension = _modelDimension / _numHeads;
        return Engine.Reshape(
            Engine.TensorPermute(
                Engine.Reshape(DecoderOps<T>.Linear(x, weights, bias), new[] { batch, steps, _numHeads, headDimension }),
                new[] { 0, 2, 1, 3 }),
            new[] { batch * _numHeads, steps, headDimension });
    }

    private (Tensor<T> Keys, Tensor<T> Values) KeysAndValues(Tensor<T> context, RotaryTables<T>? tables, int first)
    {
        var keys = Heads(context, _keyWeights, _keyBias);
        return (tables is null ? keys : tables.Rotate(keys, first), Heads(context, _valueWeights, _valueBias));
    }

    private Tensor<T> Read(
        Tensor<T> queries, Tensor<T> keys, Tensor<T> values, RotaryTables<T>? tables, int first, Tensor<T>? mask)
    {
        int batch = queries.Shape[0], length = queries.Shape[1], headDimension = _modelDimension / _numHeads;
        var q = Heads(queries, _queryWeights, _queryBias);
        if (tables is not null) q = tables.Rotate(q, first);
        var scores = Engine.TensorMultiplyScalar(
            Engine.TensorBatchMatMul(q, Engine.TensorPermute(keys, new[] { 0, 2, 1 })),
            NumOps.FromDouble(1.0 / Math.Sqrt(headDimension)));
        if (mask is not null) scores = Engine.TensorAdd(scores, mask);

        var weights = _weightDropoutLayer.Forward(Engine.Softmax(scores, -1));
        var attended = Engine.Reshape(
            Engine.TensorPermute(
                Engine.Reshape(Engine.TensorBatchMatMul(weights, values), new[] { batch, _numHeads, length, headDimension }),
                new[] { 0, 2, 1, 3 }),
            new[] { batch, length, _modelDimension });
        return _outputDropoutLayer.Forward(
            DecoderOps<T>.Linear(attended, _outputWeights, _outputBias ? _outputBiases[0] : null));
    }

    public override void ResetState()
    {
        _weightDropoutLayer.ResetState();
        _outputDropoutLayer.ResetState();
    }

    /// <summary>The parameters in PyTorch's order: q, k, v and o projections, each weight then bias.</summary>
    internal IEnumerable<Tensor<T>> ReferenceParameters()
    {
        yield return _queryWeights;
        yield return _queryBias;
        yield return _keyWeights;
        yield return _keyBias;
        yield return _valueWeights;
        yield return _valueBias;
        yield return _outputWeights;
        foreach (var bias in _outputBiases) yield return bias;
    }
}

/// <summary>
/// A decoder block: causal rotary attention, then a gated SiLU feed-forward network, each with a residual.
/// </summary>
/// <remarks>
/// Sundial and Timer normalize with LayerNorm and Kronos with RMSNorm, all with epsilon 1e-5: before each sublayer in Sundial
/// and Kronos, and after its residual in Timer. The feed-forward projections have no bias in any of them.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, HasTrainingMode = true, TestInputShape = "2, 5, 8", TestConstructorArgs = "8, 2, 16, true, 0.0, 0.0")]
[ElementWiseShape(Note = "Both sublayers are residual, so [batch, length, modelDimension] keeps its shape.")]
[AutoParameters]
internal sealed partial class RotaryDecoderBlockLayer<T> : LayerBase<T>
{
    internal const double NormEpsilon = 1e-5;

    private readonly int _modelDimension;
    private readonly int _numHeads;
    private readonly int _feedForwardDimension;
    private readonly bool _rootMeanSquareNorm;
    private readonly double _attentionDropout;
    private readonly double _residualDropout;
    private readonly bool _normalizeAfter;

    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _attentionNormScale;
    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _feedForwardNormScale;
    // The two LayerNorm shifts; empty for RMSNorm.
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly List<Tensor<T>> _normShifts = new();
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _gateWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _upWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _downWeights;

    private readonly RotaryAttentionLayer<T> _attention;
    private readonly DropoutLayer<T> _feedForwardDropoutLayer;

    public override bool SupportsTraining => true;

    protected override bool ParametersAreConstructionSized => true;

    /// <param name="modelDimension">The model width.</param>
    /// <param name="numHeads">Attention heads.</param>
    /// <param name="feedForwardDimension">The inner width of the feed-forward network.</param>
    /// <param name="rootMeanSquareNorm">Kronos' block: RMSNorm and a biased attention output. False is Sundial's block.</param>
    /// <param name="attentionDropout">Dropout on the attention weights.</param>
    /// <param name="residualDropout">Dropout on the output of both sublayers.</param>
    /// <param name="normalizeAfter">Timer's block: normalizes each residual sum instead of each sublayer's input.</param>
    public RotaryDecoderBlockLayer(
        [LayerState] int modelDimension,
        [LayerState] int numHeads,
        [LayerState] int feedForwardDimension,
        [LayerState] bool rootMeanSquareNorm,
        [LayerState] double attentionDropout,
        [LayerState] double residualDropout,
        [LayerState] bool normalizeAfter = false)
        : base(new[] { -1, modelDimension }, new[] { -1, modelDimension })
    {
        if (feedForwardDimension <= 0) throw new ArgumentOutOfRangeException(nameof(feedForwardDimension));
        _attention = new RotaryAttentionLayer<T>(modelDimension, numHeads, rootMeanSquareNorm, attentionDropout, residualDropout);
        _modelDimension = modelDimension;
        _numHeads = numHeads;
        _feedForwardDimension = feedForwardDimension;
        _rootMeanSquareNorm = rootMeanSquareNorm;
        _attentionDropout = attentionDropout;
        _residualDropout = residualDropout;
        _normalizeAfter = normalizeAfter;

        _attentionNormScale = DecoderOps<T>.Constant(new[] { modelDimension }, 1.0);
        _feedForwardNormScale = DecoderOps<T>.Constant(new[] { modelDimension }, 1.0);
        if (!rootMeanSquareNorm)
        {
            _normShifts.Add(new Tensor<T>(new[] { modelDimension }));
            _normShifts.Add(new Tensor<T>(new[] { modelDimension }));
        }

        _gateWeights = new Tensor<T>(new[] { modelDimension, feedForwardDimension });
        _upWeights = new Tensor<T>(new[] { modelDimension, feedForwardDimension });
        _downWeights = new Tensor<T>(new[] { feedForwardDimension, modelDimension });
        // Sundial: normal with 0.02 (initializer_range). Kronos: Xavier normal.
        Initialize(rootMeanSquareNorm);

        _feedForwardDropoutLayer = new DropoutLayer<T>(residualDropout);
        RegisterSubLayer(_attention);
        RegisterSubLayer(_feedForwardDropoutLayer);
    }

    private void Initialize(bool xavier)
    {
        double feedForward = xavier ? Math.Sqrt(2.0 / (_modelDimension + _feedForwardDimension)) : 0.02;
        foreach (var weights in new[] { _gateWeights, _upWeights, _downWeights })
            SeededNoiseTensors.WriteStandardNormal(weights.AsWritableSpan(), Random, feedForward);
        if (xavier) _attention.InitializeNormal(Math.Sqrt(1.0 / _modelDimension));
    }

    /// <summary>Draws the projections as PyTorch's linear layer does by default, as Kronos' tokenizer leaves them.</summary>
    internal void InitializeFanInUniform()
    {
        _attention.InitializeFanInUniform();
        DecoderOps<T>.FillFanInUniform(_gateWeights, _modelDimension, Random);
        DecoderOps<T>.FillFanInUniform(_upWeights, _modelDimension, Random);
        DecoderOps<T>.FillFanInUniform(_downWeights, _feedForwardDimension, Random);
    }

    private Tensor<T> Normalize(Tensor<T> x, Tensor<T> scale, int index)
        => _rootMeanSquareNorm
            ? Engine.RMSNorm(x, scale, NormEpsilon, out _)
            : Engine.LayerNorm(x, scale, _normShifts[index], NormEpsilon, out _, out _);

    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Run(input, _attention.Forward);

    /// <summary>The block's output for the positions that follow the cached ones.</summary>
    internal Tensor<T> Continue(Tensor<T> input, RotaryTables<T> tables, AttentionCache<T> cache)
        => Run(input, normalized => _attention.Continue(normalized, tables, cache));

    /// <summary>The width of one attention head, which the rotary tables are built for.</summary>
    internal int HeadDimension => _modelDimension / _numHeads;

    private Tensor<T> Run(Tensor<T> input, Func<Tensor<T>, Tensor<T>> attend)
    {
        if (_normalizeAfter)
        {
            var attended = Normalize(Engine.TensorAdd(input, attend(input)), _attentionNormScale, 0);
            return Normalize(Engine.TensorAdd(attended, FeedForward(attended)), _feedForwardNormScale, 1);
        }

        var hidden = Engine.TensorAdd(input, attend(Normalize(input, _attentionNormScale, 0)));
        return Engine.TensorAdd(hidden, FeedForward(Normalize(hidden, _feedForwardNormScale, 1)));
    }

    private Tensor<T> FeedForward(Tensor<T> x)
    {
        var gated = Engine.TensorMultiply(
            Engine.Swish(DecoderOps<T>.Linear(x, _gateWeights, null)), DecoderOps<T>.Linear(x, _upWeights, null));
        return _feedForwardDropoutLayer.Forward(DecoderOps<T>.Linear(gated, _downWeights, null));
    }

    public override void ResetState()
    {
        _attention.ResetState();
        _feedForwardDropoutLayer.ResetState();
    }

    /// <summary>Attention, gate, up and down projections, then each norm's scale and shift.</summary>
    internal IEnumerable<Tensor<T>> ReferenceParameters()
    {
        foreach (var parameter in _attention.ReferenceParameters()) yield return parameter;
        yield return _gateWeights;
        yield return _upWeights;
        yield return _downWeights;
        yield return _attentionNormScale;
        if (!_rootMeanSquareNorm) yield return _normShifts[0];
        yield return _feedForwardNormScale;
        if (!_rootMeanSquareNorm) yield return _normShifts[1];
    }
}

/// <summary>
/// The LayerNorm after a decoder's last block, over the last axis with epsilon 1e-5.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
[LayerCategory(LayerCategory.Normalization)]
[LayerTask(LayerTask.ActivationNormalization)]
[LayerProperty(IsTrainable = true, TestInputShape = "2, 5, 8", TestConstructorArgs = "8")]
[ElementWiseShape(Note = "Normalizes the last axis; the shape does not change.")]
[AutoParameters]
internal sealed partial class DecoderNormLayer<T> : LayerBase<T>
{
    private readonly int _modelDimension;

    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _scale;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _shift;

    public override bool SupportsTraining => true;

    protected override bool ParametersAreConstructionSized => true;

    public DecoderNormLayer([LayerState] int modelDimension)
        : base(new[] { -1, modelDimension }, new[] { -1, modelDimension })
    {
        if (modelDimension <= 0) throw new ArgumentOutOfRangeException(nameof(modelDimension));
        _modelDimension = modelDimension;
        _scale = DecoderOps<T>.Constant(new[] { modelDimension }, 1.0);
        _shift = new Tensor<T>(new[] { modelDimension });
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Shape[input.Rank - 1] != _modelDimension)
            throw new ArgumentException($"The decoder's output must be {_modelDimension} wide.", nameof(input));
        return Engine.LayerNorm(input, _scale, _shift, RotaryDecoderBlockLayer<T>.NormEpsilon, out _, out _);
    }

    public override void ResetState()
    {
    }

    /// <summary>The scale, then the shift.</summary>
    internal IEnumerable<Tensor<T>> ReferenceParameters() => new[] { _scale, _shift };
}

/// <summary>A linear projection of the last axis without a bias, as Timer embeds its patches and reads out its forecasts.</summary>
/// <typeparam name="T">The numeric type.</typeparam>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.Projection)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "2, 5, 8", TestConstructorArgs = "8, 6")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class DecoderProjectionLayer<T> : LayerBase<T>, IShapeContract
{
    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank == 3
        ? new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_outputs)),
        }
        : null;

    private readonly int _inputs;
    private readonly int _outputs;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _weights;

    public override bool SupportsTraining => true;

    protected override bool ParametersAreConstructionSized => true;

    public DecoderProjectionLayer([LayerState] int inputs, [LayerState] int outputs)
        : base(new[] { -1, inputs }, new[] { -1, outputs })
    {
        if (inputs <= 0) throw new ArgumentOutOfRangeException(nameof(inputs));
        if (outputs <= 0) throw new ArgumentOutOfRangeException(nameof(outputs));
        _inputs = inputs;
        _outputs = outputs;
        _weights = new Tensor<T>(new[] { inputs, outputs });
        SeededNoiseTensors.WriteStandardNormal(_weights.AsWritableSpan(), Random, 0.02);
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Shape[input.Rank - 1] != _inputs)
            throw new ArgumentException($"This projection reads {_inputs} values, not {input.Shape[input.Rank - 1]}.", nameof(input));
        return DecoderOps<T>.Linear(input, _weights, null);
    }

    public override void ResetState()
    {
    }

    internal IEnumerable<Tensor<T>> ReferenceParameters() => new[] { _weights };
}
