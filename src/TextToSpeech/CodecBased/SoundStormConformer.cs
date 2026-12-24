using System.Collections.Generic;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.TextToSpeech.CodecBased;

/// <summary>
/// Channel layer normalization over axis 1 of <c>[batch, channels, time]</c> with a learned scale and no shift, the
/// variance clamped below rather than offset: <c>(x − mean) · max(var, ε)^-1/2 · γ</c> (SoundStorm's
/// <c>ChanLayerNorm</c>, ε = 1e-6).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Normalization)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, TestInputShape = "1, 3, 5", TestConstructorArgs = "3")]
[ElementWiseShape(Note = "Normalizes across channels; the shape is carried through.")]
[AutoParameters]
internal sealed partial class ChannelLayerNormLayer<T> : LayerBase<T>
{
    private readonly int _channels;
    private readonly double _epsilon;

    [TrainableParameter(Role = PersistentTensorRole.NormalizationParams)]
    private Tensor<T> _gamma;

    public override bool SupportsTraining => true;

    public ChannelLayerNormLayer([LayerState] int channels, [LayerState] double epsilon = 1e-6)
        : base(new[] { channels }, new[] { channels })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        _channels = channels;
        _epsilon = epsilon;
        _gamma = new Tensor<T>(new[] { channels });
        _gamma.Fill(NumOps.One);
        RegisterTrainableParameter(_gamma, PersistentTensorRole.NormalizationParams);
    }

    internal Tensor<T> Gamma => _gamma;

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _channels)
            throw new ArgumentException($"Expected [batch, {_channels}, time].", nameof(input));
        int batch = input.Shape[0], time = input.Shape[2];
        var mean = Engine.ReduceMean(input, new[] { 1 }, keepDims: true);
        var centred = Engine.TensorSubtract(input, Engine.TensorTile(mean, new[] { 1, _channels, 1 }));
        var variance = Engine.ReduceMean(Engine.TensorMultiply(centred, centred), new[] { 1 }, keepDims: true);
        // max(variance, ε) as ReLU(variance − ε) + ε: a recorded op whose shape a closure-objective probe derives itself.
        // The scalar TensorMax runs eagerly while a plan is traced and a later step's probe can only look its shape up
        // by position, so a step whose objective changed structure before it aborted instead of tracing a new plan.
        var clamped = Engine.TensorAddScalar(Engine.ReLU(Engine.TensorAddScalar(variance, NumOps.FromDouble(-_epsilon))), NumOps.FromDouble(_epsilon));
        var inverse = Engine.TensorPow(clamped, NumOps.FromDouble(-0.5));
        var gamma = Engine.TensorTile(Engine.Reshape(_gamma, new[] { 1, _channels, 1 }), new[] { batch, 1, time });
        return Engine.TensorMultiply(Engine.TensorMultiply(centred, Engine.TensorTile(inverse, new[] { 1, _channels, 1 })), gamma);
    }

    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        var invariant = System.Globalization.CultureInfo.InvariantCulture;
        metadata["Channels"] = _channels.ToString(invariant);
        metadata["Epsilon"] = _epsilon.ToString("R", invariant);
        return metadata;
    }
}

/// <summary>Loads PyTorch <c>nn.Linear</c> and <c>nn.LayerNorm</c> parameters into the repository's layers.</summary>
internal static class TorchParameters
{
    /// <summary>
    /// <paramref name="count"/> draws from N(0, <paramref name="std"/>²), using both values of each Box–Muller pair:
    /// initializing ResNet-18's 11.7M weights one value per pair cost most of a second.
    /// </summary>
    public static Vector<T> Gaussian<T>(Random random, int count, double std)
    {
        var v = new Vector<T>(count);
        SeededNoiseTensors.WriteStandardNormalPairs(v.AsWritableSpan(), random, std);
        return v;
    }

    /// <summary>Loads <c>weight [out, in]</c> (and <c>bias [out]</c>) into a dense layer, materializing it first.</summary>
    public static void Linear<T>(IEngine engine, DenseLayer<T> layer, int inputs, int outputs, double[] weight, double[]? bias)
    {
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            layer.Forward(new Tensor<T>(new[] { 1, inputs }));
        var w = layer.GetWeights();                                                                       // [in, out]
        WriteTransposed(weight, inputs, outputs, w.AsWritableSpan());
        engine.InvalidatePersistentTensor(w);
        if (!layer.UseBias)
        {
            if (bias is not null) throw new ArgumentException("The layer has no bias to load.", nameof(bias));
            return;
        }
        var b = layer.GetBiases();
        var biasSpan = b.AsWritableSpan().Slice(0, outputs);
        if (bias is null) biasSpan.Fill(MathHelper.GetNumericOperations<T>().FromDouble(0.0));
        else ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(bias, 0, outputs), biasSpan);
        engine.InvalidatePersistentTensor(b);
    }

    /// <summary>
    /// Writes <c>weight [out, in]</c> into <paramref name="destination"/> as <c>[in, out]</c>, converting one row of
    /// <c>in</c> values at a time so the scratch stays one row, not a second copy of the weights.
    /// </summary>
    private static void WriteTransposed<T>(double[] weight, int inputs, int outputs, Span<T> destination)
    {
        var row = new T[inputs];
        for (int o = 0; o < outputs; o++)
        {
            ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(weight, o * inputs, inputs), row);
            for (int i = 0; i < inputs; i++) destination[i * outputs + o] = row[i];
        }
    }

    /// <summary>
    /// Initializes a dense layer from generators: <paramref name="weight"/> is drawn in <c>weight [out, in]</c> order and
    /// then <paramref name="bias"/> for <c>bias [out]</c>, the order the array overload's caller filled its arrays in.
    /// The values go straight into the layer's <c>[in, out]</c> tensor.
    /// </summary>
    /// <remarks>
    /// Filling whole arrays first and copying them in allocated 8 bytes of garbage per parameter. WhisperSpeech's T2S and
    /// S2A models (0.5B parameters together) each allocated about four times their float weights while being built.
    /// </remarks>
    public static void Linear<T>(IEngine engine, DenseLayer<T> layer, int inputs, int outputs, Func<double> weight, Func<double> bias)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            layer.Forward(new Tensor<T>(new[] { 1, inputs }));
        var w = layer.GetWeights();                                                                       // [in, out]
        if (w.Length != (long)inputs * outputs)
            throw new ArgumentException($"The layer holds {w.Length} weights, not [{inputs}, {outputs}].", nameof(layer));
        var span = w.AsWritableSpan();
        for (int o = 0; o < outputs; o++)
            for (int i = 0; i < inputs; i++) Store(span, i * outputs + o, weight(), ops);
        w.IncrementVersion();
        engine.InvalidatePersistentTensor(w);
        var b = layer.GetBiases();
        if (b.Length == 0) throw new ArgumentException("The layer has no bias to load.", nameof(layer));
        var biasSpan = b.AsWritableSpan();
        for (int o = 0; o < outputs; o++) Store(biasSpan, o, bias(), ops);
        b.IncrementVersion();
        engine.InvalidatePersistentTensor(b);
    }

    // A float or double destination is written directly; other numeric types go through their operations.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static void Store<T>(Span<T> span, int index, double value, INumericOperations<T> ops)
    {
        if (typeof(T) == typeof(float))
        {
            float single = (float)value;
            span[index] = System.Runtime.CompilerServices.Unsafe.As<float, T>(ref single);
        }
        else if (typeof(T) == typeof(double))
        {
            span[index] = System.Runtime.CompilerServices.Unsafe.As<double, T>(ref value);
        }
        else
        {
            span[index] = ops.FromDouble(value);
        }
    }

    /// <summary>Initializes a bias-free linear layer from a generator, drawn in <c>weight [out, in]</c> order and written
    /// straight into its <c>[in, out]</c> tensor.</summary>
    public static void Linear<T>(BiasFreeLinearLayer<T> layer, int inputs, int outputs, Func<double> weight)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var weights = layer.Weights;
        if (weights.Length != (long)inputs * outputs || weights.Lifetime == WeightLifetime.Streaming)
        {
            // No storage to write into: the array form's SetParameters route, in the same draw order.
            var values = new double[inputs * outputs];
            for (int k = 0; k < values.Length; k++) values[k] = weight();
            Linear(layer, inputs, outputs, values);
            return;
        }
        var span = weights.AsWritableSpan();
        for (int o = 0; o < outputs; o++)
            for (int i = 0; i < inputs; i++) Store(span, i * outputs + o, weight(), ops);
        weights.IncrementVersion();
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(weights);
    }

    /// <summary>Loads <c>weight [out, in]</c> into a bias-free linear layer.</summary>
    public static void Linear<T>(BiasFreeLinearLayer<T> layer, int inputs, int outputs, double[] weight)
    {
        var weights = layer.Weights;
        // Written straight into the layer's own [in, out] tensor: a full-size intermediate vector plus SetParameters'
        // copies cost twice the weights again at load time (a 520M-parameter LLaMA peaked 3.2 GB above its weights). A
        // streamed or not-yet-allocated weight has no storage to write into, so it takes the SetParameters route.
        if (weights.Length == inputs * outputs && weights.Lifetime != WeightLifetime.Streaming)
        {
            WriteTransposed(weight, inputs, outputs, weights.AsWritableSpan());
            weights.IncrementVersion();
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(weights);
            return;
        }
        var transposed = new Vector<T>(inputs * outputs);
        WriteTransposed(weight, inputs, outputs, transposed.AsWritableSpan());
        layer.SetParameters(transposed);
    }

    /// <summary>Loads an <c>nn.BatchNorm</c>'s weight, bias and running statistics (the layer's vector is gamma, beta,
    /// then the running mean and variance buffers).</summary>
    public static void BatchNorm<T>(BatchNormalizationLayer<T> norm, double[] gamma, double[] beta, double[] mean, double[] variance)
    {
        int c = gamma.Length;
        var v = new Vector<T>(4 * c);
        var span = v.AsWritableSpan();
        ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(gamma, 0, c), span.Slice(0, c));
        ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(beta, 0, c), span.Slice(c, c));
        ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(mean, 0, c), span.Slice(2 * c, c));
        ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(variance, 0, c), span.Slice(3 * c, c));
        norm.SetParameters(v);
    }

    // ---------------------------------------------------------------- from a typed source (no per-tensor arrays)

    /// <summary>Loads <c>weight [out, in]</c> (and <c>bias [out]</c>, zero without a name) into a dense layer straight from
    /// <paramref name="source"/>, materializing the layer first; <paramref name="weightShape"/> is the stored shape when it
    /// is not <c>[out, in]</c> (a convolution kernel <c>[out, in, kh, kw]</c> applied as a dense map).</summary>
    public static void Linear<T>(IEngine engine, DenseLayer<T> layer, int inputs, int outputs, AiDotNet.ModelLoading.TorchTensorSource source,
        string weightName, string? biasName, int[]? weightShape = null)
    {
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            layer.Forward(new Tensor<T>(new[] { 1, inputs }));
        var w = layer.GetWeights();                                                                       // [in, out]
        source.CopyTransposedTo(weightName, weightShape ?? new[] { outputs, inputs }, outputs, inputs, w);
        engine.InvalidatePersistentTensor(w);
        var b = layer.GetBiases();
        if (b.Length == 0)
        {
            if (biasName is not null) throw new ArgumentException("The layer has no bias to load.", nameof(biasName));
            return;
        }
        if (biasName is null)
        {
            b.AsWritableSpan().Clear();
            b.IncrementVersion();
        }
        else source.CopyTo(biasName, new[] { outputs }, b);
        engine.InvalidatePersistentTensor(b);
    }

    /// <summary>Loads <c>weight [out, in]</c> into a bias-free linear layer straight from <paramref name="source"/>; a
    /// value holder (<c>[1, count]</c>) is <c>inputs = 1</c>; <paramref name="shape"/> is the stored shape when it is not
    /// <c>[out, in]</c>.</summary>
    public static void Linear<T>(BiasFreeLinearLayer<T> layer, int inputs, int outputs, AiDotNet.ModelLoading.TorchTensorSource source, string name,
        int[]? shape = null)
    {
        var weights = layer.Weights;
        if (weights.Length != inputs * outputs || weights.Lifetime == WeightLifetime.Streaming)
        {
            // No storage to write into: the SetParameters route.
            Linear(layer, inputs, outputs, source.Read(name, shape ?? new[] { outputs, inputs }));
            return;
        }
        // A [count] or [1, count] holder is stored in order; a [out, in] matrix transposes into [in, out].
        if (inputs == 1) source.CopyTo(name, shape ?? new[] { outputs, inputs }, weights);
        else source.CopyTransposedTo(name, shape ?? new[] { outputs, inputs }, outputs, inputs, weights);
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(weights);
    }

    /// <summary>Loads a GPT-2 <c>Conv1D</c> (<c>weight [in, out]</c>, <c>bias [out]</c>) into a dense layer straight from
    /// <paramref name="source"/>, materializing the layer first; the stored layout is the layer's own.</summary>
    public static void LinearInOut<T>(IEngine engine, DenseLayer<T> layer, int inputs, int outputs, AiDotNet.ModelLoading.TorchTensorSource source,
        string weightName, string biasName)
    {
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            layer.Forward(new Tensor<T>(new[] { 1, inputs }));
        var w = layer.GetWeights();                                                                       // [in, out]
        source.CopyTo(weightName, new[] { inputs, outputs }, w);
        engine.InvalidatePersistentTensor(w);
        var b = layer.GetBiases();
        source.CopyTo(biasName, new[] { outputs }, b);
        engine.InvalidatePersistentTensor(b);
    }

    /// <summary>Copies the named tensor, as stored, into a layer whose only parameter it is (an embedding table), or
    /// through <c>SetParameters</c> when that tensor is not allocated.</summary>
    public static void Parameters<T>(LayerBase<T> layer, AiDotNet.ModelLoading.TorchTensorSource source, string name, int[] shape)
    {
        long count = shape.Aggregate(1L, (a, b) => a * b);
        var tensors = layer.GetTrainableParameters();
        if (tensors.Count == 1 && tensors[0].Length == count && tensors[0].Lifetime != WeightLifetime.Streaming)
        {
            source.CopyTo(name, shape, tensors[0]);
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(tensors[0]);
            return;
        }
        var ops = MathHelper.GetNumericOperations<T>();
        layer.SetParameters(new Vector<T>(source.Read(name, shape).Select(ops.FromDouble).ToArray()));
    }

    /// <summary>The bias-free layer's own <c>[in, out]</c> weight tensor for a loader that scatters a stored layout into it
    /// (<see cref="AiDotNet.ModelLoading.TorchTensorSource.ReadChunks"/>), or a scratch tensor when the weight has no
    /// storage (streamed); hand the result to <see cref="Commit{T}"/> once written.</summary>
    public static Tensor<T> WeightsToWrite<T>(BiasFreeLinearLayer<T> layer, int inputs, int outputs)
    {
        var weights = layer.Weights;
        return weights.Length == inputs * outputs && weights.Lifetime != WeightLifetime.Streaming ? weights : new Tensor<T>(new[] { inputs, outputs });
    }

    /// <summary>Publishes weights written into <see cref="WeightsToWrite{T}"/>'s tensor.</summary>
    public static void Commit<T>(BiasFreeLinearLayer<T> layer, Tensor<T> written)
    {
        if (ReferenceEquals(written, layer.Weights))
        {
            written.IncrementVersion();
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(written);
        }
        else layer.SetParameters(new Vector<T>(written.ToArray()));
    }

    /// <summary>Loads an <c>nn.LayerNorm</c>'s weight and bias straight from <paramref name="source"/>.</summary>
    public static void LayerNorm<T>(IEngine engine, LayerNormalizationLayer<T> layer, AiDotNet.ModelLoading.TorchTensorSource source,
        string weightName, string biasName)
    {
        var gamma = layer.GetGammaTensor();
        var beta = layer.GetBetaTensor();
        source.CopyTo(weightName, new[] { gamma.Length }, gamma);
        source.CopyTo(biasName, new[] { beta.Length }, beta);
        engine.InvalidatePersistentTensor(gamma);
        engine.InvalidatePersistentTensor(beta);
    }

    /// <summary>Loads an <c>nn.BatchNorm</c> (<paramref name="prefix"/><c>weight</c>, <c>bias</c>, <c>running_mean</c>,
    /// <c>running_var</c>) from <paramref name="source"/>.</summary>
    public static void BatchNorm<T>(BatchNormalizationLayer<T> norm, AiDotNet.ModelLoading.TorchTensorSource source, string prefix, int channels)
    {
        var shape = new[] { channels };
        BatchNorm(norm, source.Read(prefix + "weight", shape), source.Read(prefix + "bias", shape),
            source.Read(prefix + "running_mean", shape), source.Read(prefix + "running_var", shape));
    }

    /// <summary>Loads an <c>nn.Conv2d</c>'s weight (stored layout, torch shape <paramref name="weightShape"/>) and, when
    /// named, its bias into a convolution straight from <paramref name="source"/>, materializing the layer first; a
    /// streamed kernel takes the <c>SetParameters</c> route.</summary>
    public static void Conv2d<T>(ConvolutionalLayer<T> conv, AiDotNet.ModelLoading.TorchTensorSource source, string weightName, int[] weightShape,
        string? biasName)
    {
        conv.MaterializeParameters();
        var kernels = conv.GetFilters();
        var biases = conv.GetBiases();
        long count = weightShape.Aggregate(1L, (a, b) => a * b);
        if (kernels.Length != count || kernels.Lifetime == WeightLifetime.Streaming
            || (biases is not null && biases.Lifetime == WeightLifetime.Streaming) || (biases is null) != (biasName is null))
        {
            var ops = MathHelper.GetNumericOperations<T>();
            var values = source.Read(weightName, weightShape);
            if (biasName is not null) values = values.Concat(source.Read(biasName, new[] { conv.OutputDepth })).ToArray();
            conv.SetParameters(new Vector<T>(values.Select(ops.FromDouble).ToArray()));
            return;
        }
        source.CopyTo(weightName, weightShape, kernels);
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(kernels);
        if (biases is null || biasName is null) return;
        source.CopyTo(biasName, new[] { biases.Length }, biases);
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current.InvalidatePersistentTensor(biases);
    }

    /// <summary>Loads an <c>nn.LayerNorm</c>'s weight and bias.</summary>
    public static void LayerNorm<T>(IEngine engine, LayerNormalizationLayer<T> layer, double[] weight, double[] bias)
    {
        var gamma = layer.GetGammaTensor();
        var beta = layer.GetBetaTensor();
        ConversionsHelper.FromDoubles<T>(weight, gamma.AsWritableSpan().Slice(0, weight.Length));
        ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(bias, 0, weight.Length), beta.AsWritableSpan().Slice(0, weight.Length));
        engine.InvalidatePersistentTensor(gamma);
        engine.InvalidatePersistentTensor(beta);
    }
}

/// <summary>The sizes of a SoundStorm Conformer (lucidrains/soundstorm-pytorch <c>Conformer</c>, as Pheme configures it).</summary>
internal sealed record SoundStormConformerConfiguration(
    int Dim, int Layers, int Heads, int HeadDim = 64, int FeedForwardMultiplier = 4, int ConvExpansion = 2,
    int ConvKernel = 31, double Dropout = 0.0);

/// <summary>
/// A Conformer block as SoundStorm builds it (Borsos et al. 2023 after Gulati et al. 2020; lucidrains
/// <c>ConformerBlock</c>): a half-step feed-forward, self-attention with rotary position embeddings, the convolution
/// module, another half-step feed-forward — each a pre-norm residual — and a final LayerNorm.
/// </summary>
/// <remarks>
/// The attention projects to <c>heads × headDim</c> (independent of the model width) with bias-free query and
/// key/value projections and a biased output projection, and scales scores by <c>headDim^-1/2</c>. The feed-forward is
/// Linear → Swish → dropout → Linear → dropout. The convolution module is LayerNorm → pointwise convolution to twice
/// the expanded width → GLU → depthwise convolution with "same" padding → Swish → channel LayerNorm → pointwise
/// convolution → dropout.
/// </remarks>
internal sealed class SoundStormConformerBlock<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly SoundStormConformerConfiguration _c;
    private readonly int _inner;
    private readonly int _convInner;

    public SoundStormConformerBlock(IEngine engine, List<LayerBase<T>> layers, SoundStormConformerConfiguration c)
    {
        _constructionEngine = engine;
        _c = c;
        _inner = c.Heads * c.HeadDim;
        _convInner = c.Dim * c.ConvExpansion;
        int hidden = c.Dim * c.FeedForwardMultiplier;
        Ff1Norm = Own(layers, new LayerNormalizationLayer<T>(c.Dim));
        Ff1In = Own(layers, Dense(hidden));
        Ff1Out = Own(layers, Dense(c.Dim));
        AttentionNorm = Own(layers, new LayerNormalizationLayer<T>(c.Dim));
        ToQuery = Own(layers, new BiasFreeLinearLayer<T>(c.Dim, _inner));
        ToKeyValue = Own(layers, new BiasFreeLinearLayer<T>(c.Dim, 2 * _inner));
        ToOut = Own(layers, Dense(c.Dim));
        ConvNorm = Own(layers, new LayerNormalizationLayer<T>(c.Dim));
        ConvIn = Own(layers, new NormedConv1DLayer<T>(c.Dim, 2 * _convInner, 1, 1, 1, 1, 0, false, ConvolutionNormalization.None));
        Depthwise = Own(layers, new NormedConv1DLayer<T>(_convInner, _convInner, c.ConvKernel, 1, 1, _convInner, 0, false,
            ConvolutionNormalization.None));
        ConvChannelNorm = Own(layers, new ChannelLayerNormLayer<T>(_convInner));
        ConvOut = Own(layers, new NormedConv1DLayer<T>(_convInner, c.Dim, 1, 1, 1, 1, 0, false, ConvolutionNormalization.None));
        Ff2Norm = Own(layers, new LayerNormalizationLayer<T>(c.Dim));
        Ff2In = Own(layers, Dense(hidden));
        Ff2Out = Own(layers, Dense(c.Dim));
        PostNorm = Own(layers, new LayerNormalizationLayer<T>(c.Dim));
    }

    public LayerNormalizationLayer<T> Ff1Norm { get; }
    public DenseLayer<T> Ff1In { get; }
    public DenseLayer<T> Ff1Out { get; }
    public LayerNormalizationLayer<T> AttentionNorm { get; }
    public BiasFreeLinearLayer<T> ToQuery { get; }
    public BiasFreeLinearLayer<T> ToKeyValue { get; }
    public DenseLayer<T> ToOut { get; }
    public LayerNormalizationLayer<T> ConvNorm { get; }
    public NormedConv1DLayer<T> ConvIn { get; }
    public NormedConv1DLayer<T> Depthwise { get; }
    public ChannelLayerNormLayer<T> ConvChannelNorm { get; }
    public NormedConv1DLayer<T> ConvOut { get; }
    public LayerNormalizationLayer<T> Ff2Norm { get; }
    public DenseLayer<T> Ff2In { get; }
    public DenseLayer<T> Ff2Out { get; }
    public LayerNormalizationLayer<T> PostNorm { get; }

    private static DenseLayer<T> Dense(int outputs) =>
        new(outputs, new IdentityActivation<T>() as IActivationFunction<T>);

    private static TLayer Own<TLayer>(List<LayerBase<T>> layers, TLayer layer) where TLayer : LayerBase<T>
    {
        layers.Add(layer);
        return layer;
    }

    /// <summary>One block on <c>[time, dim]</c>; <paramref name="cos"/> and <paramref name="sin"/> are the rotary
    /// tables <c>[time, headDim]</c>.</summary>
    public Tensor<T> Forward(Tensor<T> x, Tensor<T> cos, Tensor<T> sin, bool training, Random random)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var half = ops.FromDouble(0.5);
        x = _engine.TensorAdd(x, _engine.TensorMultiplyScalar(FeedForward(Ff1Norm.Forward(x), Ff1In, Ff1Out, training, random), half));
        x = _engine.TensorAdd(x, Attention(AttentionNorm.Forward(x), cos, sin, training, random));
        x = _engine.TensorAdd(x, Convolution(x, training, random));
        x = _engine.TensorAdd(x, _engine.TensorMultiplyScalar(FeedForward(Ff2Norm.Forward(x), Ff2In, Ff2Out, training, random), half));
        return PostNorm.Forward(x);
    }

    private Tensor<T> Drop(Tensor<T> x, bool training, Random random) =>
        training && _c.Dropout > 0 ? T5Seq2Seq<T>.Dropout(_engine, x, _c.Dropout, random) : x;

    private Tensor<T> FeedForward(Tensor<T> x, DenseLayer<T> first, DenseLayer<T> second, bool training, Random random)
    {
        var hidden = Drop(_engine.Swish(first.Forward(x)), training, random);
        return Drop(second.Forward(hidden), training, random);
    }

    private Tensor<T> Attention(Tensor<T> x, Tensor<T> cos, Tensor<T> sin, bool training, Random random)
    {
        int time = x.Shape[0], heads = _c.Heads, headDim = _c.HeadDim;
        Tensor<T> Heads(Tensor<T> t) =>
            _engine.TensorPermute(_engine.Reshape(t, new[] { time, heads, headDim }), new[] { 1, 0, 2 });           // [H, T, d]
        var keyValue = ToKeyValue.Forward(x);                                                                     // [T, 2·inner]
        var q = Rotate(Heads(ToQuery.Forward(x)), cos, sin);
        var k = Rotate(Heads(_engine.TensorSlice(keyValue, new[] { 0, 0 }, new[] { time, _inner })), cos, sin);
        var v = Heads(_engine.TensorSlice(keyValue, new[] { 0, _inner }, new[] { time, _inner }));
        var scores = _engine.TensorMultiplyScalar(_engine.BatchMatMul(q, _engine.TensorPermute(k, new[] { 0, 2, 1 })),
            MathHelper.GetNumericOperations<T>().FromDouble(1.0 / Math.Sqrt(headDim)));
        var weights = Drop(_engine.Softmax(scores, axis: 2), training, random);
        var context = _engine.BatchMatMul(weights, v);                                                           // [H, T, d]
        var merged = _engine.Reshape(_engine.TensorPermute(context, new[] { 1, 0, 2 }), new[] { time, _inner });
        return ToOut.Forward(merged);
    }

    // apply_rotary_pos_emb: t · cos + rotate_half(t) · sin, rotate_half(t) = [−t₂, t₁] over the halves of the head.
    private Tensor<T> Rotate(Tensor<T> t, Tensor<T> cos, Tensor<T> sin)
    {
        int heads = t.Shape[0], time = t.Shape[1], d = t.Shape[2], halfDim = d / 2;
        var first = _engine.TensorSlice(t, new[] { 0, 0, 0 }, new[] { heads, time, halfDim });
        var second = _engine.TensorSlice(t, new[] { 0, 0, halfDim }, new[] { heads, time, d - halfDim });
        var rotated = _engine.TensorConcatenate(new[] { _engine.TensorNegate(second), first }, 2);
        var cosTiled = _engine.TensorTile(_engine.Reshape(cos, new[] { 1, time, d }), new[] { heads, 1, 1 });
        var sinTiled = _engine.TensorTile(_engine.Reshape(sin, new[] { 1, time, d }), new[] { heads, 1, 1 });
        return _engine.TensorAdd(_engine.TensorMultiply(t, cosTiled), _engine.TensorMultiply(rotated, sinTiled));
    }

    private Tensor<T> Convolution(Tensor<T> x, bool training, Random random)
    {
        int time = x.Shape[0], k = _c.ConvKernel;
        var normed = ConvNorm.Forward(x);
        var channels = _engine.Reshape(_engine.TensorTranspose(normed), new[] { 1, _c.Dim, time });                // [1, C, T]
        var expanded = ConvIn.Forward(channels);                                                                  // [1, 2I, T]
        var output = _engine.TensorSlice(expanded, new[] { 0, 0, 0 }, new[] { 1, _convInner, time });
        var gate = _engine.TensorSlice(expanded, new[] { 0, _convInner, 0 }, new[] { 1, _convInner, time });
        var glu = _engine.TensorMultiply(output, _engine.Sigmoid(gate));
        // calc_same_padding: (k / 2, k / 2 − (k + 1) % 2) zeros before and after.
        int left = k / 2, right = k / 2 - (k + 1) % 2;
        var parts = new List<Tensor<T>>();
        if (left > 0) parts.Add(new Tensor<T>(new[] { 1, _convInner, left }));
        parts.Add(glu);
        if (right > 0) parts.Add(new Tensor<T>(new[] { 1, _convInner, right }));
        var padded = parts.Count == 1 ? glu : _engine.TensorConcatenate(parts.ToArray(), 2);
        var depthwise = _engine.Swish(Depthwise.Forward(padded));
        var projected = ConvOut.Forward(ConvChannelNorm.Forward(depthwise));                                    // [1, C, T]
        var back = _engine.TensorTranspose(_engine.Reshape(projected, new[] { _c.Dim, time }));                     // [T, C]
        return Drop(back, training, random);
    }
}

/// <summary>A stack of <see cref="SoundStormConformerBlock{T}"/> sharing one rotary embedding (θ = 10000 over the head
/// width), as SoundStorm's and Pheme's <c>Conformer</c> run it (no key padding mask).</summary>
internal sealed class SoundStormConformer<T>
{
    public SoundStormConformer(IEngine engine, List<LayerBase<T>> layers, SoundStormConformerConfiguration configuration)
    {
        Configuration = configuration;
        for (int i = 0; i < configuration.Layers; i++) Blocks.Add(new SoundStormConformerBlock<T>(engine, layers, configuration));
    }

    public SoundStormConformerConfiguration Configuration { get; }
    public List<SoundStormConformerBlock<T>> Blocks { get; } = new();

    /// <summary>The blocks on <c>[time, dim]</c>.</summary>
    public Tensor<T> Forward(Tensor<T> x, bool training, Random random)
    {
        var (cos, sin) = Rotary(x.Shape[0], Configuration.HeadDim);
        foreach (var block in Blocks) x = block.Forward(x, cos, sin, training, random);
        return x;
    }

    // RotaryEmbedding: inv_freq = θ^(−2i/d); freqs = [t · inv_freq, t · inv_freq] over the head width.
    private static (Tensor<T> Cos, Tensor<T> Sin) Rotary(int time, int headDim)
    {
        var cos = new double[time * headDim];
        var sin = new double[time * headDim];
        int half = headDim / 2;
        for (int t = 0; t < time; t++)
            for (int i = 0; i < half; i++)
            {
                // The reference computes inv_freq in single precision when the module is built, and the angles in the
                // model's precision.
                float inverseFrequency = 1.0f / (float)Math.Pow(10000.0, 2f * i / headDim);
                double angle = t * (double)inverseFrequency;
                cos[t * headDim + i] = cos[t * headDim + i + half] = Math.Cos(angle);
                sin[t * headDim + i] = sin[t * headDim + i + half] = Math.Sin(angle);
            }
        return (new Tensor<T>(ConversionsHelper.FromDoubles<T>(cos), new[] { time, headDim }),
            new Tensor<T>(ConversionsHelper.FromDoubles<T>(sin), new[] { time, headDim }));
    }

    /// <summary>Loads the Conformer's parameters from a PyTorch state dict under <paramref name="prefix"/>
    /// (for example "model.conformer"); <paramref name="read"/> checks each tensor's shape.</summary>
    public void LoadTorchWeights(IEngine engine, string prefix, Func<string, int[], double[]> read) =>
        LoadTorchWeights(engine, prefix, AiDotNet.ModelLoading.TorchTensorSource.From(read));

    /// <summary>Loads the Conformer's parameters from <paramref name="source"/> under <paramref name="prefix"/>.</summary>
    internal void LoadTorchWeights(IEngine engine, string prefix, AiDotNet.ModelLoading.TorchTensorSource source)
    {
        var c = Configuration;
        int inner = c.Heads * c.HeadDim, hidden = c.Dim * c.FeedForwardMultiplier, convInner = c.Dim * c.ConvExpansion;
        for (int i = 0; i < Blocks.Count; i++)
        {
            var b = Blocks[i];
            string p = prefix.Length == 0 ? $"layers.{i}" : $"{prefix}.layers.{i}";
            void Norm(string name, LayerNormalizationLayer<T> layer) =>
                TorchParameters.LayerNorm(engine, layer, source, name + ".weight", name + ".bias");
            void Dense(string name, DenseLayer<T> layer, int inputs, int outputs) =>
                TorchParameters.Linear(engine, layer, inputs, outputs, source, name + ".weight", name + ".bias");
            Norm($"{p}.ff1.fn.norm", b.Ff1Norm);
            Dense($"{p}.ff1.fn.fn.net.0", b.Ff1In, c.Dim, hidden);
            Dense($"{p}.ff1.fn.fn.net.3", b.Ff1Out, hidden, c.Dim);
            Norm($"{p}.attn.norm", b.AttentionNorm);
            TorchParameters.Linear(b.ToQuery, c.Dim, inner, source, $"{p}.attn.fn.to_q.weight");
            TorchParameters.Linear(b.ToKeyValue, c.Dim, 2 * inner, source, $"{p}.attn.fn.to_kv.weight");
            Dense($"{p}.attn.fn.to_out", b.ToOut, inner, c.Dim);
            Norm($"{p}.conv.net.0", b.ConvNorm);
            b.ConvIn.LoadTorchWeights(source, $"{p}.conv.net.2.weight", new[] { 2 * convInner, c.Dim, 1 }, null, $"{p}.conv.net.2.bias");
            b.Depthwise.LoadTorchWeights(source, $"{p}.conv.net.4.conv.weight", new[] { convInner, 1, c.ConvKernel }, null, $"{p}.conv.net.4.conv.bias");
            source.CopyTo($"{p}.conv.net.6.gamma", new[] { 1, convInner, 1 }, b.ConvChannelNorm.Gamma);
            engine.InvalidatePersistentTensor(b.ConvChannelNorm.Gamma);
            b.ConvOut.LoadTorchWeights(source, $"{p}.conv.net.7.weight", new[] { c.Dim, convInner, 1 }, null, $"{p}.conv.net.7.bias");
            Norm($"{p}.ff2.fn.norm", b.Ff2Norm);
            Dense($"{p}.ff2.fn.fn.net.0", b.Ff2In, c.Dim, hidden);
            Dense($"{p}.ff2.fn.fn.net.3", b.Ff2Out, hidden, c.Dim);
            Norm($"{p}.post_norm", b.PostNorm);
        }
    }
}
