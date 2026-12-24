using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.Audio.Foundations;

/// <summary>
/// What transformers puts on a speech encoder to describe a whole utterance (SUPERB's downstream models): the hidden states' learned average, a
/// projection, and then either the frames' mean and a classifier (<c>ForSequenceClassification</c>) or an x-vector network (<c>ForXVector</c>):
/// time-delay layers, the mean and deviation over time, and a projection to the embedding.
/// </summary>
/// <remarks>Its layers are added to the owner's list.</remarks>
internal sealed class UtteranceHead<T>
{
    // The x-vector's time-delay layers (Snyder et al. 2018).
    private static readonly int[] DelayKernels = { 5, 3, 3, 1, 1 }, DelayDilations = { 1, 2, 3, 1, 1 };
    internal static void ValidateDelayWidths(int[]? delayWidths)
    {
        if (delayWidths is null || delayWidths.Length != DelayKernels.Length || delayWidths.Any(width => width <= 0))
            throw new ArgumentException($"An x-vector network needs {DelayKernels.Length} positive time-delay widths.", nameof(delayWidths));
    }

    internal static void ValidateDropout(double value, string option)
    {
        if (!(value >= 0 && value < 1))
            throw new ArgumentOutOfRangeException(option, "Dropout must be finite and in [0, 1).");
    }

    internal static void ValidateProbability(double value, string option)
    {
        if (!(value >= 0 && value <= 1))
            throw new ArgumentOutOfRangeException(option, "The probability must be finite and between zero and one.");
    }

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly int _states, _width, _projection, _outputs;
    private readonly int[] _delayWidths;

    /// <param name="states">Hidden states of the encoder: one more than it has layers.</param>
    /// <param name="width">Width of a hidden state.</param>
    /// <param name="projection">Width of the projection. An x-vector network's is its first time-delay layer's.</param>
    /// <param name="outputs">Classes, or the embedding's width.</param>
    /// <param name="delayWidths">Widths of the five time-delay layers; null for a classifier.</param>
    public UtteranceHead(IEngine engine, List<LayerBase<T>> layers, int states, int width, int projection, int outputs, int[]? delayWidths = null)
    {
        if (delayWidths is not null) ValidateDelayWidths(delayWidths);
        (_constructionEngine, _states, _width, _projection, _outputs, _delayWidths) = (engine, states, width, projection, outputs, delayWidths?.ToArray() ?? Array.Empty<int>());
        static DenseLayer<T> Linear(int size) => new(size, (IActivationFunction<T>)new IdentityActivation<T>());
        LayerWeights = new BiasFreeLinearLayer<T>(1, states);
        Projector = Linear(projection);
        DelayLayers = _delayWidths.Select(Linear).ToArray();
        Output = Linear(outputs);
        layers.Add(LayerWeights);
        layers.Add(Projector);
        layers.AddRange(DelayLayers);
        layers.Add(Output);
    }

    /// <summary>The hidden states' weights before the softmax (a [1 → states] map of a constant one).</summary>
    public BiasFreeLinearLayer<T> LayerWeights { get; }

    public DenseLayer<T> Projector { get; }
    public DenseLayer<T>[] DelayLayers { get; }

    /// <summary>The classifier, or the projection to the embedding.</summary>
    public DenseLayer<T> Output { get; }

    /// <summary>The scores or embeddings <c>[B, outputs]</c> of hidden states <c>[B, L, H]</c>.</summary>
    public Tensor<T> Forward(IReadOnlyList<Tensor<T>> states) => Output.Forward(Pool(states));

    /// <summary>What the last linear map reads: the utterance in one vector, <c>[B, projection]</c> or the mean and deviation of the last time-delay layer.</summary>
    public Tensor<T> Pool(IReadOnlyList<Tensor<T>> states)
    {
        var shape = states[0]._shape;
        var weights = _engine.Softmax(LayerWeights.Forward(Tensor<T>.CreateDefault(new[] { 1, 1 }, NumOps.One)), axis: -1);
        var stacked = _engine.Reshape(_engine.TensorStack(states.ToArray(), 0), new[] { _states, states[0].Length });
        var x = Dense(Projector, _engine.Reshape(_engine.TensorMatMul(weights, stacked), shape));
        if (DelayLayers.Length == 0) return _engine.ReduceMean(x, new[] { 1 }, keepDims: false);

        for (int i = 0; i < DelayLayers.Length; i++) x = _engine.ReLU(Dense(DelayLayers[i], Windows(x, DelayKernels[i], DelayDilations[i])));
        int frames = x.Shape[1];
        if (frames < 2) throw new ArgumentException("The audio is too short for a speaker embedding.", nameof(states));
        var mean = _engine.ReduceMean(x, new[] { 1 }, keepDims: true);
        var centered = _engine.TensorSubtract(x, _engine.TensorBroadcastTo(mean, x._shape));
        var variance = _engine.TensorMultiplyScalar(_engine.ReduceSum(_engine.TensorMultiply(centered, centered), new[] { 1 }, keepDims: true), NumOps.FromDouble(1.0 / (frames - 1)));
        // A channel that is constant over time has no deviation; the small term keeps its gradient finite.
        var deviation = _engine.TensorSqrt(_engine.TensorAddScalar(variance, NumOps.FromDouble(1e-20)));
        return _engine.Reshape(_engine.TensorConcatenate(new[] { mean, deviation }, 2), new[] { shape[0], 2 * _delayWidths[^1] });
    }

    // Every window of `kernel` frames that lie `dilation` apart, frame after frame: [B, L − dilation · (kernel − 1), kernel · C].
    private Tensor<T> Windows(Tensor<T> x, int kernel, int dilation)
    {
        if (kernel == 1) return x;
        int count = x.Shape[1] - (dilation * (kernel - 1));
        if (count < 1) throw new ArgumentException("The audio is too short for a speaker embedding.", nameof(x));
        var taps = new int[count * kernel];
        for (int t = 0; t < count; t++)
            for (int k = 0; k < kernel; k++) taps[(t * kernel) + k] = t + (k * dilation);
        return _engine.Reshape(_engine.TensorGather(x, new Tensor<int>(new[] { taps.Length }, new Vector<int>(taps)), axis: 1), new[] { x.Shape[0], count, kernel * x.Shape[2] });
    }

    private Tensor<T> Dense(DenseLayer<T> layer, Tensor<T> x)
    {
        int batch = x.Shape[0], length = x.Shape[1], width = x.Shape[2];
        var y = layer.Forward(_engine.Reshape(x, new[] { batch * length, width }));
        return _engine.Reshape(y, new[] { batch, length, y.Length / (batch * length) });
    }

    private IEnumerable<(DenseLayer<T> Layer, string Name, int Inputs, int Outputs)> Linears()
    {
        yield return (Projector, "projector", _width, _projection);
        for (int i = 0; i < DelayLayers.Length; i++)
            yield return (DelayLayers[i], $"tdnn.{i}.kernel", DelayKernels[i] * (i == 0 ? _projection : _delayWidths[i - 1]), _delayWidths[i]);
        yield return DelayLayers.Length == 0 ? (Output, "classifier", _projection, _outputs) : (Output, "feature_extractor", 2 * _delayWidths[^1], _outputs);
    }

    /// <summary>Starts the head as transformers does: equal weights, linear maps from N(0, 0.02²) without a bias.</summary>
    public void InitializeLikeReference(Random random)
    {
        TorchParameters.Linear(LayerWeights, 1, _states, () => 1.0 / _states);
        foreach (var (layer, _, inputs, outputs) in Linears())
            TorchParameters.Linear(_engine, layer, inputs, outputs, () => 0.02 * random.NextGaussian(), () => 0);
    }

    /// <summary>Loads the head's weights from a transformers state dict.</summary>
    public void LoadTorchWeights(Func<string, int[], double[]> read)
    {
        TorchParameters.Linear(LayerWeights, 1, _states, read("layer_weights", new[] { _states }));
        foreach (var (layer, name, inputs, outputs) in Linears())
            TorchParameters.Linear(_engine, layer, inputs, outputs, read($"{name}.weight", new[] { outputs, inputs }), read($"{name}.bias", new[] { outputs }));
    }
}
