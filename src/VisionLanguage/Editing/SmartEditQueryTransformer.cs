using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.Editing;

/// <summary>
/// SmartEdit's QFormer (<c>model/LLMSD_QFormerv01.py</c>): learned queries read the language model's image-token states
/// through BERT layers and become the text-encoder-like states the denoiser attends to.
/// </summary>
/// <remarks>
/// The queries are normalized and dropped out, then every layer runs self-attention, cross-attention to the states in every
/// second layer (starting with the first) and an exact-GELU feed-forward block, each followed by dropout, the residual and a
/// LayerNorm, as BERT does.
/// </remarks>
internal sealed class SmartEditQueryTransformer<T>
{
    private const double NormEpsilon = 1e-12;
    private const double InitializerRange = 0.02;
    private const int CrossAttentionFrequency = 2;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly int _width, _heads, _sourceWidth;
    private readonly List<DropoutLayer<T>> _dropouts = new();
    private readonly DropoutLayer<T>? _inputDropout;
    private readonly LayerNormalizationLayer<T> _inputNorm;
    private readonly List<Block> _blocks = new();
    private readonly BiasFreeLinearLayer<T> _queries;
    private bool _training;

    private sealed record Attention(DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value, DenseLayer<T> Output,
        LayerNormalizationLayer<T> Norm, DropoutLayer<T>? WeightDropout, DropoutLayer<T>? OutputDropout, int SourceWidth);

    private sealed record Block(Attention SelfAttention, Attention? CrossAttention, DenseLayer<T> Up, DenseLayer<T> Down,
        LayerNormalizationLayer<T> Norm, DropoutLayer<T>? Dropout);

    public SmartEditQueryTransformer(IEngine engine, List<LayerBase<T>> layers, int queries, int width, int depth, int heads,
        int sourceWidth, double dropout)
    {
        if (width % heads != 0) throw new ArgumentException($"The width {width} must divide by the {heads} heads.", nameof(heads));
        _constructionEngine = engine;
        QueryCount = queries;
        _width = width;
        _heads = heads;
        _sourceWidth = sourceWidth;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        DropoutLayer<T>? Dropout()
        {
            if (dropout <= 0) return null;
            var layer = Add(new DropoutLayer<T>(dropout));
            layer.SetTrainingMode(false);
            _dropouts.Add(layer);
            return layer;
        }
        LayerNormalizationLayer<T> Norm() => Add(new LayerNormalizationLayer<T>(width, NormEpsilon));
        DenseLayer<T> Linear(int inputs, int outputs) =>
            Add(SmartEditLayers.Linear<T>(inputs, outputs, new NormalInitializationStrategy<T>(0.0, InitializerRange)));
        Attention Attend(int source) => new(Linear(width, width), Linear(source, width), Linear(source, width), Linear(width, width),
            Norm(), Dropout(), Dropout(), source);

        _queries = Add(new BiasFreeLinearLayer<T>(queries, width, deferAllocation: true, new NormalInitializationStrategy<T>(0.0, InitializerRange)));
        _inputNorm = Norm();
        _inputDropout = Dropout();
        for (int i = 0; i < depth; i++)
            _blocks.Add(new Block(Attend(width), i % CrossAttentionFrequency == 0 ? Attend(sourceWidth) : null,
                Linear(width, 4 * width), Linear(4 * width, width), Norm(), Dropout()));
    }

    /// <summary>How many states the transformer produces.</summary>
    public int QueryCount { get; }

    /// <summary>Whether dropout is active. A new network starts in inference mode.</summary>
    public bool Training
    {
        get => _training;
        set
        {
            _training = value;
            foreach (var dropout in _dropouts) dropout.SetTrainingMode(value);
        }
    }

    /// <summary>The states <c>[1, QueryCount, width]</c> read from <paramref name="source"/> <c>[1, tokens, source width]</c>.</summary>
    public Tensor<T> Forward(Tensor<T> source)
    {
        var states = _engine.Reshape(source, new[] { source.Shape[1], _sourceWidth });
        var x = Drop(_inputDropout, _inputNorm.Forward(_queries.Weights));
        foreach (var block in _blocks)
        {
            x = Attend(block.SelfAttention, x, x);
            if (block.CrossAttention is { } cross) x = Attend(cross, x, states);
            var hidden = block.Down.Forward(ActivationHelper.ExactGelu(block.Up.Forward(x), _engine));
            x = block.Norm.Forward(_engine.TensorAdd(Drop(block.Dropout, hidden), x));
        }
        return _engine.Reshape(x, new[] { 1, QueryCount, _width });
    }

    private static Tensor<T> Drop(DropoutLayer<T>? dropout, Tensor<T> x) => dropout is null ? x : dropout.Forward(x);

    private Tensor<T> Attend(Attention attention, Tensor<T> x, Tensor<T> source)
    {
        int queries = x.Shape[0], keys = source.Shape[0], size = _width / _heads;
        Tensor<T> Heads(Tensor<T> rows, int length) =>
            _engine.TensorPermute(_engine.Reshape(rows, new[] { length, _heads, size }), new[] { 1, 0, 2 });
        var scores = _engine.TensorMultiplyScalar(
            _engine.BatchMatMul(Heads(attention.Query.Forward(x), queries),
                _engine.TensorPermute(Heads(attention.Key.Forward(source), keys), new[] { 0, 2, 1 })),
            NumOps.FromDouble(1.0 / Math.Sqrt(size)));
        var weights = Drop(attention.WeightDropout, _engine.Softmax(scores, axis: 2));
        var context = _engine.Reshape(
            _engine.TensorPermute(_engine.BatchMatMul(weights, Heads(attention.Value.Forward(source), keys)), new[] { 1, 0, 2 }),
            new[] { queries, _width });
        return attention.Norm.Forward(_engine.TensorAdd(Drop(attention.OutputDropout, attention.Output.Forward(context)), x));
    }

    /// <summary>Loads the published names: <c>sd_query_tokens</c> and <c>sd_qformer.*</c>.</summary>
    public void Load(TorchTensorSource source)
    {
        var queries = _queries.Weights;
        source.CopyTo("sd_query_tokens", new[] { 1, QueryCount, _width }, queries);
        _engine.InvalidatePersistentTensor(queries);
        source = source.WithPrefix("sd_qformer.");
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs) =>
            TorchParameters.Linear(_engine, layer, inputs, outputs, source, name + ".weight", name + ".bias");
        void Norm(LayerNormalizationLayer<T> layer, string name) =>
            TorchParameters.LayerNorm(_engine, layer, source, name + ".weight", name + ".bias");
        void Attention(Attention attention, string name)
        {
            Linear(attention.Query, name + ".self.query", _width, _width);
            Linear(attention.Key, name + ".self.key", attention.SourceWidth, _width);
            Linear(attention.Value, name + ".self.value", attention.SourceWidth, _width);
            Linear(attention.Output, name + ".output.dense", _width, _width);
            Norm(attention.Norm, name + ".output.LayerNorm");
        }
        Norm(_inputNorm, "embeddings.LayerNorm");
        for (int i = 0; i < _blocks.Count; i++)
        {
            string name = $"encoder.layer.{i}";
            Attention(_blocks[i].SelfAttention, name + ".attention");
            if (_blocks[i].CrossAttention is { } cross) Attention(cross, name + ".crossattention");
            Linear(_blocks[i].Up, name + ".intermediate_query.dense", _width, 4 * _width);
            Linear(_blocks[i].Down, name + ".output_query.dense", 4 * _width, _width);
            Norm(_blocks[i].Norm, name + ".output_query.LayerNorm");
        }
    }
}

/// <summary>Layer construction shared by SmartEdit's parts.</summary>
internal static class SmartEditLayers
{
    /// <summary>A linear layer whose sizes are known now and whose weights are allocated at first use.</summary>
    public static DenseLayer<T> Linear<T>(int inputs, int outputs, IInitializationStrategy<T>? initialization = null)
    {
        var layer = new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>(), initialization);
        Declare(layer, inputs);
        return layer;
    }

    /// <summary>Tells a layer its input width without allocating its weights, so that the model can count them.</summary>
    public static void Declare<T>(LayerBase<T> layer, int inputs) =>
        LayerBase<T>.RunShapeInference(() => layer.Forward(new Tensor<T>(new[] { 1, inputs })));
}
