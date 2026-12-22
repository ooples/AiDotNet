using AiDotNet.ActivationFunctions;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Validation;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// CSDI's denoising network epsilon_theta (Tashiro et al. 2021, arXiv:2107.03502, Sec. 4.3 and Appendix E), after the
/// authors' <c>diff_CSDI</c>.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// A window of K features and W steps enters as two channels, the observed values and the noisy values of everything
/// else. Each residual block adds the diffusion step, attends over the steps of each feature and then over the features of
/// each step, adds the side information (a sinusoidal embedding of the time step, a learned embedding of the feature and
/// the mask of observed values) and passes a gated activation. The skip outputs are summed and mapped back to one channel.
/// </para>
/// <para>
/// The authors' 1x1 convolutions are dense layers here, because the channels are the last axis. With one feature the
/// attention over features is left out: the authors skip it too, so its weights would never train.
/// </para>
/// <para>
/// The layers are published in a fixed order. A deserialize or clone replaces the owning model's layer instances, so the
/// model calls <see cref="BindTo"/> before each forward.
/// </para>
/// </remarks>
internal sealed class CSDINetwork<T>
{
    /// <summary>The feed-forward width of the authors' transformer layers, which does not follow the channels.</summary>
    private const int FeedForwardWidth = 64;

    private readonly int _features;
    private readonly int _channels;
    private readonly int _heads;
    private readonly int _embeddingWidth;
    private readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    private readonly List<int> _inputWidths = new();
    private ILayer<T>[] _layers;
    private readonly int _dropoutIndex = -1;
    private readonly int _firstBlock;
    private readonly int _blockSize;
    private readonly int _blocks;

    /// <summary>Builds the network. A dropout of 0 leaves the dropout layer out.</summary>
    public CSDINetwork(
        int features, int channels, int blocks, int heads, int embeddingWidth, int featureEmbeddingWidth, double dropout)
    {
        Guard.Positive(features, nameof(features));
        Guard.Positive(channels, nameof(channels));
        Guard.Positive(blocks, nameof(blocks));
        Guard.Positive(heads, nameof(heads));
        Guard.Positive(embeddingWidth, nameof(embeddingWidth));
        Guard.Positive(featureEmbeddingWidth, nameof(featureEmbeddingWidth));
        if (channels % heads != 0)
            throw new ArgumentException($"CSDI's hidden dimension ({channels}) must be divisible by its number of heads ({heads}).");
        if (!(dropout >= 0 && dropout < 1))
            throw new ArgumentOutOfRangeException(nameof(dropout), dropout, "The dropout rate must be at least 0 and below 1.");

        _features = features;
        _channels = channels;
        _blocks = blocks;
        _heads = heads;
        _embeddingWidth = embeddingWidth;

        var layers = new List<ILayer<T>>();
        void Add(int inputWidth, ILayer<T> layer)
        {
            _inputWidths.Add(inputWidth);
            layers.Add(layer);
        }

        DenseLayer<T> Linear(int width) => new(width, (IActivationFunction<T>?)null);
        // The authors' 1x1 convolutions start from Kaiming's normal distribution.
        DenseLayer<T> Pointwise(int width) =>
            new(width, (IActivationFunction<T>?)null, new HeInitializationStrategy<T>(useNormal: true));
        void AddTransformerLayer()
        {
            for (int i = 0; i < 4; i++) Add(channels, Linear(channels));
            Add(channels, new LayerNormalizationLayer<T>(channels, 1e-5));
            Add(channels, new DenseLayer<T>(FeedForwardWidth, (IActivationFunction<T>)new GELUActivation<T>()));
            Add(FeedForwardWidth, Linear(channels));
            Add(channels, new LayerNormalizationLayer<T>(channels, 1e-5));
        }

        Add(2, Pointwise(channels));
        // Applied to the identity matrix this is a table with one learned row per feature.
        Add(features, new DenseLayer<T>(
            featureEmbeddingWidth, (IActivationFunction<T>?)null,
            new NormalInitializationStrategy<T>(0.0, 1.0), BiasMode.Never));
        Add(embeddingWidth, new DenseLayer<T>(embeddingWidth, (IActivationFunction<T>)new SiLUActivation<T>()));
        Add(embeddingWidth, new DenseLayer<T>(embeddingWidth, (IActivationFunction<T>)new SiLUActivation<T>()));
        if (dropout > 0)
        {
            _dropoutIndex = layers.Count;
            Add(channels, new DropoutLayer<T>(dropout));
        }

        _firstBlock = layers.Count;
        for (int block = 0; block < blocks; block++)
        {
            Add(embeddingWidth, Linear(channels));
            AddTransformerLayer();
            if (features > 1) AddTransformerLayer();
            Add(channels, Pointwise(2 * channels));
            Add(embeddingWidth + featureEmbeddingWidth + 1, Pointwise(2 * channels));
            Add(channels, Pointwise(2 * channels));
        }

        _blockSize = (layers.Count - _firstBlock) / blocks;
        Add(channels, Pointwise(channels));
        // Zero-initialized, as in the authors' code: the untrained network predicts no noise.
        Add(channels, new DenseLayer<T>(1, (IActivationFunction<T>?)null, new ZeroInitializationStrategy<T>()));
        _layers = layers.ToArray();
    }

    /// <summary>The layers in their fixed order, for the owning model to publish.</summary>
    public IReadOnlyList<ILayer<T>> Layers => _layers;

    /// <summary>The width each layer reads, in the order of <see cref="Layers"/>.</summary>
    public IReadOnlyList<int> InputWidths => _inputWidths;

    /// <summary>Takes the owning model's layers, refusing a list of other types than this layout has.</summary>
    public void BindTo(IReadOnlyList<ILayer<T>> layers)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        if (layers.Count != _layers.Length)
            throw new InvalidOperationException($"CSDI with these options has {_layers.Length} layers but got {layers.Count}.");
        for (int i = 0; i < _layers.Length; i++)
        {
            if (layers[i].GetType() != _layers[i].GetType())
                throw new InvalidOperationException(
                    $"CSDI's layer {i} is a {_layers[i].GetType().Name} but the given one is a {layers[i].GetType().Name}.");
        }

        _layers = layers.ToArray();
    }

    /// <summary>The diffusion-step embedding: sin and cos of step x 10^(4i / (half - 1)), [steps, width].</summary>
    public Tensor<T> StepEmbedding(IReadOnlyList<int> steps)
        => Sinusoids(steps, i => Math.Pow(10.0, 4.0 * i / Math.Max(1, (_embeddingWidth + 1) / 2 - 1)));

    // The embedding of the window's time steps: sin and cos of step / 10000^(2i / width), [steps, width].
    private Tensor<T> TimeEmbedding(int steps)
        => Sinusoids(Enumerable.Range(0, steps).ToArray(), i => Math.Pow(10000.0, -2.0 * i / _embeddingWidth));

    private Tensor<T> Sinusoids(IReadOnlyList<int> positions, Func<int, double> frequency)
    {
        int half = (_embeddingWidth + 1) / 2;
        var frequencies = Enumerable.Range(0, half).Select(frequency).ToArray();
        var values = positions
            .SelectMany(position => Enumerable.Range(0, _embeddingWidth).Select(i => _numOps.FromDouble(
                i < half ? Math.Sin(position * frequencies[i]) : Math.Cos(position * frequencies[i - half]))))
            .ToArray();
        return new Tensor<T>(new[] { positions.Count, _embeddingWidth }, new Vector<T>(values));
    }

    /// <summary>
    /// The noise in every position of the windows <paramref name="noisy"/> [N, K, W], as [N, K, W].
    /// </summary>
    /// <param name="engine">The engine that records the operations.</param>
    /// <param name="known">The observed values, 0 elsewhere: [N, K, W], or [1, K, W] shared by all rows.</param>
    /// <param name="noisy">The noisy values, 0 where a value is observed.</param>
    /// <param name="mask">1 where a value is observed and 0 elsewhere, in the shape of <paramref name="known"/>.</param>
    /// <param name="stepEmbedding"><see cref="StepEmbedding"/> of the diffusion step: [N, width], or [1, width].</param>
    public Tensor<T> PredictNoise(IEngine engine, Tensor<T> known, Tensor<T> noisy, Tensor<T> mask, Tensor<T> stepEmbedding)
    {
        int rows = noisy.Shape[0], window = noisy.Shape[2], cells = _features * window;
        var hiddenShape = new[] { rows, cells, _channels };

        Tensor<T> Expand(Tensor<T> value, int[] shape)
            => value.Shape.ToArray().SequenceEqual(shape) ? value : engine.TensorBroadcastTo(value, shape).Contiguous();
        Tensor<T> Drop(Tensor<T> value) => _dropoutIndex < 0 ? value : _layers[_dropoutIndex].Forward(value);

        var observedChannel = Expand(
            engine.Reshape(known, new[] { known.Shape[0], cells, 1 }), new[] { rows, cells, 1 });
        var x = engine.ReLU(_layers[0].Forward(engine.TensorConcatenate(
            new[] { observedChannel, engine.Reshape(noisy, new[] { rows, cells, 1 }) }, 2)));
        var step = _layers[3].Forward(_layers[2].Forward(stepEmbedding));
        var side = SideInformation(engine, mask, window, Expand);

        T residualScale = _numOps.FromDouble(1.0 / Math.Sqrt(2.0));
        Tensor<T>? skips = null;
        for (int block = 0; block < _blocks; block++)
        {
            int next = _firstBlock + block * _blockSize;
            var stepBias = _layers[next++].Forward(step);
            var y = engine.TensorAdd(
                x, Expand(engine.Reshape(stepBias, new[] { stepBias.Shape[0], 1, _channels }), hiddenShape));

            // Over the steps of each feature.
            y = TransformerLayer(engine, next, engine.Reshape(y, new[] { rows * _features, window, _channels }), Drop);
            next += TransformerLayerSize;

            // Over the features of each step.
            if (_features > 1)
            {
                var byStep = engine.TensorPermute(
                    engine.Reshape(y, new[] { rows, _features, window, _channels }), new[] { 0, 2, 1, 3 }).Contiguous();
                byStep = TransformerLayer(
                    engine, next, engine.Reshape(byStep, new[] { rows * window, _features, _channels }), Drop);
                y = engine.TensorPermute(
                    engine.Reshape(byStep, new[] { rows, window, _features, _channels }), new[] { 0, 2, 1, 3 }).Contiguous();
                next += TransformerLayerSize;
            }

            var gated = engine.TensorAdd(
                _layers[next].Forward(engine.Reshape(y, hiddenShape)),
                Expand(_layers[next + 1].Forward(side), new[] { rows, cells, 2 * _channels }));
            y = _layers[next + 2].Forward(engine.TensorMultiply(
                engine.TensorSigmoid(engine.TensorNarrow(gated, 2, 0, _channels).Contiguous()),
                engine.TensorTanh(engine.TensorNarrow(gated, 2, _channels, _channels).Contiguous())));

            x = engine.TensorMultiplyScalar(
                engine.TensorAdd(x, engine.TensorNarrow(y, 2, 0, _channels).Contiguous()), residualScale);
            var skip = engine.TensorNarrow(y, 2, _channels, _channels).Contiguous();
            skips = skips is null ? skip : engine.TensorAdd(skips, skip);
        }

        var summed = engine.TensorMultiplyScalar(
            skips ?? throw new InvalidOperationException("CSDI's network has no residual blocks."),
            _numOps.FromDouble(1.0 / Math.Sqrt(_blocks)));
        int last = _layers.Length - 1;
        var noise = _layers[last].Forward(engine.ReLU(_layers[last - 1].Forward(summed)));
        return engine.Reshape(noise, new[] { rows, _features, window });
    }

    private Tensor<T> SideInformation(
        IEngine engine, Tensor<T> mask, int window, Func<Tensor<T>, int[], Tensor<T>> expand)
    {
        int rows = mask.Shape[0], cells = _features * window;
        var identity = new Vector<T>(Enumerable.Range(0, _features * _features)
            .Select(i => i % (_features + 1) == 0 ? _numOps.One : _numOps.Zero).ToArray());
        var table = _layers[1].Forward(new Tensor<T>(new[] { _features, _features }, identity));
        int width = table.Shape[1];

        var time = expand(
            engine.Reshape(TimeEmbedding(window), new[] { 1, 1, window, _embeddingWidth }),
            new[] { rows, _features, window, _embeddingWidth });
        var feature = expand(
            engine.Reshape(table, new[] { 1, _features, 1, width }), new[] { rows, _features, window, width });
        return engine.TensorConcatenate(new[]
        {
            engine.Reshape(time, new[] { rows, cells, _embeddingWidth }),
            engine.Reshape(feature, new[] { rows, cells, width }),
            engine.Reshape(mask, new[] { rows, cells, 1 }),
        }, 2);
    }

    private const int TransformerLayerSize = 8;

    // torch's TransformerEncoderLayer with its defaults: attention, then feed-forward, each normalized after its residual.
    private Tensor<T> TransformerLayer(IEngine engine, int first, Tensor<T> x, Func<Tensor<T>, Tensor<T>> drop)
    {
        var projections = new ArraySegment<ILayer<T>>(_layers, first, 4).ToArray();
        var attended = ProjectedAttention<T>.Attend(projections, x, x, x, _heads, drop);
        var hidden = _layers[first + 4].Forward(engine.TensorAdd(x, drop(attended)));
        var output = drop(_layers[first + 6].Forward(drop(_layers[first + 5].Forward(hidden))));
        return _layers[first + 7].Forward(engine.TensorAdd(hidden, output));
    }
}
