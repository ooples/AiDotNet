using AiDotNet.ActivationFunctions;
using AiDotNet.Finance.Base;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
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
/// </remarks>
internal sealed class CSDINetwork<T>
{
    /// <summary>The feed-forward width of the authors' transformer layers, which does not follow the channels.</summary>
    private const int FeedForwardWidth = 64;

    // The parts no option replaces. The others are named after their option.
    private const string FeatureTable = "FeatureTable";
    private const string Dropout = "Dropout";
    private const string StepProjection = "StepProjection";
    private const string Gate = "Gate";

    private readonly int _features;
    private readonly int _channels;
    private readonly int _heads;
    private readonly int _embeddingWidth;
    private readonly int _blocks;
    private readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    /// <summary>Builds the network of <paramref name="model"/>. A dropout of 0 leaves the dropout layer out.</summary>
    public CSDINetwork(object model, CSDIOptions<T> options)
    {
        Guard.Positive(options.NumFeatures, nameof(options.NumFeatures));
        Guard.Positive(options.HiddenDimension, nameof(options.HiddenDimension));
        Guard.Positive(options.NumResidualLayers, nameof(options.NumResidualLayers));
        Guard.Positive(options.NumHeads, nameof(options.NumHeads));
        Guard.Positive(options.TimeEmbeddingDim, nameof(options.TimeEmbeddingDim));
        Guard.Positive(options.FeatureEmbeddingDim, nameof(options.FeatureEmbeddingDim));
        if (options.HiddenDimension % options.NumHeads != 0)
            throw new ArgumentException(
                $"CSDI's hidden dimension ({options.HiddenDimension}) must be divisible by its number of heads ({options.NumHeads}).");
        if (!(options.DropoutRate >= 0 && options.DropoutRate < 1))
            throw new ArgumentOutOfRangeException(
                nameof(options), options.DropoutRate, "The dropout rate must be at least 0 and below 1.");

        _features = options.NumFeatures;
        _channels = options.HiddenDimension;
        _blocks = options.NumResidualLayers;
        _heads = options.NumHeads;
        _embeddingWidth = options.TimeEmbeddingDim;

        int channels = _channels, featureWidth = options.FeatureEmbeddingDim, window = 2 * options.SequenceLength;
        var hiddenCells = new[] { 1, _features * window, channels };
        var parts = new ForecastingLayerParts<T>(model, "CSDIOptions");

        parts.Add(nameof(options.InputProjectionFactory), options.InputProjectionFactory,
            new[] { 1, _features * window, 2 }, hiddenCells,
            new[] { (2, Pointwise(channels, new ReLUActivation<T>())) });
        // Applied to the identity matrix this is a table with one learned row per feature.
        parts.Add(FeatureTable, new[]
        {
            (_features, (ILayer<T>)new DenseLayer<T>(
                featureWidth, (IActivationFunction<T>?)null, new NormalInitializationStrategy<T>(0.0, 1.0), BiasMode.Never)),
        });
        parts.Add(nameof(options.DiffusionStepEmbeddingFactory), options.DiffusionStepEmbeddingFactory,
            new[] { 1, _embeddingWidth }, new[] { 1, _embeddingWidth },
            Enumerable.Range(0, 2).Select(_ => (_embeddingWidth, Linear(_embeddingWidth, new SiLUActivation<T>()))));
        if (options.DropoutRate > 0)
            parts.Add(Dropout, new[] { (channels, (ILayer<T>)new DropoutLayer<T>(options.DropoutRate)) });

        if (_features == 1)
            parts.RefuseUnused(
                nameof(options.FeatureLayerFactory), options.FeatureLayerFactory, "one feature needs no attention over features");
        var overTime = new[] { _features, window, channels };
        var overFeatures = new[] { window, _features, channels };
        for (int block = 0; block < _blocks; block++)
        {
            parts.Add(StepProjection, new[] { (_embeddingWidth, Linear(channels)) });
            parts.Add(nameof(options.TimeLayerFactory), options.TimeLayerFactory, overTime, overTime, TransformerLayers());
            if (_features > 1)
                parts.Add(nameof(options.FeatureLayerFactory), options.FeatureLayerFactory,
                    overFeatures, overFeatures, TransformerLayers());
            parts.Add(Gate, new[]
            {
                (channels, Pointwise(2 * channels)),
                (_embeddingWidth + featureWidth + 1, Pointwise(2 * channels)),
                (channels, Pointwise(2 * channels)),
            });
        }

        // The last layer starts at zero, as in the authors' code: the untrained network predicts no noise.
        parts.Add(nameof(options.OutputHeadFactory), options.OutputHeadFactory,
            hiddenCells, new[] { 1, _features * window, 1 }, new[]
            {
                (channels, Pointwise(channels, new ReLUActivation<T>())),
                (channels, (ILayer<T>)new DenseLayer<T>(1, (IActivationFunction<T>?)null, new ZeroInitializationStrategy<T>())),
            });
        Parts = parts;
    }

    /// <summary>The network's layers, for the owning model to publish and to bind before every use.</summary>
    public ForecastingLayerParts<T> Parts { get; }

    private static ILayer<T> Linear(int width, IActivationFunction<T>? activation = null) => new DenseLayer<T>(width, activation);

    // The authors' 1x1 convolutions start from Kaiming's normal distribution.
    private static ILayer<T> Pointwise(int width, IActivationFunction<T>? activation = null)
        => new DenseLayer<T>(width, activation, new HeInitializationStrategy<T>(useNormal: true));

    private IEnumerable<(int, ILayer<T>)> TransformerLayers()
    {
        for (int i = 0; i < 4; i++) yield return (_channels, Linear(_channels));
        yield return (_channels, new LayerNormalizationLayer<T>(_channels, 1e-5));
        yield return (_channels, Linear(FeedForwardWidth, new GELUActivation<T>()));
        yield return (FeedForwardWidth, Linear(_channels));
        yield return (_channels, new LayerNormalizationLayer<T>(_channels, 1e-5));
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
        var dropout = Parts.Has(Dropout) ? Parts.Layers(Dropout)[0] : null;

        Tensor<T> Expand(Tensor<T> value, int[] shape)
            => value.Shape.ToArray().SequenceEqual(shape) ? value : engine.TensorBroadcastTo(value, shape).Contiguous();
        Tensor<T> Drop(Tensor<T> value) => dropout is null ? value : dropout.Forward(value);
        Tensor<T> Attention(string part, int block, Tensor<T> value) => Parts.IsCustom(part)
            ? Parts.Run(part, block, value, value.Shape.ToArray()).Contiguous()
            : TransformerLayer(engine, Parts.Layers(part, block), value, Drop);

        var observedChannel = Expand(
            engine.Reshape(known, new[] { known.Shape[0], cells, 1 }), new[] { rows, cells, 1 });
        var x = Parts.Run(nameof(CSDIOptions<T>.InputProjectionFactory), 0, engine.TensorConcatenate(
            new[] { observedChannel, engine.Reshape(noisy, new[] { rows, cells, 1 }) }, 2), hiddenShape);
        var step = Parts.Run(
            nameof(CSDIOptions<T>.DiffusionStepEmbeddingFactory), 0, stepEmbedding, stepEmbedding.Shape.ToArray());
        var side = SideInformation(engine, mask, window, Expand);

        T residualScale = _numOps.FromDouble(1.0 / Math.Sqrt(2.0));
        Tensor<T>? skips = null;
        for (int block = 0; block < _blocks; block++)
        {
            var stepBias = Parts.Layers(StepProjection, block)[0].Forward(step);
            var y = engine.TensorAdd(
                x, Expand(engine.Reshape(stepBias, new[] { stepBias.Shape[0], 1, _channels }), hiddenShape));

            // Over the steps of each feature.
            y = Attention(nameof(CSDIOptions<T>.TimeLayerFactory), block,
                engine.Reshape(y, new[] { rows * _features, window, _channels }));

            // Over the features of each step.
            if (_features > 1)
            {
                var byStep = engine.TensorPermute(
                    engine.Reshape(y, new[] { rows, _features, window, _channels }), new[] { 0, 2, 1, 3 }).Contiguous();
                byStep = Attention(nameof(CSDIOptions<T>.FeatureLayerFactory), block,
                    engine.Reshape(byStep, new[] { rows * window, _features, _channels }));
                y = engine.TensorPermute(
                    engine.Reshape(byStep, new[] { rows, window, _features, _channels }), new[] { 0, 2, 1, 3 }).Contiguous();
            }

            var gate = Parts.Layers(Gate, block);
            var gated = engine.TensorAdd(
                gate[0].Forward(engine.Reshape(y, hiddenShape)),
                Expand(gate[1].Forward(side), new[] { rows, cells, 2 * _channels }));
            y = gate[2].Forward(engine.TensorMultiply(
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
        var noise = Parts.Run(nameof(CSDIOptions<T>.OutputHeadFactory), 0, summed, new[] { rows, cells, 1 });
        return engine.Reshape(noise.Contiguous(), new[] { rows, _features, window });
    }

    private Tensor<T> SideInformation(
        IEngine engine, Tensor<T> mask, int window, Func<Tensor<T>, int[], Tensor<T>> expand)
    {
        int rows = mask.Shape[0], cells = _features * window;
        var identity = new Vector<T>(Enumerable.Range(0, _features * _features)
            .Select(i => i % (_features + 1) == 0 ? _numOps.One : _numOps.Zero).ToArray());
        var table = Parts.Layers(FeatureTable)[0].Forward(new Tensor<T>(new[] { _features, _features }, identity));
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

    // torch's TransformerEncoderLayer with its defaults: attention, then feed-forward, each normalized after its residual.
    private Tensor<T> TransformerLayer(IEngine engine, ILayer<T>[] layers, Tensor<T> x, Func<Tensor<T>, Tensor<T>> drop)
    {
        var attended = ProjectedAttention<T>.Attend(layers, x, x, x, _heads, drop);
        var hidden = layers[4].Forward(engine.TensorAdd(x, drop(attended)));
        var output = drop(layers[6].Forward(drop(layers[5].Forward(hidden))));
        return layers[7].Forward(engine.TensorAdd(hidden, output));
    }
}
