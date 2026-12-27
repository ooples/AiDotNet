using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// CSDI's denoising network (Tashiro et al. 2021, arXiv:2107.03502): epsilon_theta(x_t, t | observed values) over the
/// whole window of features and time steps, the history observed and the horizon to be generated.
/// </summary>
/// <remarks>
/// <para>
/// Follows the authors' implementation (<c>diff_models.py</c>, <c>diff_CSDI</c>). Every point of the features x steps grid
/// has two input channels, its observed value and its noisy value, that a 1x1 convolution maps to the hidden channels. Each
/// residual block adds a projection of the diffusion step, runs one transformer layer over time and one over the features,
/// adds a projection of the side information (time embedding, learned feature embedding, observed mask), and gates the
/// result into a residual and a skip part. The skips are summed, scaled by 1/sqrt(blocks) and mapped to one channel.
/// </para>
/// <para>
/// With a single feature there is nothing to attend over, and the reference skips the feature layer; it is not built then.
/// </para>
/// </remarks>
internal sealed class CSDINetwork<T>
{
    // dim_feedforward of the reference's get_torch_trans.
    private const int FeedForwardDimension = 64;

    private readonly int _features;
    private readonly int _channels;
    private readonly int _residualLayers;
    private readonly int _heads;
    private readonly int _embeddingDim;
    private readonly int _featureEmbeddingDim;
    private readonly double _dropout;
    private readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    private readonly List<ILayer<T>> _layers = new();
    private IReadOnlyList<ILayer<T>>? _bindSource;

    private Conv1DLayer<T> _inputProjection;
    private DenseLayer<T> _stepProjection1;
    private DenseLayer<T> _stepProjection2;
    private LearnedPositionalEmbeddingLayer<T> _featureEmbedding;
    private readonly List<ResidualBlock> _blocks = new();
    private Conv1DLayer<T> _skipProjection;
    private Conv1DLayer<T> _outputProjection;

    /// <summary>Builds the network for the given hyperparameters.</summary>
    public CSDINetwork(int features, int channels, int residualLayers, int heads, int embeddingDim, int featureEmbeddingDim, double dropout)
    {
        if (features <= 0) throw new ArgumentOutOfRangeException(nameof(features));
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (residualLayers <= 0) throw new ArgumentOutOfRangeException(nameof(residualLayers));
        if (heads <= 0 || channels % heads != 0)
            throw new ArgumentOutOfRangeException(nameof(heads), $"CSDI's HiddenDimension ({channels}) must be a multiple of NumHeads ({heads}).");
        if (embeddingDim <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDim));
        if (featureEmbeddingDim <= 0) throw new ArgumentOutOfRangeException(nameof(featureEmbeddingDim));
        if (double.IsNaN(dropout) || dropout < 0 || dropout >= 1) throw new ArgumentOutOfRangeException(nameof(dropout));

        _features = features;
        _channels = channels;
        _residualLayers = residualLayers;
        _heads = heads;
        _embeddingDim = embeddingDim;
        _featureEmbeddingDim = featureEmbeddingDim;
        _dropout = dropout;
        Build();
    }

    /// <summary>The network's layers in their fixed order, for the owning model to publish.</summary>
    public IReadOnlyList<ILayer<T>> Layers => _layers;

    /// <summary>
    /// Points every role at the layer at the same position of <paramref name="layers"/>, refusing a list whose types or
    /// convolution settings differ from this layout. Does nothing when the roles already point there.
    /// </summary>
    public void BindTo(IReadOnlyList<ILayer<T>> layers)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        bool same = layers.Count == _layers.Count;
        for (int i = 0; same && i < _layers.Count; i++) same = ReferenceEquals(layers[i], _layers[i]);
        if (same) return;
        if (layers.Count != _layers.Count)
            throw new InvalidOperationException($"CSDI's network has {_layers.Count} layers; the supplied list has {layers.Count}.");

        var previous = _layers.ToList();
        _bindSource = layers;
        try
        {
            Build();
        }
        catch
        {
            _bindSource = previous;
            Build();
            throw;
        }
        finally
        {
            _bindSource = null;
        }
    }

    [System.Diagnostics.CodeAnalysis.MemberNotNull(
        nameof(_inputProjection), nameof(_stepProjection1), nameof(_stepProjection2), nameof(_featureEmbedding),
        nameof(_skipProjection), nameof(_outputProjection))]
    private void Build()
    {
        _layers.Clear();
        _blocks.Clear();
        var relu = (IActivationFunction<T>)new ReLUActivation<T>();

        _inputProjection = Add(new Conv1DLayer<T>(_channels, 1, padding: 0, activation: relu));
        _stepProjection1 = Add(new DenseLayer<T>(_embeddingDim, (IActivationFunction<T>)new SiLUActivation<T>()));
        _stepProjection2 = Add(new DenseLayer<T>(_embeddingDim, (IActivationFunction<T>)new SiLUActivation<T>()));
        _featureEmbedding = Add(new LearnedPositionalEmbeddingLayer<T>(_features, _featureEmbeddingDim));
        for (int i = 0; i < _residualLayers; i++)
        {
            _blocks.Add(new ResidualBlock(
                Add(new DenseLayer<T>(_channels)),
                AddTransformer(),
                _features > 1 ? AddTransformer() : null,
                Add(new Conv1DLayer<T>(2 * _channels, 1, padding: 0)),
                Add(new Conv1DLayer<T>(2 * _channels, 1, padding: 0)),
                Add(new Conv1DLayer<T>(2 * _channels, 1, padding: 0))));
        }

        _skipProjection = Add(new Conv1DLayer<T>(_channels, 1, padding: 0, activation: relu));
        // The reference starts this projection at zero. Here it starts like every other layer, so that a forecast depends on
        // the window before the first training step too.
        _outputProjection = Add(new Conv1DLayer<T>(1, 1, padding: 0));
    }

    private TransformerLayer AddTransformer()
    {
        var identity = (IActivationFunction<T>)new IdentityActivation<T>();
        return new TransformerLayer(
            Add(new MultiHeadAttentionLayer<T>(_heads, _channels / _heads, activationFunction: identity)),
            _dropout > 0 ? Add(new DropoutLayer<T>(_dropout)) : null,
            Add(new LayerNormalizationLayer<T>(_channels)),
            Add(new DenseLayer<T>(FeedForwardDimension, (IActivationFunction<T>)new GELUActivation<T>())),
            _dropout > 0 ? Add(new DropoutLayer<T>(_dropout)) : null,
            Add(new DenseLayer<T>(_channels, identity)),
            _dropout > 0 ? Add(new DropoutLayer<T>(_dropout)) : null,
            Add(new LayerNormalizationLayer<T>(_channels)));
    }

    private TLayer Add<TLayer>(TLayer layer) where TLayer : class, ILayer<T>
    {
        if (_bindSource is not null)
        {
            int index = _layers.Count;
            if (index >= _bindSource.Count || _bindSource[index] is not TLayer existing)
                throw new InvalidOperationException(
                    $"The layer list does not match CSDI's layout at position {index}: expected {typeof(TLayer).Name}, " +
                    $"found {(index < _bindSource.Count ? _bindSource[index].GetType().Name : "the end")}.");
            if (existing is Conv1DLayer<T> boundConvolution && layer is Conv1DLayer<T> layoutConvolution)
                RequireSameConvolution(index, layoutConvolution, boundConvolution);
            layer = existing;
        }

        _layers.Add(layer);
        return layer;
    }

    private static void RequireSameConvolution(int index, Conv1DLayer<T> layout, Conv1DLayer<T> bound)
    {
        var expected = layout.GetMetadata();
        var found = bound.GetMetadata();
        foreach (var key in new[] { "OutputChannels", "KernelSize", "Dilation", "Stride", "Padding", "Groups" })
        {
            expected.TryGetValue(key, out var want);
            found.TryGetValue(key, out var got);
            if (!string.Equals(want, got, StringComparison.Ordinal))
                throw new InvalidOperationException(
                    $"The layer list does not match CSDI's layout at position {index}: the Conv1DLayer's {key} is " +
                    $"{got ?? "unset"}, but the layout needs {want ?? "unset"}.");
        }
    }

    /// <summary>
    /// Predicts the noise in <paramref name="noisy"/> <c>[N, H]</c>, the horizon of the first feature, given the history of
    /// all features <paramref name="observed"/> <c>[N, K, L]</c> and the embedding of each row's diffusion step,
    /// <paramref name="stepEmbedding"/> <c>[N, E]</c>. Returns <c>[N, H]</c>.
    /// </summary>
    public Tensor<T> PredictNoise(IEngine engine, Tensor<T> noisy, Tensor<T> observed, Tensor<T> stepEmbedding)
    {
        if (noisy is null) throw new ArgumentNullException(nameof(noisy));
        if (observed is null) throw new ArgumentNullException(nameof(observed));
        if (stepEmbedding is null) throw new ArgumentNullException(nameof(stepEmbedding));
        if (observed.Rank != 3 || observed.Shape[1] != _features || observed.Shape[0] != noisy.Shape[0])
            throw new ArgumentException(
                $"CSDI's network takes a history of [{noisy.Shape[0]}, {_features}, L]; got [{string.Join(", ", observed.Shape.ToArray())}].",
                nameof(observed));
        int n = noisy.Shape[0], horizon = noisy.Shape[1], history = observed.Shape[2];
        int window = history + horizon, grid = _features * window;

        // Channel 0 holds the observed values and channel 1 the noisy ones, each zero where the other one is given. The
        // grid is laid out feature by feature, so the first feature's horizon is [history, window).
        var known = engine.Reshape(
            engine.TensorConcatenate(new[] { observed, new Tensor<T>(new[] { n, _features, horizon }) }, axis: 2), new[] { n, 1, grid });
        var generated = engine.TensorConcatenate(new[] { new Tensor<T>(new[] { n, history }), noisy }, axis: 1);
        if (_features > 1)
            generated = engine.TensorConcatenate(new[] { generated, new Tensor<T>(new[] { n, grid - window }) }, axis: 1);
        var x = _inputProjection.Forward(
            engine.TensorConcatenate(new[] { known, engine.Reshape(generated, new[] { n, 1, grid }) }, axis: 1));

        var step = _stepProjection2.Forward(_stepProjection1.Forward(stepEmbedding));
        var side = SideInformation(engine, history, horizon);
        var channelShape = new[] { n, _channels, grid };
        var gatedShape = new[] { n, 2 * _channels, grid };
        T residualScale = _numOps.FromDouble(1.0 / Math.Sqrt(2.0));
        Tensor<T>? skipSum = null;
        foreach (var block in _blocks)
        {
            var y = engine.TensorAdd(x, engine.TensorBroadcastTo(
                engine.Reshape(block.StepProjection.Forward(step), new[] { n, _channels, 1 }), channelShape));
            y = Attend(engine, block, y, n, window);
            y = engine.TensorAdd(block.MiddleProjection.Forward(y),
                engine.TensorBroadcastTo(block.SideProjection.Forward(side), gatedShape));
            var gate = engine.TensorNarrow(y, 1, 0, _channels);
            var filter = engine.TensorNarrow(y, 1, _channels, _channels);
            y = block.OutputProjection.Forward(engine.TensorMultiply(engine.TensorSigmoid(gate), engine.TensorTanh(filter)));
            x = engine.TensorMultiplyScalar(engine.TensorAdd(x, engine.TensorNarrow(y, 1, 0, _channels)), residualScale);
            var skip = engine.TensorNarrow(y, 1, _channels, _channels);
            skipSum = skipSum is null ? skip : engine.TensorAdd(skipSum, skip);
        }

        var summed = engine.TensorMultiplyScalar(
            skipSum ?? throw new InvalidOperationException("CSDI's network has no residual blocks."),
            _numOps.FromDouble(1.0 / Math.Sqrt(_blocks.Count)));
        var output = _outputProjection.Forward(_skipProjection.Forward(summed));
        return engine.TensorNarrow(engine.Reshape(output, new[] { n, grid }), 1, history, horizon);
    }

    // The transformer layer over the time steps of each feature, then the one over the features at each time step.
    private Tensor<T> Attend(IEngine engine, ResidualBlock block, Tensor<T> x, int n, int window)
    {
        var y = engine.TensorPermute(engine.Reshape(x, new[] { n, _channels, _features, window }), new[] { 0, 2, 3, 1 });
        y = Encode(engine, block.TimeLayer, engine.Reshape(y, new[] { n * _features, window, _channels }));
        y = engine.Reshape(y, new[] { n, _features, window, _channels });
        if (block.FeatureLayer is { } featureLayer)
        {
            y = engine.Reshape(engine.TensorPermute(y, new[] { 0, 2, 1, 3 }), new[] { n * window, _features, _channels });
            y = engine.Reshape(Encode(engine, featureLayer, y), new[] { n, window, _features, _channels });
            y = engine.TensorPermute(y, new[] { 0, 2, 1, 3 });
        }

        return engine.Reshape(engine.TensorPermute(y, new[] { 0, 3, 1, 2 }), new[] { n, _channels, _features * window });
    }

    // torch's TransformerEncoderLayer with its default normalization after each part.
    private Tensor<T> Encode(IEngine engine, TransformerLayer layer, Tensor<T> x)
    {
        int rows = x.Shape[0], tokens = x.Shape[1];
        var attended = layer.Attention.Forward(x);
        if (layer.AttentionDropout is not null) attended = layer.AttentionDropout.Forward(attended);
        x = layer.AttentionNorm.Forward(engine.TensorAdd(x, attended));

        var fed = layer.Up.Forward(engine.Reshape(x, new[] { rows * tokens, _channels }));
        if (layer.InnerDropout is not null) fed = layer.InnerDropout.Forward(fed);
        fed = engine.Reshape(layer.Down.Forward(fed), new[] { rows, tokens, _channels });
        if (layer.OuterDropout is not null) fed = layer.OuterDropout.Forward(fed);
        return layer.FeedForwardNorm.Forward(engine.TensorAdd(x, fed));
    }

    // [1, E + F + 1, K * W]: the sinusoidal embedding of each time step, the learned one of each feature, and the mask that is
    // one where the value is observed.
    private Tensor<T> SideInformation(IEngine engine, int history, int horizon)
    {
        int window = history + horizon;
        int half = (_embeddingDim + 1) / 2;
        var frequencies = engine.Reshape(
            engine.TensorExp(engine.TensorMultiplyScalar(
                engine.TensorArange<T>(0, half, 1), _numOps.FromDouble(-2.0 * Math.Log(10000.0) / _embeddingDim))),
            new[] { half, 1 });
        var shape = new[] { half, window };
        var phase = engine.TensorMultiply(
            engine.TensorBroadcastTo(frequencies, shape),
            engine.TensorBroadcastTo(engine.Reshape(engine.TensorArange<T>(0, window, 1), new[] { 1, window }), shape));
        var time = engine.TensorConcatenate(new[] { engine.TensorSin(phase), engine.TensorCos(phase) }, axis: 0);
        if (2 * half > _embeddingDim) time = engine.TensorNarrow(time, 0, 0, _embeddingDim);

        var observed = engine.TensorFullLike(new Tensor<T>(new[] { 1, 1, history }), _numOps.One);
        var ofOneFeature = engine.TensorConcatenate(new[]
        {
            engine.Reshape(time, new[] { 1, _embeddingDim, window }),
            engine.TensorConcatenate(new[] { observed, new Tensor<T>(new[] { 1, 1, horizon }) }, axis: 2),
        }, axis: 1);
        var ofEveryFeature = _features == 1
            ? ofOneFeature
            : engine.TensorConcatenate(Enumerable.Repeat(ofOneFeature, _features).ToArray(), axis: 2);

        // The layer adds its table to the input, so zeros give the table itself: [1, K, F].
        var embedding = engine.TensorPermute(
            _featureEmbedding.Forward(new Tensor<T>(new[] { 1, _features, _featureEmbeddingDim })), new[] { 0, 2, 1 });
        var feature = engine.Reshape(
            engine.TensorBroadcastTo(
                engine.Reshape(embedding, new[] { _featureEmbeddingDim, _features, 1 }),
                new[] { _featureEmbeddingDim, _features, window }),
            new[] { 1, _featureEmbeddingDim, _features * window });
        return engine.TensorConcatenate(new[] { ofEveryFeature, feature }, axis: 1);
    }

    /// <summary>One transformer encoder layer.</summary>
    private sealed class TransformerLayer
    {
        public TransformerLayer(MultiHeadAttentionLayer<T> attention, DropoutLayer<T>? attentionDropout,
            LayerNormalizationLayer<T> attentionNorm, DenseLayer<T> up, DropoutLayer<T>? innerDropout, DenseLayer<T> down,
            DropoutLayer<T>? outerDropout, LayerNormalizationLayer<T> feedForwardNorm)
        {
            Attention = attention;
            AttentionDropout = attentionDropout;
            AttentionNorm = attentionNorm;
            Up = up;
            InnerDropout = innerDropout;
            Down = down;
            OuterDropout = outerDropout;
            FeedForwardNorm = feedForwardNorm;
        }

        public MultiHeadAttentionLayer<T> Attention { get; }
        public DropoutLayer<T>? AttentionDropout { get; }
        public LayerNormalizationLayer<T> AttentionNorm { get; }
        public DenseLayer<T> Up { get; }
        public DropoutLayer<T>? InnerDropout { get; }
        public DenseLayer<T> Down { get; }
        public DropoutLayer<T>? OuterDropout { get; }
        public LayerNormalizationLayer<T> FeedForwardNorm { get; }
    }

    /// <summary>One gated residual block with its two attentions.</summary>
    private sealed class ResidualBlock
    {
        public ResidualBlock(DenseLayer<T> stepProjection, TransformerLayer timeLayer, TransformerLayer? featureLayer,
            Conv1DLayer<T> middleProjection, Conv1DLayer<T> sideProjection, Conv1DLayer<T> outputProjection)
        {
            StepProjection = stepProjection;
            TimeLayer = timeLayer;
            FeatureLayer = featureLayer;
            MiddleProjection = middleProjection;
            SideProjection = sideProjection;
            OutputProjection = outputProjection;
        }

        public DenseLayer<T> StepProjection { get; }
        public TransformerLayer TimeLayer { get; }
        public TransformerLayer? FeatureLayer { get; }
        public Conv1DLayer<T> MiddleProjection { get; }
        public Conv1DLayer<T> SideProjection { get; }
        public Conv1DLayer<T> OutputProjection { get; }
    }
}
