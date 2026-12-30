using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using TorchParameters = AiDotNet.TextToSpeech.CodecBased.TorchParameters;

namespace AiDotNet.Audio;

/// <summary>
/// The ECAPA-TDNN encoder (Desplanques et al. 2020, arXiv:2005.07143), built from real 1-D
/// convolutions over time and shared by every model that uses it.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The layout follows the paper's Figure 2 and the SpeechBrain reference (<c>ECAPA_TDNN</c>), whose
/// hyper-parameter lists this class takes verbatim: <c>channels</c>, <c>kernelSizes</c> and
/// <c>dilations</c> each hold one entry per stage, where stage 0 is the frame-level TDNN block, the
/// middle entries are SE-Res2Blocks and the last entry is the multi-layer feature aggregation (MFA)
/// convolution. The paper's C=1024 model is <c>[1024, 1024, 1024, 1024, 3072]</c>,
/// <c>[5, 3, 3, 3, 1]</c>, <c>[1, 2, 3, 4, 1]</c>.
/// </para>
/// <list type="bullet">
/// <item>TDNN block: Conv1d, ReLU, BatchNorm1d.</item>
/// <item>SE-Res2Block: TDNN 1x1, a Res2Net block of <c>scale - 1</c> dilated TDNN blocks over channel
/// splits (y1 = x1, yi = TDNN(xi + y(i-1))), TDNN 1x1, squeeze-excitation over the time mean, and a
/// residual connection (with a 1x1 shortcut when the width changes).</item>
/// <item>MFA: the SE-Res2Block outputs concatenated on the channel axis, then a TDNN block.</item>
/// <item>Channel- and context-dependent attentive statistics pooling: the frame features are joined
/// with their global mean and standard deviation, scored by TDNN, tanh and a 1x1 convolution, softmaxed
/// over time, and reduced to a weighted mean and standard deviation.</item>
/// <item>BatchNorm1d over the pooled statistics and a linear projection to the embedding.</item>
/// </list>
/// <para>
/// Every step is an engine operation, so the gradient tape differentiates the whole encoder. The
/// layers are created once and exposed through <see cref="Layers"/>; the owning model publishes those
/// exact instances so training, serialization and clone walk the same weights the forward uses.
/// </para>
/// </remarks>
internal sealed class EcapaTdnnBackbone<T>
{
    private const double StatisticsEpsilon = 1e-12;

    private readonly int _res2NetScale;
    private readonly int[] _channels;
    private readonly int[] _kernelSizes;
    private readonly int[] _dilations;
    private readonly int _seChannels;
    private readonly int _attentionChannels;
    private readonly int _embeddingDimension;
    private readonly bool _sparkLayout;
    private readonly List<ILayer<T>> _layers = new();

    // Roles over _layers, assigned by Build.
    private TdnnBlock _frameBlock;
    private readonly List<SeRes2Block> _blocks = new();
    private TdnnBlock _mfaBlock;
    private TdnnBlock _attentionTdnn;
    private Conv1DLayer<T> _attentionScore;
    private BatchNormalizationLayer<T> _poolingNorm;
    private DenseLayer<T> _embedding;

    /// <summary>Creates the encoder.</summary>
    /// <param name="channels">Output width of each stage; the last is the MFA width.</param>
    /// <param name="kernelSizes">Kernel width of each stage (the SE-Res2Block entry is its Res2Net kernel).</param>
    /// <param name="dilations">Dilation of each stage.</param>
    /// <param name="res2NetScale">Number of Res2Net channel splits (8 in the paper).</param>
    /// <param name="seChannels">Squeeze-excitation bottleneck width (128 in the paper).</param>
    /// <param name="attentionChannels">Attentive-pooling bottleneck width (128 in the paper).</param>
    /// <param name="embeddingDimension">Width of the output embedding (192 in the paper).</param>
    public EcapaTdnnBackbone(
        int[] channels,
        int[] kernelSizes,
        int[] dilations,
        int res2NetScale,
        int seChannels,
        int attentionChannels,
        int embeddingDimension)
        : this(channels, kernelSizes, dilations, res2NetScale, seChannels, attentionChannels, embeddingDimension, false)
    {
    }

    /// <summary>Creates the SpeechBrain layout, or Spark's identity-last Res2 and unnormalized MFA/pooling variant.</summary>
    public EcapaTdnnBackbone(int[] channels, int[] kernelSizes, int[] dilations, int res2NetScale,
        int seChannels, int attentionChannels, int embeddingDimension, bool sparkLayout)
    {
        if (channels is null) throw new ArgumentNullException(nameof(channels));
        if (kernelSizes is null) throw new ArgumentNullException(nameof(kernelSizes));
        if (dilations is null) throw new ArgumentNullException(nameof(dilations));
        if (channels.Length < 3)
            throw new ArgumentException(
                "ECAPA-TDNN needs at least three stages: the frame-level TDNN block, one SE-Res2Block and the MFA convolution.",
                nameof(channels));
        if (kernelSizes.Length != channels.Length || dilations.Length != channels.Length)
            throw new ArgumentException(
                $"channels ({channels.Length}), kernelSizes ({kernelSizes.Length}) and dilations ({dilations.Length}) " +
                "must have one entry per stage.", nameof(kernelSizes));
        for (int i = 0; i < channels.Length; i++)
        {
            if (channels[i] <= 0) throw new ArgumentOutOfRangeException(nameof(channels), $"channels[{i}] must be positive.");
            if (kernelSizes[i] <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSizes), $"kernelSizes[{i}] must be positive.");
            if (dilations[i] <= 0) throw new ArgumentOutOfRangeException(nameof(dilations), $"dilations[{i}] must be positive.");
        }
        if (res2NetScale <= 0) throw new ArgumentOutOfRangeException(nameof(res2NetScale));
        if (seChannels <= 0) throw new ArgumentOutOfRangeException(nameof(seChannels));
        if (attentionChannels <= 0) throw new ArgumentOutOfRangeException(nameof(attentionChannels));
        if (embeddingDimension <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDimension));
        for (int i = 1; i < channels.Length - 1; i++)
        {
            if (channels[i] % res2NetScale != 0)
                throw new ArgumentException(
                    $"SE-Res2Block width channels[{i}] ({channels[i]}) must be divisible by the Res2Net scale ({res2NetScale}).",
                    nameof(res2NetScale));
        }

        _res2NetScale = res2NetScale;
        _channels = (int[])channels.Clone();
        _kernelSizes = (int[])kernelSizes.Clone();
        _dilations = (int[])dilations.Clone();
        _seChannels = seChannels;
        _attentionChannels = attentionChannels;
        _embeddingDimension = embeddingDimension;
        _sparkLayout = sparkLayout;

        Build();
    }

    /// <summary>The encoder's layers, in a fixed order, for the owning model to publish.</summary>
    public IReadOnlyList<ILayer<T>> Layers => _layers;

    /// <summary>
    /// The fewest frames a SpeechBrain-layout encoder with these kernels and dilations accepts: each "same"
    /// convolution reflects <c>dilation * (kernel - 1) / 2</c> frames, which needs more frames than that.
    /// Shape probes use at least this many frames.
    /// </summary>
    internal static int MinimumFrames(int[] kernelSizes, int[] dilations)
    {
        if (kernelSizes is null) throw new ArgumentNullException(nameof(kernelSizes));
        if (dilations is null) throw new ArgumentNullException(nameof(dilations));
        int pad = 0;
        for (int i = 0; i < Math.Min(kernelSizes.Length, dilations.Length); i++)
            pad = Math.Max(pad, dilations[i] * (kernelSizes[i] - 1) / 2);
        return pad + 1;
    }

    // The frame count of the shape probes: eight, or more where a dilated convolution's reflection needs it.
    private int ProbeFrames => _sparkLayout ? 8 : Math.Max(8, MinimumFrames(_kernelSizes, _dilations));

    /// <summary>Resolves Spark's frame convolutions from the known mel width, without a training forward.</summary>
    internal void ResolveSparkFrameParameters(int melChannels)
    {
        if (!_sparkLayout) throw new InvalidOperationException("Spark frame parameters require the Spark ECAPA layout.");
        ResolveFrameParameters(melChannels);
    }

    /// <summary>Resolves all ECAPA-TDNN layer shapes analytically from the mel feature width, without a dummy forward.</summary>
    internal void ResolveParameters(int melChannels)
    {
        int mfaWidth = ResolveFrameParameters(melChannels);
        _attentionTdnn.ResolveChannels(3 * mfaWidth);
        _attentionScore.ResolveFromShape(new[] { 1, _attentionChannels, 1 });
        _embedding.ResolveFromShape(new[] { 1, 2 * mfaWidth });
    }

    private int ResolveFrameParameters(int melChannels)
    {
        _frameBlock.ResolveChannels(melChannels);
        int aggregatedChannels = 0;
        for (int i = 0; i < _blocks.Count; i++)
        {
            _blocks[i].ResolveChannels(_channels[i], _channels[i + 1], _res2NetScale, _seChannels);
            aggregatedChannels += _channels[i + 1];
        }
        _mfaBlock.ResolveChannels(aggregatedChannels);
        return _channels[_channels.Length - 1];
    }

    /// <summary>Loads the frame encoder under Spark-TTS's original ECAPA names.</summary>
    internal void LoadSparkFrameWeights(Func<string, int[], double[]> read, int featureDimension) =>
        LoadSparkFrameWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read), featureDimension);

    /// <summary>Loads the frame encoder under Spark-TTS's original ECAPA names straight from <paramref name="read"/>.</summary>
    internal void LoadSparkFrameWeights(AiDotNet.ModelLoading.TorchTensorSource read, int featureDimension)
    {
        if (!_sparkLayout) throw new InvalidOperationException("Spark weights require the Spark ECAPA layout.");
        foreach (var norm in _layers.OfType<BatchNormalizationLayer<T>>()) norm.SetTrainingMode(false);
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            ForwardFrameFeatures(new Tensor<T>(new[] { 1, featureDimension, 5 }));
        _frameBlock.Load(read, "layer1.conv", "layer1.bn", featureDimension, _channels[0], _kernelSizes[0]);
        int previous = _channels[0];
        for (int i = 0; i < _blocks.Count; i++)
        {
            _blocks[i].Load(read, $"layer{i + 2}.se_res2block.", previous, _channels[i + 1],
                _kernelSizes[i + 1], _res2NetScale, _seChannels);
            previous = _channels[i + 1];
        }
        _mfaBlock.Load(read, "conv", null, _channels.Skip(1).Take(_channels.Length - 2).Sum(),
            _channels[_channels.Length - 1], _kernelSizes[_kernelSizes.Length - 1]);
    }

    /// <summary>
    /// Loads the whole encoder from a SpeechBrain <c>ECAPA_TDNN</c> state dict (<c>blocks.*</c>, <c>mfa</c>,
    /// <c>asp</c>, <c>asp_bn</c> and <c>fc</c>, as in speechbrain/spkrec-ecapa-voxceleb's embedding_model.ckpt).
    /// </summary>
    internal void LoadSpeechBrainWeights(AiDotNet.ModelLoading.TorchTensorSource read, int featureDimension)
    {
        if (read is null) throw new ArgumentNullException(nameof(read));
        if (_sparkLayout) throw new InvalidOperationException("SpeechBrain weights require the SpeechBrain ECAPA layout.");
        foreach (var norm in _layers.OfType<BatchNormalizationLayer<T>>()) norm.SetTrainingMode(false);
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            Forward(new Tensor<T>(new[] { 1, featureDimension, ProbeFrames }));
        _frameBlock.Load(read, "blocks.0.conv.conv", "blocks.0.norm.norm", featureDimension, _channels[0], _kernelSizes[0]);
        int previous = _channels[0];
        for (int i = 0; i < _blocks.Count; i++)
        {
            _blocks[i].LoadSpeechBrain(read, $"blocks.{i + 1}.", previous, _channels[i + 1],
                _kernelSizes[i + 1], _res2NetScale, _seChannels);
            previous = _channels[i + 1];
        }

        int width = _channels[_channels.Length - 1];
        _mfaBlock.Load(read, "mfa.conv.conv", "mfa.norm.norm", _channels.Skip(1).Take(_channels.Length - 2).Sum(),
            width, _kernelSizes[_kernelSizes.Length - 1]);
        _attentionTdnn.Load(read, "asp.tdnn.conv.conv", "asp.tdnn.norm.norm", 3 * width, _attentionChannels, 1);
        LoadConv(read, _attentionScore, "asp.conv.conv", _attentionChannels, width, 1);
        LoadBatchNorm(read, _poolingNorm, "asp_bn.norm", 2 * width);
        TorchParameters.Linear(AiDotNetEngine.Current, _embedding, 2 * width, _embeddingDimension, read,
            "fc.conv.weight", "fc.conv.bias", new[] { _embeddingDimension, 2 * width, 1 });
    }

    /// <summary>Loads Spark's ASTP attention and optional utterance embedding head.</summary>
    internal void LoadSparkPoolingWeights(Func<string, int[], double[]> read, bool includeProjection = true, string prefix = "pool.") =>
        LoadSparkPoolingWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read), includeProjection, prefix);

    /// <summary>Loads Spark's ASTP attention and optional utterance embedding head straight from <paramref name="read"/>.</summary>
    internal void LoadSparkPoolingWeights(AiDotNet.ModelLoading.TorchTensorSource read, bool includeProjection = true, string prefix = "pool.")
    {
        if (!_sparkLayout) throw new InvalidOperationException("Spark weights require the Spark ECAPA layout.");
        int width = _channels[_channels.Length - 1];
        foreach (var norm in _layers.OfType<BatchNormalizationLayer<T>>()) norm.SetTrainingMode(false);
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            PoolStatistics(new Tensor<T>(new[] { 1, width, 5 }));
        _attentionTdnn.Load(read, prefix + "linear1", null, 3 * width, _attentionChannels, 1);
        LoadConv(read, _attentionScore, prefix + "linear2", _attentionChannels, width, 1);
        if (!includeProjection) return;
        LoadBatchNorm(read, _poolingNorm, "bn", 2 * width);
        TorchParameters.Linear(AiDotNetEngine.Current, _embedding, 2 * width, _embeddingDimension, read, "linear.weight", "linear.bias");
    }

    internal Tensor<T> PoolStatistics(Tensor<T> features) => AttentiveStatisticsPooling(AiDotNetEngine.Current, features);

    private static void LoadConv(AiDotNet.ModelLoading.TorchTensorSource read, Conv1DLayer<T> layer, string name, int input, int output, int kernel) =>
        layer.LoadTorchWeights(read, name + ".weight", new[] { output, input, kernel }, name + ".bias");

    private static void LoadBatchNorm(AiDotNet.ModelLoading.TorchTensorSource read, BatchNormalizationLayer<T> layer, string name, int width) =>
        TorchParameters.BatchNorm(layer, read, name + ".", width);

    /// <summary>
    /// Points every role at the layers of <paramref name="layers"/>, position for position.
    /// </summary>
    /// <remarks>
    /// A deserialize or eager clone replaces the owning model's layer instances. The model rebinds its
    /// own layer-typed members, but not ones held inside this object, so the model calls this before a
    /// forward; it does nothing while the graph is still the one this encoder built or last bound.
    /// </remarks>
    /// <param name="layers">The model's current layers; the encoder's are its first entries.</param>
    public void BindTo(IReadOnlyList<ILayer<T>> layers)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        bool same = layers.Count >= _layers.Count;
        for (int i = 0; same && i < _layers.Count; i++)
        {
            same = ReferenceEquals(layers[i], _layers[i]);
        }

        if (same) return;

        // A graph that fails part-way (wrong type or channel contract) must leave the encoder exactly as
        // it was, not half-bound.
        var previous = (Layers: _layers.ToList(), Blocks: _blocks.ToList(), Frame: _frameBlock, Mfa: _mfaBlock,
            AttentionTdnn: _attentionTdnn, AttentionScore: _attentionScore, PoolingNorm: _poolingNorm,
            Embedding: _embedding);
        _bindSource = layers;
        try
        {
            _layers.Clear();
            _blocks.Clear();
            Build();
        }
        catch
        {
            _layers.Clear(); _layers.AddRange(previous.Layers);
            _blocks.Clear(); _blocks.AddRange(previous.Blocks);
            _frameBlock = previous.Frame;
            _mfaBlock = previous.Mfa;
            _attentionTdnn = previous.AttentionTdnn;
            _attentionScore = previous.AttentionScore;
            _poolingNorm = previous.PoolingNorm;
            _embedding = previous.Embedding;
            throw;
        }
        finally
        {
            _bindSource = null;
        }
    }

    [System.Diagnostics.CodeAnalysis.MemberNotNull(
        nameof(_frameBlock), nameof(_mfaBlock), nameof(_attentionTdnn),
        nameof(_attentionScore), nameof(_poolingNorm), nameof(_embedding))]
    private void Build()
    {
        _frameBlock = AddTdnn(_channels[0], _kernelSizes[0], _dilations[0]);

        int previousWidth = _channels[0];
        for (int i = 1; i < _channels.Length - 1; i++)
        {
            _blocks.Add(AddSeRes2Block(previousWidth, _channels[i], _kernelSizes[i], _dilations[i], _seChannels));
            previousWidth = _channels[i];
        }

        int mfaWidth = _channels[_channels.Length - 1];
        _mfaBlock = AddTdnn(mfaWidth, _kernelSizes[_kernelSizes.Length - 1], _dilations[_dilations.Length - 1], normalize: !_sparkLayout);

        _attentionTdnn = AddTdnn(_attentionChannels, 1, 1, normalize: !_sparkLayout, useRelu: !_sparkLayout);
        _attentionScore = Add(new Conv1DLayer<T>(mfaWidth, 1));
        _poolingNorm = Add(new BatchNormalizationLayer<T>(2 * mfaWidth));
        _embedding = Add(new DenseLayer<T>(_embeddingDimension, (IActivationFunction<T>)new IdentityActivation<T>()));
    }

    /// <summary>
    /// Encodes channel-first features <c>[B, F, T]</c> into embeddings <c>[B, embeddingDimension]</c>.
    /// </summary>
    public Tensor<T> Forward(Tensor<T> features)
    {
        if (features is null) throw new ArgumentNullException(nameof(features));
        if (features.Shape.Length != 3)
            throw new ArgumentException(
                $"ECAPA-TDNN expects channel-first features [B, F, T]; got rank {features.Shape.Length}.",
                nameof(features));

        var engine = AiDotNetEngine.Current;
        var aggregated = ForwardFrameFeatures(features);
        var pooled = AttentiveStatisticsPooling(engine, aggregated);
        return _embedding.Forward(_poolingNorm.Forward(pooled));
    }

    /// <summary>
    /// Returns the MFA frame sequence <c>[B, channels[^1], T]</c> before attentive statistics pooling.
    /// </summary>
    /// <remarks>
    /// Speaker tokenizers such as Spark-TTS use ECAPA as a frame encoder and pool those frames with a
    /// Perceiver rather than discarding time in ECAPA's utterance-level pooling head.
    /// </remarks>
    public Tensor<T> ForwardFrameFeatures(Tensor<T> features)
    {
        if (features is null) throw new ArgumentNullException(nameof(features));
        if (features.Shape.Length != 3)
            throw new ArgumentException(
                $"ECAPA-TDNN expects channel-first features [B, F, T]; got rank {features.Shape.Length}.",
                nameof(features));

        var engine = AiDotNetEngine.Current;
        var x = _frameBlock.Forward(engine, features);
        var blockOutputs = new Tensor<T>[_blocks.Count];
        for (int i = 0; i < _blocks.Count; i++)
        {
            x = _blocks[i].Forward(engine, x, _res2NetScale, _sparkLayout);
            blockOutputs[i] = x;
        }

        return _mfaBlock.Forward(engine, engine.TensorConcatenate(blockOutputs, axis: 1));
    }

    /// <summary>
    /// Converts a time-major feature matrix <c>[T, F]</c> (or a batch <c>[B, T, F]</c>) to the
    /// channel-first <c>[B, F, T]</c> layout the convolutions take.
    /// </summary>
    public static Tensor<T> ToChannelFirst(Tensor<T> timeMajorFeatures)
    {
        var engine = AiDotNetEngine.Current;
        var batched = timeMajorFeatures.Shape.Length switch
        {
            2 => engine.Reshape(timeMajorFeatures, new[] { 1, timeMajorFeatures.Shape[0], timeMajorFeatures.Shape[1] }),
            3 => timeMajorFeatures,
            _ => throw new ArgumentException(
                $"ECAPA-TDNN features must be time-major [T, F] or [B, T, F]; got rank {timeMajorFeatures.Shape.Length}.",
                nameof(timeMajorFeatures))
        };
        return engine.TensorPermute(batched, new[] { 0, 2, 1 });
    }

    private Tensor<T> AttentiveStatisticsPooling(IEngine engine, Tensor<T> x)
    {
        // Context: the frames joined with their global (uniform-weight) mean and standard deviation.
        int batch = x.Shape[0], width = x.Shape[1], frames = x.Shape[2];
        var (globalMean, globalStd) = WeightedStatistics(engine, x, weights: null);
        var full = new[] { batch, width, frames };
        var context = engine.TensorConcatenate(
            new[]
            {
                x,
                engine.TensorBroadcastTo(engine.Reshape(globalMean, new[] { batch, width, 1 }), full),
                engine.TensorBroadcastTo(engine.Reshape(globalStd, new[] { batch, width, 1 }), full)
            },
            axis: 1);

        // Per-channel, per-frame attention weights, normalised over time.
        var scores = _attentionScore.Forward(engine.Tanh(_attentionTdnn.Forward(engine, context)));
        var weights = engine.TensorSoftmax(scores, axis: 2);

        var (mean, std) = WeightedStatistics(engine, x, weights);
        return engine.TensorConcatenate(new[] { mean, std }, axis: 1);
    }

    private (Tensor<T> Mean, Tensor<T> Std) WeightedStatistics(IEngine engine, Tensor<T> x, Tensor<T>? weights)
    {
        Tensor<T> mean;
        Tensor<T> variance;
        if (weights is null)
        {
            mean = engine.ReduceMean(x, new[] { 2 }, keepDims: true);
            var centered = engine.TensorSubtract(x, mean);
            variance = engine.ReduceMean(engine.TensorMultiply(centered, centered), new[] { 2 }, keepDims: false);
            if (_sparkLayout)
                variance = engine.TensorMultiplyScalar(variance, MathHelper.GetNumericOperations<T>().FromDouble(x.Shape[2] / (double)Math.Max(1, x.Shape[2] - 1)));
        }
        else
        {
            mean = engine.ReduceSum(engine.TensorMultiply(weights, x), new[] { 2 }, keepDims: true);
            var centered = engine.TensorSubtract(x, mean);
            variance = engine.ReduceSum(
                engine.TensorMultiply(weights, engine.TensorMultiply(centered, centered)), new[] { 2 }, keepDims: false);
            if (_sparkLayout)
                variance = engine.TensorSubtract(engine.ReduceSum(engine.TensorMultiply(weights, engine.TensorMultiply(x, x)),
                    new[] { 2 }, false), engine.Reshape(engine.TensorMultiply(mean, mean), variance.Shape.ToArray()));
        }

        // Both variance forms are weighted sums of squares, so they are non-negative; the epsilon only
        // keeps the square root's gradient finite where a channel is constant over time.
        var numOps = MathHelper.GetNumericOperations<T>();
        var std = engine.TensorSqrt(_sparkLayout && weights is not null
            ? engine.TensorClampMin(variance, numOps.FromDouble(1e-7))
            : engine.TensorAddScalar(variance, numOps.FromDouble(_sparkLayout ? 1e-7 : StatisticsEpsilon)));
        return (engine.Reshape(mean, new[] { mean.Shape[0], mean.Shape[1] }), std);
    }

    // During BindTo, each construction step takes the layer at the same position in the model's
    // current graph instead of the one it just built, so the roles point at the live instances.
    private IReadOnlyList<ILayer<T>>? _bindSource;

    private TLayer Add<TLayer>(TLayer layer) where TLayer : class, ILayer<T>
    {
        if (_bindSource is not null)
        {
            int index = _layers.Count;
            if (index >= _bindSource.Count || _bindSource[index] is not TLayer existing)
            {
                throw new InvalidOperationException(
                    $"The layer graph does not match the ECAPA-TDNN layout at position {index}: expected " +
                    $"{typeof(TLayer).Name}, found {(index < _bindSource.Count ? _bindSource[index].GetType().Name : "the end")}.");
            }

            if (existing is Conv1DLayer<T> boundConvolution && layer is Conv1DLayer<T> layoutConvolution)
            {
                // The Res2Net splits, residual additions and pooling statistics depend on each
                // convolution's width and geometry, so a stale convolution is refused here rather than
                // failing, or silently mixing widths, inside a later forward.
                var expected = layoutConvolution.GetMetadata();
                var found = boundConvolution.GetMetadata();
                foreach (var key in ConvolutionContractKeys)
                {
                    expected.TryGetValue(key, out var want);
                    found.TryGetValue(key, out var got);
                    if (!string.Equals(want, got, StringComparison.Ordinal)
                        && !(key == "Padding" && IsLegacyZeroSamePadding(expected, want, got)))
                    {
                        throw new InvalidOperationException(
                            $"The layer graph does not match the ECAPA-TDNN layout at position {index}: the " +
                            $"Conv1DLayer's {key} is {got ?? "unset"}, but the layout needs {want ?? "unset"}.");
                    }
                }
            }

            layer = existing;
        }

        _layers.Add(layer);
        return layer;
    }

    // Graphs saved before the SpeechBrain layout reflected its "same" padding let each convolution zero-pad
    // itself by dilation * (kernel - 1) / 2. Such a convolution still binds; its block then keeps zero
    // padding (see AddTdnn), so a saved model runs exactly as it did when it was saved.
    private static bool IsLegacyZeroSamePadding(Dictionary<string, string> expected, string? want, string? got)
    {
        if (want != "0" || got is null) return false;
        if (!expected.TryGetValue("KernelSize", out var k) || !expected.TryGetValue("Dilation", out var d)) return false;
        if (!int.TryParse(k, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out int kernel)
            || !int.TryParse(d, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out int dilation))
            return false;
        return string.Equals(got, (dilation * (kernel - 1) / 2).ToString(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    // The convolution settings a bound layer must share with the one the layout builds.
    private static readonly string[] ConvolutionContractKeys =
        { "OutputChannels", "KernelSize", "Dilation", "Stride", "Padding", "Groups" };

    private TdnnBlock AddTdnn(int outputChannels, int kernelSize, int dilation, bool normalize = true, bool useRelu = true)
    {
        // SpeechBrain's Conv1d pads "same" by reflection (padding_mode="reflect"); Spark-TTS's encoder
        // (nn.Conv1d) pads with zeros, which the convolution layer does itself.
        int reflect = _sparkLayout ? 0 : dilation * (kernelSize - 1) / 2;
        var conv = Add(new Conv1DLayer<T>(outputChannels, kernelSize, dilation: dilation, padding: _sparkLayout ? null : 0,
            activation: useRelu ? new ReLUActivation<T>() : new IdentityActivation<T>()));
        // A bound legacy convolution that pads itself keeps its zero padding instead of gaining reflection too.
        if (reflect > 0 && _bindSource is not null
            && conv.GetMetadata().TryGetValue("Padding", out var own) && own != "0")
        {
            reflect = 0;
        }

        return new(conv, normalize ? Add(new BatchNormalizationLayer<T>(outputChannels)) : null, reflect);
    }

    private SeRes2Block AddSeRes2Block(int inputWidth, int width, int kernelSize, int dilation, int seChannels)
    {
        var reduce = AddTdnn(width, 1, 1);
        var branches = new TdnnBlock[_sparkLayout && _res2NetScale == 1 ? 1 : _res2NetScale - 1];
        for (int i = 0; i < branches.Length; i++)
        {
            branches[i] = AddTdnn(width / _res2NetScale, kernelSize, dilation);
        }

        var expand = AddTdnn(width, 1, 1);
        var squeeze = Add(new DenseLayer<T>(seChannels, (IActivationFunction<T>)new ReLUActivation<T>()));
        var excite = Add(new DenseLayer<T>(width, (IActivationFunction<T>)new SigmoidActivation<T>()));
        var shortcut = inputWidth == width ? null : Add(new Conv1DLayer<T>(width, 1));
        return new SeRes2Block(reduce, branches, expand, squeeze, excite, shortcut);
    }

    /// <summary>Conv1d, ReLU (fused into the convolution) and BatchNorm1d.</summary>
    private sealed class TdnnBlock
    {
        private readonly Conv1DLayer<T> _conv;
        private readonly BatchNormalizationLayer<T>? _norm;
        private readonly int _reflectPadding;

        public TdnnBlock(Conv1DLayer<T> conv, BatchNormalizationLayer<T>? norm, int reflectPadding)
        {
            _conv = conv;
            _norm = norm;
            _reflectPadding = reflectPadding;
        }

        // Conv1d weights depend only on channel count. Time stays dynamic.
        internal void ResolveChannels(int inputChannels) => _conv.ResolveFromShape(new[] { 1, inputChannels, 1 });

        public Tensor<T> Forward(IEngine engine, Tensor<T> x)
        {
            var convolved = _conv.Forward(_reflectPadding > 0 ? ReflectPadTime(engine, x, _reflectPadding) : x);
            return _norm is null ? convolved : BatchNorm1d(engine, _norm, convolved);
        }

        internal void Load(AiDotNet.ModelLoading.TorchTensorSource read, string convName, string? normName, int input, int output, int kernel)
        {
            LoadConv(read, _conv, convName, input, output, kernel);
            if (_norm is not null) LoadBatchNorm(read, _norm, normName ?? throw new ArgumentNullException(nameof(normName)), output);
        }
    }

    private sealed class SeRes2Block
    {
        private readonly TdnnBlock _reduce;
        private readonly TdnnBlock[] _branches;
        private readonly TdnnBlock _expand;
        private readonly DenseLayer<T> _squeeze;
        private readonly DenseLayer<T> _excite;
        private readonly Conv1DLayer<T>? _shortcut;

        public SeRes2Block(
            TdnnBlock reduce, TdnnBlock[] branches, TdnnBlock expand,
            DenseLayer<T> squeeze, DenseLayer<T> excite, Conv1DLayer<T>? shortcut)
        {
            _reduce = reduce;
            _branches = branches;
            _expand = expand;
            _squeeze = squeeze;
            _excite = excite;
            _shortcut = shortcut;
        }

        internal void ResolveChannels(int inputChannels, int width, int scale, int seChannels)
        {
            _shortcut?.ResolveFromShape(new[] { 1, inputChannels, 1 });
            _reduce.ResolveChannels(inputChannels);
            foreach (var branch in _branches) branch.ResolveChannels(width / scale);
            _expand.ResolveChannels(width);
            _squeeze.ResolveFromShape(new[] { 1, width });
            _excite.ResolveFromShape(new[] { 1, seChannels });
        }

        public Tensor<T> Forward(IEngine engine, Tensor<T> x, int scale, bool sparkLayout)
        {
            var residual = _shortcut is null ? x : _shortcut.Forward(x);
            var h = _reduce.Forward(engine, x);

            // Res2Net: the first split passes through; each later split adds the previous output
            // before its own dilated TDNN block, so the receptive field grows split by split.
            int splitWidth = h.Shape[1] / scale;
            var splits = new Tensor<T>[scale];
            Tensor<T>? previous = null;
            for (int i = 0; i < scale; i++)
            {
                var split = engine.TensorNarrow(h, dim: 1, start: i * splitWidth, length: splitWidth);
                if ((!sparkLayout && i == 0) || (sparkLayout && scale > 1 && i == scale - 1))
                {
                    splits[i] = split;
                    continue;
                }

                var branchInput = previous is null ? split : engine.TensorAdd(split, previous);
                previous = _branches[sparkLayout ? i : i - 1].Forward(engine, branchInput);
                splits[i] = previous;
            }

            h = _expand.Forward(engine, engine.TensorConcatenate(splits, axis: 1));

            // Squeeze-excitation: a per-channel gate from the time-averaged activations.
            var squeezed = engine.ReduceMean(h, new[] { 2 }, keepDims: false);
            var gate = _excite.Forward(_squeeze.Forward(squeezed));
            h = engine.TensorMultiply(h, engine.Reshape(gate, new[] { gate.Shape[0], gate.Shape[1], 1 }));

            return engine.TensorAdd(h, residual);
        }

        internal void Load(AiDotNet.ModelLoading.TorchTensorSource read, string prefix, int input, int width, int kernel, int scale, int seWidth)
        {
            _reduce.Load(read, prefix + "0.conv", prefix + "0.bn", input, width, 1);
            for (int i = 0; i < _branches.Length; i++)
                _branches[i].Load(read, prefix + $"1.convs.{i}", prefix + $"1.bns.{i}", width / scale, width / scale, kernel);
            _expand.Load(read, prefix + "2.conv", prefix + "2.bn", width, width, 1);
            TorchParameters.Linear(AiDotNetEngine.Current, _squeeze, width, seWidth, read, prefix + "3.linear1.weight", prefix + "3.linear1.bias");
            TorchParameters.Linear(AiDotNetEngine.Current, _excite, seWidth, width, read, prefix + "3.linear2.weight", prefix + "3.linear2.bias");
        }

        /// <summary>Loads the block under SpeechBrain's <c>SERes2NetBlock</c> names.</summary>
        internal void LoadSpeechBrain(AiDotNet.ModelLoading.TorchTensorSource read, string prefix, int input, int width, int kernel, int scale, int seWidth)
        {
            _reduce.Load(read, prefix + "tdnn1.conv.conv", prefix + "tdnn1.norm.norm", input, width, 1);
            for (int i = 0; i < _branches.Length; i++)
                _branches[i].Load(read, prefix + $"res2net_block.blocks.{i}.conv.conv", prefix + $"res2net_block.blocks.{i}.norm.norm",
                    width / scale, width / scale, kernel);
            _expand.Load(read, prefix + "tdnn2.conv.conv", prefix + "tdnn2.norm.norm", width, width, 1);
            TorchParameters.Linear(AiDotNetEngine.Current, _squeeze, width, seWidth, read,
                prefix + "se_block.conv1.conv.weight", prefix + "se_block.conv1.conv.bias", new[] { seWidth, width, 1 });
            TorchParameters.Linear(AiDotNetEngine.Current, _excite, seWidth, width, read,
                prefix + "se_block.conv2.conv.weight", prefix + "se_block.conv2.conv.bias", new[] { width, seWidth, 1 });
            if (_shortcut is not null) LoadConv(read, _shortcut, prefix + "shortcut.conv", input, width, 1);
        }
    }

    /// <summary>
    /// Reflection padding of <c>[B, C, T]</c> by <paramref name="pad"/> frames on both ends of time (PyTorch
    /// <c>F.pad(x, (pad, pad), mode="reflect")</c>, which SpeechBrain's Conv1d applies for "same" padding).
    /// </summary>
    private static Tensor<T> ReflectPadTime(IEngine engine, Tensor<T> x, int pad)
    {
        int batch = x.Shape[0], channels = x.Shape[1], frames = x.Shape[2];
        if (frames <= pad)
            throw new ArgumentException(
                $"Reflect padding of {pad} needs more than {pad} frames; got {frames}.", nameof(x));
        var positions = new int[frames + (2 * pad)];
        for (int i = 0; i < positions.Length; i++)
        {
            int j = i - pad;
            positions[i] = j < 0 ? -j : j >= frames ? (2 * (frames - 1)) - j : j;
        }

        var rows = engine.Reshape(x, new[] { batch * channels, frames });
        var padded = engine.TensorIndexSelect(rows, new Tensor<int>(positions, new[] { positions.Length }), 1);
        return engine.Reshape(padded, new[] { batch, channels, positions.Length });
    }

    /// <summary>
    /// BatchNorm1d over <c>[B, C, T]</c>: statistics per channel across every batch item and frame.
    /// Viewing <c>[B, C, T]</c> as <c>[B, C, T, 1]</c> uses <see cref="BatchNormalizationLayer{T}"/>'s
    /// native NCHW path directly with zero permutes and zero intermediate copies.
    /// </summary>
    private static Tensor<T> BatchNorm1d(IEngine engine, BatchNormalizationLayer<T> norm, Tensor<T> x)
    {
        int batch = x.Shape[0], channels = x.Shape[1], frames = x.Shape[2];
        var x4d = engine.Reshape(x, new[] { batch, channels, frames, 1 });
        return engine.Reshape(norm.Forward(x4d), new[] { batch, channels, frames });
    }
}
