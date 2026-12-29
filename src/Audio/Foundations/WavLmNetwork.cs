using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.Audio.Foundations;

/// <summary>The shape of a WavLM encoder; the defaults are WavLM-base-plus's (<c>microsoft/wavlm-base-plus</c>).</summary>
internal sealed record WavLmConfiguration
{
    public int[] ConvDims { get; init; } = { 512, 512, 512, 512, 512, 512, 512 };
    public int[] ConvKernels { get; init; } = { 10, 3, 3, 3, 3, 2, 2 };
    public int[] ConvStrides { get; init; } = { 5, 2, 2, 2, 2, 2, 2 };
    public int HiddenSize { get; init; } = 768;
    public int Layers { get; init; } = 12;
    public int Heads { get; init; } = 12;
    public int IntermediateSize { get; init; } = 3072;
    public int PositionalConvKernel { get; init; } = 128;
    public int PositionalConvGroups { get; init; } = 16;
    /// <summary>Whether each query's head gates the shared relative position bias (WavLM's gated bias); false adds the
    /// bucketed bias ungated, the plain relative position bias the paper's gate is measured against.</summary>
    public bool GatedPositionBias { get; init; } = true;
    public int RelativePositionBuckets { get; init; } = 320;
    public int RelativePositionMaxDistance { get; init; } = 800;
    public double LayerNormEpsilon { get; init; } = 1e-5;

    /// <summary>transformers' <c>feat_extract_norm == "layer"</c> (WavLM-Large): a layer norm over the channels after
    /// every feature-encoder convolution, rather than the first one's group norm.</summary>
    public bool LayerNormFeatureEncoder { get; init; }

    /// <summary>transformers' <c>do_stable_layer_norm</c> (WavLM-Large): pre-norm encoder layers and the encoder's layer
    /// norm after the last layer, rather than post-norm layers after it.</summary>
    public bool StableLayerNorm { get; init; }

    /// <summary>Whether the network carries the learned mask embedding (<c>masked_spec_embed</c>) that SpecAugment time
    /// masking writes over masked frames in train mode; frozen consumers leave it out.</summary>
    public bool UseMaskEmbedding { get; init; }

    /// <summary>Frames per SpecAugment time mask. Default: 10.</summary>
    public int MaskTimeLength { get; init; } = 10;

    /// <summary>Fewest SpecAugment time masks per utterance. Default: 2.</summary>
    public int MaskTimeMinMasks { get; init; } = 2;
}

/// <summary>
/// WavLM (Chen et al. 2022, "WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing") as
/// transformers' <c>WavLMModel</c> computes its hidden states in evaluation mode: wav2vec 2.0's convolutional feature
/// encoder (group norm after the first layer), feature projection and convolutional position embedding, then post-norm
/// Transformer layers whose attention adds a gated relative position bias — the first layer's bucketed bias table, gated
/// per head and query by <c>a (b · c − 1) + 2</c> with <c>a, b</c> sigmoids of a linear map of the head's input.
/// </summary>
/// <remarks>For frozen use (StyleTTS 2's speech language model, KaniTTS 2's speaker embedder): no masking, dropout or
/// LayerDrop. WavLM-Large's layout (<see cref="WavLmConfiguration.LayerNormFeatureEncoder"/>,
/// <see cref="WavLmConfiguration.StableLayerNorm"/>) is transformers' <c>WavLMEncoderStableLayerNorm</c>. Its layers are
/// added to the owner's list.</remarks>
/// <summary>
/// WavLM's training regularizers as transformers applies them in train mode: dropout after the feature projection, on
/// the encoder input, on the attention probabilities, inside and after each feed-forward block and after attention, and
/// LayerDrop, which skips each layer after the first with the given probability.
/// </summary>
internal sealed record WavLmRegularization(Random Random, double HiddenDropout, double AttentionDropout, double ActivationDropout,
    double FeatureProjectionDropout, double LayerDrop, double MaskTimeProbability = 0)
{
    private readonly Dictionary<int, bool> _skips = new();

    /// <summary>
    /// Whether this training step skips a layer: drawn once per layer, so every clip of the batch skips the same ones.
    /// </summary>
    public bool Skips(int layer)
    {
        if (layer == 0 || LayerDrop <= 0) return false;
        if (!_skips.TryGetValue(layer, out bool skip)) _skips[layer] = skip = Random.NextDouble() < LayerDrop;
        return skip;
    }
}

internal sealed class WavLmNetwork<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public WavLmNetwork(IEngine engine, List<LayerBase<T>> layers, WavLmConfiguration configuration)
    {
        _constructionEngine = engine;
        Configuration = configuration;
        var c = configuration;
        if (c.ConvDims.Length == 0 || c.ConvDims.Length != c.ConvKernels.Length || c.ConvDims.Length != c.ConvStrides.Length)
            throw new ArgumentException("The feature encoder needs matching conv dims, kernels and strides.");
        if (c.HiddenSize % c.Heads != 0) throw new ArgumentException($"The width {c.HiddenSize} must divide into {c.Heads} heads.");
        TLayer Own<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int outputs) => Own(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        LayerNormalizationLayer<T> Norm(int width) => Own(new LayerNormalizationLayer<T>(width, c.LayerNormEpsilon));
        for (int i = 0; i < c.ConvDims.Length; i++)
        {
            int inputs = i == 0 ? 1 : c.ConvDims[i - 1];
            Convs.Add(Own(new BiasFreeLinearLayer<T>(c.ConvKernels[i] * inputs, c.ConvDims[i])));
        }
        if (c.LayerNormFeatureEncoder)
            foreach (int width in c.ConvDims) ConvNorms.Add(Norm(width));
        else
            FirstNorm = Own(new GroupNormalizationLayer<T>(c.ConvDims[0], c.ConvDims[0], 1e-5));
        ProjectionNorm = Norm(c.ConvDims[^1]);
        Projection = Linear(c.HiddenSize);
        PositionalConv = Own(new Wav2Vec2PositionalConvLayer<T>(c.HiddenSize, c.PositionalConvKernel, c.PositionalConvGroups));
        EncoderNorm = Norm(c.HiddenSize);
        if (c.UseMaskEmbedding) MaskEmbedding = Own(new BiasFreeLinearLayer<T>(1, c.HiddenSize));
        RelativeEmbedding = Own(new TiedEmbeddingLayer<T>(c.RelativePositionBuckets, c.Heads));
        for (int i = 0; i < c.Layers; i++)
        {
            var constant = Own(new TiedEmbeddingLayer<T>(1, c.Heads));
            constant.Reinitialize(() => 1.0);
            EncoderLayers.Add(new Layer(Linear(c.HiddenSize), Linear(c.HiddenSize), Linear(c.HiddenSize), Linear(c.HiddenSize), Linear(8), constant,
                Norm(c.HiddenSize), Linear(c.IntermediateSize), Linear(c.HiddenSize), Norm(c.HiddenSize)));
        }
    }

    /// <summary>An encoder layer: attention projections, the position-bias gate, its norm, the feed-forward and the final
    /// norm.</summary>
    internal sealed record Layer(DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value, DenseLayer<T> Output, DenseLayer<T> Gate,
        TiedEmbeddingLayer<T> GateConstant, LayerNormalizationLayer<T> AttentionNorm, DenseLayer<T> Intermediate, DenseLayer<T> FeedForwardOutput,
        LayerNormalizationLayer<T> FinalNorm);

    public WavLmConfiguration Configuration { get; }
    public List<BiasFreeLinearLayer<T>> Convs { get; } = new();
    /// <summary>The first convolution's group norm; null with <see cref="WavLmConfiguration.LayerNormFeatureEncoder"/>.</summary>
    public GroupNormalizationLayer<T>? FirstNorm { get; }

    /// <summary>Each convolution's layer norm with <see cref="WavLmConfiguration.LayerNormFeatureEncoder"/>; empty otherwise.</summary>
    public List<LayerNormalizationLayer<T>> ConvNorms { get; } = new();
    public LayerNormalizationLayer<T> ProjectionNorm { get; }
    public DenseLayer<T> Projection { get; }
    public Wav2Vec2PositionalConvLayer<T> PositionalConv { get; }
    public LayerNormalizationLayer<T> EncoderNorm { get; }

    /// <summary>The learned mask embedding (<c>masked_spec_embed</c>), when <see cref="WavLmConfiguration.UseMaskEmbedding"/>.</summary>
    public BiasFreeLinearLayer<T>? MaskEmbedding { get; }
    public TiedEmbeddingLayer<T> RelativeEmbedding { get; }
    public List<Layer> EncoderLayers { get; } = new();

    /// <summary>The number of frames the feature encoder makes of <paramref name="samples"/> samples.</summary>
    public int Frames(int samples)
    {
        int length = samples;
        for (int i = 0; i < Configuration.ConvKernels.Length; i++)
            length = (length - Configuration.ConvKernels[i]) / Configuration.ConvStrides[i] + 1;
        return length;
    }

    /// <summary>The hidden states <c>[frames, hidden]</c> of a 16 kHz waveform <c>[samples]</c>, as transformers'
    /// <c>output_hidden_states</c> lists them: the encoder's input (after the position embedding and layer norm) and
    /// every layer's output; with <see cref="WavLmConfiguration.StableLayerNorm"/>, each layer's input and, last, the
    /// final layer's output after the encoder's layer norm (<c>last_hidden_state</c>).</summary>
    public IReadOnlyList<Tensor<T>> HiddenStates(Tensor<T> audio) => HiddenStates(audio, null);

    /// <summary>The hidden states with <paramref name="regularization"/>'s dropout and LayerDrop applied (train mode); null
    /// is evaluation mode.</summary>
    public IReadOnlyList<Tensor<T>> HiddenStates(Tensor<T> audio, WavLmRegularization? regularization)
    {
        _regularization = regularization;
        var c = Configuration;
        int samples = audio.Length;
        if (Frames(samples) <= 0)
            throw new ArgumentException($"{samples} samples are fewer than WavLM's receptive field.", nameof(audio));
        var h = _engine.Reshape(audio, new[] { samples, 1 });
        for (int i = 0; i < Convs.Count; i++) h = ConvBlock(i, h);
        var hidden = Drop(Projection.Forward(ProjectionNorm.Forward(h)), regularization?.FeatureProjectionDropout ?? 0); // [L, H]
        int length = hidden.Shape[0];
        if (regularization is { MaskTimeProbability: > 0 } && MaskEmbedding is not null) hidden = Mask(hidden, regularization);
        var batched = _engine.Reshape(hidden, new[] { 1, length, c.HiddenSize });
        batched = _engine.TensorAdd(batched, ActivationHelper.ExactGelu(PositionalConv.Forward(batched), _engine));
        hidden = _engine.Reshape(batched, new[] { length, c.HiddenSize });
        var bias = PositionBias(length);
        if (c.StableLayerNorm)
        {
            var stable = new List<Tensor<T>>();
            hidden = Drop(hidden, regularization?.HiddenDropout ?? 0);
            for (int i = 0; i < EncoderLayers.Count; i++)
            {
                stable.Add(hidden);
                hidden = LayerDrop(i, hidden, h => EncodeStable(EncoderLayers[i], h, bias));
            }
            stable.Add(EncoderNorm.Forward(hidden));
            return stable;
        }
        hidden = Drop(EncoderNorm.Forward(hidden), regularization?.HiddenDropout ?? 0);
        var states = new List<Tensor<T>> { hidden };
        for (int i = 0; i < EncoderLayers.Count; i++)
        {
            hidden = LayerDrop(i, hidden, h => Encode(EncoderLayers[i], h, bias));
            states.Add(hidden);
        }
        return states;
    }

    // A feature-encoder layer on [L, Cin]: the strided kernel windows through the conv's linear map, the first layer's
    // group norm (one group per channel, over time) or every layer's layer norm (over the channels), GELU.
    private Tensor<T> ConvBlock(int index, Tensor<T> x)
    {
        var c = Configuration;
        int length = x.Shape[0], channels = x.Shape[1], kernel = c.ConvKernels[index], stride = c.ConvStrides[index];
        int frames = (length - kernel) / stride + 1;
        // Build strided windows [frames, kernel * channels] with homogeneous slice/reshape/concat ops
        // instead of TensorGather(Tensor<T>, Tensor<int>) so inference graph capture succeeds.
        var taps = new Tensor<T>[kernel];
        for (int k = 0; k < kernel; k++)
        {
            if (frames == 1)
            {
                taps[k] = _engine.TensorSlice(x, new[] { k, 0 }, new[] { 1, channels });
            }
            else if (stride == 1)
            {
                taps[k] = _engine.TensorSlice(x, new[] { k, 0 }, new[] { frames, channels });
            }
            else
            {
                var prefix = _engine.Reshape(
                    _engine.TensorSlice(x, new[] { k, 0 }, new[] { (frames - 1) * stride, channels }),
                    new[] { frames - 1, stride, channels });
                var prefixRows = _engine.Reshape(
                    _engine.TensorSlice(prefix, new[] { 0, 0, 0 }, new[] { frames - 1, 1, channels }),
                    new[] { frames - 1, channels });
                var lastRow = _engine.TensorSlice(x, new[] { (frames - 1) * stride + k, 0 }, new[] { 1, channels });
                taps[k] = _engine.TensorConcatenate(new[] { prefixRows, lastRow }, axis: 0);
            }
        }
        var windows = kernel == 1 ? taps[0] : _engine.TensorConcatenate(taps, axis: 1);
        var y = Convs[index].Forward(windows);
        if (c.LayerNormFeatureEncoder) y = ConvNorms[index].Forward(y);
        else if (index == 0)
        {
            int width = y.Shape[1];
            var normed = FirstNorm!.Forward(_engine.Reshape(_engine.TensorTranspose(y), new[] { 1, width, frames, 1 }));
            y = _engine.TensorTranspose(_engine.Reshape(normed, new[] { width, frames }));
        }
        return ActivationHelper.ExactGelu(y, _engine);
    }

    // transformers WavLMAttention._relative_positions_bucket (its logarithm in single precision, as torch computes it on
    // a float32 tensor).
    private int Bucket(int relative) => RelativeBucket(relative, Configuration.RelativePositionBuckets, Configuration.RelativePositionMaxDistance);

    /// <summary>The row of the bias table for a key that lies <paramref name="relative"/> tokens after its query.</summary>
    internal static int RelativeBucket(int relative, int buckets, int maxDistance)
    {
        buckets /= 2;
        int maxExact = buckets / 2, bucket = relative > 0 ? buckets : 0;
        int n = Math.Abs(relative);
        if (n < maxExact) return bucket + n;
        float large = (float)Math.Log((float)n / maxExact) / (float)Math.Log((double)maxDistance / maxExact) * (buckets - maxExact);
        return bucket + Math.Min(maxExact + (int)large, buckets - 1);
    }

    /// <summary>The relative position bias <c>[heads, L, L]</c> of key − query, from the first layer's table.</summary>
    private Tensor<T> PositionBias(int length)
    {
        var bucketValues = new double[length * length];
        for (int i = 0; i < length; i++)
            for (int j = 0; j < length; j++) bucketValues[i * length + j] = Bucket(j - i);
        var buckets = new Tensor<T>(ConversionsHelper.FromDoubles<T>(bucketValues), new[] { length * length });
        var values = RelativeEmbedding.Forward(buckets);                                                        // [L·L, heads]
        return _engine.Reshape(_engine.TensorTranspose(values), new[] { Configuration.Heads, length, length });
    }

    // The regularization of the forward in progress (null: evaluation mode).
    private WavLmRegularization? _regularization;

    // SpecAugment time masking (transformers _compute_mask_indices): ⌊p·L/M + U(0, 1)⌋ spans of M frames, at least the
    // minimum, written over by the mask embedding.
    private Tensor<T> Mask(Tensor<T> hidden, WavLmRegularization r)
    {
        var c = Configuration;
        int length = hidden.Shape[0], width = c.HiddenSize, span = Math.Min(c.MaskTimeLength, length);
        int spans = Math.Max((int)(r.MaskTimeProbability * length / span + r.Random.NextDouble()), c.MaskTimeMinMasks);
        if (spans * span > length) spans = length / span;
        var masked = new bool[length];
        foreach (var start in Enumerable.Range(0, length - span + 1).OrderBy(_ => r.Random.Next()).Take(spans))
            for (int t = start; t < start + span; t++) masked[t] = true;
        T one = NumOps.One, zero = NumOps.Zero;
        var keepValues = new T[length];
        var replaceValues = new T[length];
        for (int t = 0; t < length; t++)
        {
            keepValues[t] = masked[t] ? zero : one;
            replaceValues[t] = masked[t] ? one : zero;
        }
        var keep = new Tensor<T>(keepValues, new[] { length, 1 });
        var replace = new Tensor<T>(replaceValues, new[] { length, 1 });
        var embedding = (MaskEmbedding ?? throw new InvalidOperationException("The network has no mask embedding."))
            .Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One })));                     // [1, H]
        return _engine.TensorAdd(_engine.TensorMultiply(hidden, _engine.TensorTile(keep, new[] { 1, width })),
            _engine.TensorMultiply(_engine.TensorTile(embedding, new[] { length, 1 }), _engine.TensorTile(replace, new[] { 1, width })));
    }

    // transformers' LayerDrop: each layer after the first is skipped with probability LayerDrop in train mode. A
    // skipped layer does not run, so it gets no gradient and the optimizer does not step it (no momentum, no weight
    // decay). The models that train with it declare TrainingForwardSkipsLayersPerStep and train on the eager tape.
    private Tensor<T> LayerDrop(int index, Tensor<T> hidden, Func<Tensor<T>, Tensor<T>> encode)
        => _regularization is { } r && r.Skips(index) ? hidden : encode(hidden);

    // Inverted dropout: zero with probability p, scale the rest by 1 / (1 − p).
    private Tensor<T> Drop(Tensor<T> x, double p)
    {
        if (_regularization is not { } r || p <= 0) return x;
        // The mask is a per-step draw, so a compiled training plan redraws it on every replay.
        return _engine.TensorMultiply(x, AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(x._shape, r.Random, p));
    }

    private Tensor<T> Heads(DenseLayer<T> projection, Tensor<T> x)
    {
        int length = x.Shape[0], heads = Configuration.Heads, e = Configuration.HiddenSize / heads;
        return _engine.TensorPermute(_engine.Reshape(projection.Forward(x), new[] { length, heads, e }), new[] { 1, 0, 2 });
    }

    private Tensor<T> GatedBias(Layer l, Tensor<T> x, Tensor<T> bias)
    {
        int length = x.Shape[0], heads = Configuration.Heads, e = Configuration.HiddenSize / heads;
        // The gate: from the input split into heads, a linear map to eight values summed in two groups of four,
        // a = σ(first), b = σ(second), gate = a (b · c − 1) + 2 per head and query.
        var split = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(x, new[] { length, heads, e }), new[] { 1, 0, 2 }), new[] { heads * length, e });
        var sums = _engine.Sigmoid(_engine.ReduceSum(_engine.Reshape(l.Gate.Forward(split), new[] { heads * length, 2, 4 }), new[] { 2 }, keepDims: false));
        var a = _engine.TensorSlice(sums, new[] { 0, 0 }, new[] { heads * length, 1 });
        var b = _engine.TensorSlice(sums, new[] { 0, 1 }, new[] { heads * length, 1 });
        var constant = _engine.Reshape(_engine.TensorTile(_engine.Reshape(l.GateConstant.Forward(new Tensor<T>(new[] { 1 })), new[] { heads, 1 }),
            new[] { 1, length }), new[] { heads * length, 1 });
        var gate = _engine.TensorAddScalar(_engine.TensorMultiply(a, _engine.TensorAddScalar(_engine.TensorMultiply(b, constant), NumOps.FromDouble(-1.0))),
            NumOps.FromDouble(2.0));
        return _engine.TensorMultiply(_engine.TensorTile(_engine.Reshape(gate, new[] { heads, length, 1 }), new[] { 1, 1, length }), bias);
    }

    private Tensor<T> Attention(Layer l, Tensor<T> x, Tensor<T> bias)
    {
        int length = x.Shape[0], heads = Configuration.Heads, e = Configuration.HiddenSize / heads;
        var gated = Configuration.GatedPositionBias ? GatedBias(l, x, bias) : bias;
        var q = Heads(l.Query, x);
        var k = Heads(l.Key, x);
        var v = Heads(l.Value, x);
        var scores = _engine.TensorAdd(_engine.TensorMultiplyScalar(_engine.BatchMatMul(q, _engine.TensorPermute(k, new[] { 0, 2, 1 })),
            NumOps.FromDouble(1.0 / Math.Sqrt(e))), gated);
        var context = _engine.BatchMatMul(Drop(_engine.Softmax(scores, axis: 2), _regularization?.AttentionDropout ?? 0), v);
        return Drop(l.Output.Forward(_engine.Reshape(_engine.TensorPermute(context, new[] { 1, 0, 2 }), new[] { length, heads * e })),
            _regularization?.HiddenDropout ?? 0);
    }

    private Tensor<T> Encode(Layer l, Tensor<T> x, Tensor<T> bias)
    {
        x = l.AttentionNorm.Forward(_engine.TensorAdd(x, Attention(l, x, bias)));
        return l.FinalNorm.Forward(_engine.TensorAdd(x, FeedForward(l, x)));
    }

    // WavLMEncoderLayerStableLayerNorm: pre-norm attention and feed-forward, each added to its input.
    private Tensor<T> EncodeStable(Layer l, Tensor<T> x, Tensor<T> bias)
    {
        x = _engine.TensorAdd(x, Attention(l, l.AttentionNorm.Forward(x), bias));
        return _engine.TensorAdd(x, FeedForward(l, l.FinalNorm.Forward(x)));
    }

    // WavLMFeedForward: intermediate dense, GELU, dropout (activation_dropout), output dense, dropout (hidden_dropout).
    private Tensor<T> FeedForward(Layer l, Tensor<T> x)
    {
        var inner = Drop(ActivationHelper.ExactGelu(l.Intermediate.Forward(x), _engine), _regularization?.ActivationDropout ?? 0);
        return Drop(l.FeedForwardOutput.Forward(inner), _regularization?.HiddenDropout ?? 0);
    }

    /// <summary>Initializes every weight as transformers' <c>WavLMModel</c> does for a fresh model.</summary>
    public void InitializeLikeReference(Random random)
    {
        var c = Configuration;
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        double[] Gaussian(int count, double std)
        {
            var a = new double[count];
            for (int i = 0; i < count; i++) a[i] = std * Normal();
            return a;
        }
        void Linear(DenseLayer<T> layer, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, Gaussian(outputs * inputs, 0.02), new double[outputs]);
        // The feature encoder's bias-free convolutions: Kaiming normal over the fan-in k · C_in.
        for (int i = 0; i < Convs.Count; i++)
        {
            int inputs = (i == 0 ? 1 : c.ConvDims[i - 1]) * c.ConvKernels[i];
            TorchParameters.Linear(Convs[i], inputs, c.ConvDims[i], Gaussian(c.ConvDims[i] * inputs, Math.Sqrt(2.0 / inputs)));
        }
        // WavLMFeatureProjection: U(±√(1/in)) for the weight and the bias.
        double bound = Math.Sqrt(1.0 / c.ConvDims[^1]);
        var projectionWeight = new double[c.HiddenSize * c.ConvDims[^1]];
        var projectionBias = new double[c.HiddenSize];
        for (int i = 0; i < projectionWeight.Length; i++) projectionWeight[i] = (2 * random.NextDouble() - 1) * bound;
        for (int i = 0; i < projectionBias.Length; i++) projectionBias[i] = (2 * random.NextDouble() - 1) * bound;
        TorchParameters.Linear(_engine, Projection, c.ConvDims[^1], c.HiddenSize, projectionWeight, projectionBias);
        // WavLMPositionalConvEmbedding: N(0, 2·√(1/(k·C_in))) on the weight, weight_norm's g = ‖v‖ per tap, zero bias.
        int perGroup = c.HiddenSize / c.PositionalConvGroups, kernel = c.PositionalConvKernel;
        var direction = Gaussian(c.HiddenSize * perGroup * kernel, 2 * Math.Sqrt(1.0 / ((double)kernel * c.HiddenSize)));
        var (pv, pg, pb) = PositionalConv.WeightNormParameters;
        ConversionsHelper.FromDoubles<T>(direction, pv.AsWritableSpan().Slice(0, direction.Length));
        var magnitudes = new double[kernel];
        for (int t = 0; t < kernel; t++)
        {
            double sum = 0;
            for (int o = 0; o < c.HiddenSize; o++)
                for (int j = 0; j < perGroup; j++)
                {
                    double d = direction[(o * perGroup + j) * kernel + t];
                    sum += d * d;
                }
            magnitudes[t] = Math.Sqrt(sum);
        }
        ConversionsHelper.FromDoubles<T>(magnitudes, pg.AsWritableSpan().Slice(0, kernel));
        pb.AsWritableSpan().Slice(0, c.HiddenSize).Fill(NumOps.Zero);
        _engine.InvalidatePersistentTensor(pv);
        _engine.InvalidatePersistentTensor(pg);
        _engine.InvalidatePersistentTensor(pb);
        // masked_spec_embed: U(0, 1).
        if (MaskEmbedding is not null)
        {
            var mask = new double[c.HiddenSize];
            for (int i = 0; i < mask.Length; i++) mask[i] = random.NextDouble();
            TorchParameters.Linear(MaskEmbedding, 1, c.HiddenSize, mask);
        }
        // nn.Embedding under the base initializer: N(0, 0.02). The gate constants stay at one, as constructed.
        RelativeEmbedding.LoadTable(Gaussian(c.RelativePositionBuckets * c.Heads, 0.02));
        int headWidth = c.HiddenSize / c.Heads;
        foreach (var l in EncoderLayers)
        {
            Linear(l.Query, c.HiddenSize, c.HiddenSize);
            Linear(l.Key, c.HiddenSize, c.HiddenSize);
            Linear(l.Value, c.HiddenSize, c.HiddenSize);
            Linear(l.Output, c.HiddenSize, c.HiddenSize);
            Linear(l.Gate, headWidth, 8);
            Linear(l.Intermediate, c.HiddenSize, c.IntermediateSize);
            Linear(l.FeedForwardOutput, c.IntermediateSize, c.HiddenSize);
        }
    }

    /// <summary>Loads a transformers <c>WavLMModel</c> state dict (the position convolution's weight norm under its old
    /// <c>weight_g</c>/<c>weight_v</c> names or the parametrized ones).</summary>
    public void LoadTorchWeights(Func<string, int[], double[]> read, Func<string, bool> has) => LoadTorchWeights(TorchTensorSource.From(read), has);

    /// <summary>Loads a transformers <c>WavLMModel</c> state dict straight from <paramref name="source"/>;
    /// <paramref name="has"/> (default: the source's own) tells which weight-norm names it holds.</summary>
    internal void LoadTorchWeights(TorchTensorSource source, Func<string, bool>? has = null)
    {
        has ??= source.Contains;
        var c = Configuration;
        int h = c.HiddenSize, e = h / c.Heads;
        void Lin(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, source, $"{name}.weight", $"{name}.bias");
        void Norm(LayerNormalizationLayer<T> layer, string name, int width)
            => TorchParameters.LayerNorm(_engine, layer, source, $"{name}.weight", $"{name}.bias");
        void Copy(Tensor<T> tensor, string name, int[] shape)
        {
            source.CopyTo(name, shape, tensor);
            _engine.InvalidatePersistentTensor(tensor);
        }
        for (int i = 0; i < Convs.Count; i++)
        {
            int inputs = i == 0 ? 1 : c.ConvDims[i - 1], kernel = c.ConvKernels[i], outputs = c.ConvDims[i];
            Wav2Vec2Network<T>.LoadUnfoldedConv(_engine, source, Convs[i], $"feature_extractor.conv_layers.{i}.conv.weight", null, inputs, kernel, outputs);
        }
        if (FirstNorm is not null)
            FirstNorm.LoadAffine(source, "feature_extractor.conv_layers.0.layer_norm.weight", "feature_extractor.conv_layers.0.layer_norm.bias");
        for (int i = 0; i < ConvNorms.Count; i++) Norm(ConvNorms[i], $"feature_extractor.conv_layers.{i}.layer_norm", c.ConvDims[i]);
        Norm(ProjectionNorm, "feature_projection.layer_norm", c.ConvDims[^1]);
        Lin(Projection, "feature_projection.projection", c.ConvDims[^1], h);
        int perGroup = h / c.PositionalConvGroups, kernelLength = c.PositionalConvKernel;
        const string positional = "encoder.pos_conv_embed.conv";
        bool parametrized = has($"{positional}.parametrizations.weight.original0");
        var (pv, pg, pb) = PositionalConv.WeightNormParameters;
        Copy(pv, parametrized ? $"{positional}.parametrizations.weight.original1" : $"{positional}.weight_v", new[] { h, perGroup, kernelLength });
        Copy(pg, parametrized ? $"{positional}.parametrizations.weight.original0" : $"{positional}.weight_g", new[] { 1, 1, kernelLength });
        Copy(pb, $"{positional}.bias", new[] { h });
        Norm(EncoderNorm, "encoder.layer_norm", h);
        if (MaskEmbedding is not null) TorchParameters.Linear(MaskEmbedding, 1, h, source, "masked_spec_embed", new[] { h });
        Copy(RelativeEmbedding.Table, "encoder.layers.0.attention.rel_attn_embed.weight", new[] { c.RelativePositionBuckets, c.Heads });
        for (int i = 0; i < EncoderLayers.Count; i++)
        {
            var l = EncoderLayers[i];
            string p = $"encoder.layers.{i}";
            Lin(l.Query, $"{p}.attention.q_proj", h, h);
            Lin(l.Key, $"{p}.attention.k_proj", h, h);
            Lin(l.Value, $"{p}.attention.v_proj", h, h);
            Lin(l.Output, $"{p}.attention.out_proj", h, h);
            Lin(l.Gate, $"{p}.attention.gru_rel_pos_linear", e, 8);
            Copy(l.GateConstant.Table, $"{p}.attention.gru_rel_pos_const", new[] { 1, c.Heads, 1, 1 });
            Norm(l.AttentionNorm, $"{p}.layer_norm", h);
            Lin(l.Intermediate, $"{p}.feed_forward.intermediate_dense", h, c.IntermediateSize);
            Lin(l.FeedForwardOutput, $"{p}.feed_forward.output_dense", c.IntermediateSize, h);
            Norm(l.FinalNorm, $"{p}.final_layer_norm", h);
        }
    }
}
