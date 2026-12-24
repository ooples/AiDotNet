using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.Audio.Foundations;

/// <summary>
/// The sizes and switches of a wav2vec 2.0 network (the reference's <c>Wav2Vec2Config</c>; defaults are the BASE model).
/// </summary>
internal sealed record Wav2Vec2Configuration
{
    public int[] ConvDims { get; init; } = { 512, 512, 512, 512, 512, 512, 512 };
    public int[] ConvKernels { get; init; } = { 10, 3, 3, 3, 3, 2, 2 };
    public int[] ConvStrides { get; init; } = { 5, 2, 2, 2, 2, 2, 2 };
    public bool ConvBias { get; init; }

    /// <summary>The feature encoder's normalization: group norm on the first layer (BASE) or layer norm on every layer
    /// (LARGE-LV60, "layer").</summary>
    public bool LayerNormFeatureEncoder { get; init; }

    public int HiddenSize { get; init; } = 768;
    public int Layers { get; init; } = 12;
    public int Heads { get; init; } = 12;
    public int IntermediateSize { get; init; } = 3072;
    public int PositionalConvKernel { get; init; } = 128;
    public int PositionalConvGroups { get; init; } = 16;

    /// <summary>
    /// 0: wav2vec 2.0's positional embedding, one weight-normed grouped convolution followed by GELU. Above 0:
    /// data2vec-audio's, this many plain grouped convolutions each followed by a parameter-free layer norm and GELU.
    /// </summary>
    public int PositionalConvLayers { get; init; }

    /// <summary>
    /// Whether attention subtracts a cost that grows with the distance between two frames, with a learned scale per head (ALiBi), as data2vec
    /// 2.0 does. Such a network has no mask embedding: it leaves masked frames out.
    /// </summary>
    public bool DistanceBias { get; init; }

    /// <summary>Learned tokens before the frames, which attention sees at no distance, as emotion2vec has them. No output includes them.</summary>
    public int LeadingTokens { get; init; }

    /// <summary>Pre-norm encoder layers with a final norm (LARGE-LV60) instead of post-norm layers (BASE).</summary>
    public bool StableLayerNorm { get; init; }

    /// <summary>
    /// Width of the attention adapter each stable-layer-norm encoder layer adds after its feed-forward block
    /// (transformers' <c>adapter_attn_dim</c>, MMS's per-language adapters); 0 adds none.
    /// </summary>
    public int AdapterAttentionDim { get; init; }

    public double LayerNormEpsilon { get; init; } = 1e-5;
    public double FeatureProjectionDropout { get; init; }
    public double HiddenDropout { get; init; } = 0.1;
    public double AttentionDropout { get; init; } = 0.1;
    public double ActivationDropout { get; init; } = 0.1;
    public double LayerDrop { get; init; } = 0.1;

    /// <summary>How a dropped layer leaves the training step (see <see cref="LayerDropPolicy"/>).</summary>
    public LayerDropPolicy LayerDropPolicy { get; init; } = LayerDropPolicy.SkipLayer;

    /// <summary>SpecAugment target fraction of masked frames, before span rounding, overlap and minimum counts.</summary>
    public double MaskTimeProbability { get; init; } = 0.05;
    public int MaskTimeLength { get; init; } = 10;
    public int MaskTimeMinMasks { get; init; } = 2;

    /// <summary>The share of the encoder input's channels zeroed in training, in spans of <see cref="MaskFeatureLength"/>
    /// (fairseq's <c>mask_channel_prob</c>); 0 masks none.</summary>
    public double MaskFeatureProbability { get; init; }
    public int MaskFeatureLength { get; init; } = 64;
}

/// <summary>How LayerDrop removes a layer from a training step.</summary>
internal enum LayerDropPolicy
{
    /// <summary>
    /// The dropped layer does not run: it is not in the step's graph, gets no gradient and is not stepped by the
    /// optimizer, as in fairseq and transformers. The graph then differs from step to step, so the owning model trains
    /// on the eager tape (<c>TrainingForwardSkipsLayersPerStep</c>).
    /// </summary>
    SkipLayer,

    /// <summary>
    /// Every layer runs and a per-step 0/1 gate selects its output or its input
    /// (<see cref="AiDotNet.Training.CompiledStepRandom{T}.KeepGate"/>), as <c>WavLmNetwork</c> and
    /// <c>PreNormTransformerEncoder</c> do. The graph is the same on every step, so a compiled training plan replays
    /// it and redraws the gates. A dropped layer's output is not used, so its gradient is zero; an optimizer with
    /// momentum or weight decay still moves it on that step, which <see cref="SkipLayer"/> does not.
    /// </summary>
    StepGate,
}

/// <summary>
/// The wav2vec 2.0 network (Baevski et al., NeurIPS 2020) as fairseq and its transformers port build it: a 7-layer
/// convolutional feature encoder over the raw waveform, a feature projection (layer norm, linear), a weight-normalized
/// grouped convolutional position embedding, and a Transformer encoder (post-norm for BASE, pre-norm "stable layer norm"
/// for LARGE-LV60). In training it applies the reference's SpecAugment time masking with a learned mask embedding and
/// LayerDrop.
/// </summary>
/// <remarks>
/// Shared by <see cref="Wav2Vec2{T}"/> (representations), <see cref="AiDotNet.Audio.SpeechRecognition.Wav2Vec2Model{T}"/>
/// (CTC speech recognition) and <see cref="AiDotNet.Audio.LanguageIdentification.Wav2Vec2LanguageIdentifier{T}"/>
/// (utterance classification), which add their heads. Its layers are added to the owner's list.
/// </remarks>
internal sealed class Wav2Vec2Network<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;

    public Wav2Vec2Network(IEngine engine, List<LayerBase<T>> layers, Wav2Vec2Configuration configuration)
    {
        _engine = engine;
        Configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        var c = configuration;
        if (c.ConvDims is null || c.ConvKernels is null || c.ConvStrides is null)
            throw new ArgumentNullException(nameof(configuration), "Convolution dimensions, kernels and strides are required.");
        if (c.ConvDims.Length == 0 || c.ConvDims.Length != c.ConvKernels.Length || c.ConvDims.Length != c.ConvStrides.Length)
            throw new ArgumentException("The feature encoder needs matching conv dims, kernels and strides.");
        if (Array.Exists(c.ConvStrides, stride => stride <= 0))
            throw new ArgumentOutOfRangeException(nameof(configuration), "Convolution strides must be positive.");
        if (Array.Exists(c.ConvDims, width => width <= 0) || Array.Exists(c.ConvKernels, kernel => kernel <= 0))
            throw new ArgumentOutOfRangeException(nameof(configuration), "Convolution dimensions and kernels must be positive.");
        if (c.LeadingTokens < 0)
            throw new ArgumentOutOfRangeException(nameof(configuration), "The number of leading tokens cannot be negative.");
        if (c.Heads <= 0 || c.HiddenSize <= 0 || c.HiddenSize % c.Heads != 0)
            throw new ArgumentException($"The width {c.HiddenSize} must divide into {c.Heads} positive-width heads.", nameof(configuration));
        UtteranceHead<T>.ValidateDropout(c.FeatureProjectionDropout, nameof(c.FeatureProjectionDropout));
        UtteranceHead<T>.ValidateDropout(c.HiddenDropout, nameof(c.HiddenDropout));
        UtteranceHead<T>.ValidateDropout(c.AttentionDropout, nameof(c.AttentionDropout));
        UtteranceHead<T>.ValidateDropout(c.ActivationDropout, nameof(c.ActivationDropout));
        // transformers adds the adapter only to Wav2Vec2EncoderLayerStableLayerNorm.
        if (c.AdapterAttentionDim < 0 || (c.AdapterAttentionDim > 0 && !c.StableLayerNorm))
            throw new ArgumentException("An attention adapter needs a positive width and the stable-layer-norm encoder.");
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
            LayerBase<T> conv = c.ConvBias ? Linear(c.ConvDims[i]) : Own(new BiasFreeLinearLayer<T>(c.ConvKernels[i] * inputs, c.ConvDims[i]));
            LayerBase<T>? norm = c.LayerNormFeatureEncoder
                ? Own(new LayerNormalizationLayer<T>(c.ConvDims[i], 1e-5))
                : i == 0 ? Own(new GroupNormalizationLayer<T>(c.ConvDims[0], c.ConvDims[0], 1e-5)) : null;
            ConvLayers.Add(new ConvLayer(conv, norm));
        }
        ProjectionNorm = Norm(c.ConvDims[^1]);
        Projection = Linear(c.HiddenSize);
        MaskEmbedding = new BiasFreeLinearLayer<T>(1, c.HiddenSize);
        if (!c.DistanceBias) layers.Add(MaskEmbedding);
        FirstEncoderLayer = layers.Count;
        if (c.DistanceBias) DistanceScale = Own(new BiasFreeLinearLayer<T>(1, c.Heads));
        if (c.LeadingTokens > 0) LeadingTokens = Own(new BiasFreeLinearLayer<T>(1, checked(c.LeadingTokens * c.HiddenSize)));
        if (c.PositionalConvLayers > 0)
            for (int i = 0; i < c.PositionalConvLayers; i++)
                PositionalConvStack.Add(Own(new GroupedConv1DLayer<T>(c.HiddenSize, c.PositionalConvKernel, c.PositionalConvGroups)));
        else
            PositionalConv = Own(new Wav2Vec2PositionalConvLayer<T>(c.HiddenSize, c.PositionalConvKernel, c.PositionalConvGroups));
        EncoderNorm = Norm(c.HiddenSize);
        for (int i = 0; i < c.Layers; i++)
        {
            var layer = new EncoderLayer(Linear(c.HiddenSize), Linear(c.HiddenSize), Linear(c.HiddenSize), Linear(c.HiddenSize),
                Norm(c.HiddenSize), Linear(c.IntermediateSize), Linear(c.HiddenSize), Norm(c.HiddenSize));
            if (c.AdapterAttentionDim > 0)
                layer = layer with { Adapter = new AdapterLayer(Norm(c.HiddenSize), Linear(c.AdapterAttentionDim), Linear(c.HiddenSize)) };
            EncoderLayers.Add(layer);
        }
    }

    /// <summary>A feature-encoder layer: the convolution (a linear map of the unfolded kernel window) and its norm.</summary>
    internal sealed record ConvLayer(LayerBase<T> Conv, LayerBase<T>? Norm);

    /// <summary>An encoder layer: attention projections, its norm, the feed-forward and the final norm.</summary>
    internal sealed record EncoderLayer(DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value, DenseLayer<T> Output,
        LayerNormalizationLayer<T> AttentionNorm, DenseLayer<T> Intermediate, DenseLayer<T> FeedForwardOutput, LayerNormalizationLayer<T> FinalNorm)
    {
        public AdapterLayer? Adapter { get; init; }
    }

    // Wav2Vec2AttnAdapterLayer: norm -> linear_1 (to the adapter width) -> ReLU -> linear_2 (back), added residually.
    internal sealed record AdapterLayer(LayerNormalizationLayer<T> Norm, DenseLayer<T> Down, DenseLayer<T> Up);

    public Wav2Vec2Configuration Configuration { get; }
    public List<ConvLayer> ConvLayers { get; } = new();
    public LayerNormalizationLayer<T> ProjectionNorm { get; }
    public DenseLayer<T> Projection { get; }

    /// <summary>The learned embedding that replaces masked frames (a [1 → H] map of a constant one).</summary>
    public BiasFreeLinearLayer<T> MaskEmbedding { get; }

    /// <summary>The scale of every head's distance cost (a [1 → heads] map of a constant one); null without <see cref="Wav2Vec2Configuration.DistanceBias"/>.</summary>
    public BiasFreeLinearLayer<T>? DistanceScale { get; }

    /// <summary>The learned tokens (a [1 → tokens · H] map of a constant one); null without <see cref="Wav2Vec2Configuration.LeadingTokens"/>.</summary>
    public BiasFreeLinearLayer<T>? LeadingTokens { get; }

    /// <summary>The first of the owner's layers after the features and their projection.</summary>
    public int FirstEncoderLayer { get; }

    public Wav2Vec2PositionalConvLayer<T>? PositionalConv { get; }

    // data2vec-audio's positional convolutions (empty for wav2vec 2.0).
    public List<GroupedConv1DLayer<T>> PositionalConvStack { get; } = new();
    public LayerNormalizationLayer<T> EncoderNorm { get; }
    public List<EncoderLayer> EncoderLayers { get; } = new();

    /// <summary>The number of frames the feature encoder makes of <paramref name="samples"/> samples.</summary>
    public int Frames(int samples)
    {
        int length = samples;
        for (int i = 0; i < Configuration.ConvKernels.Length; i++)
            length = (length - Configuration.ConvKernels[i]) / Configuration.ConvStrides[i] + 1;
        return length;
    }

    // ------------------------------------------------------------------ the forward

    /// <summary>The outputs of one forward: the encoder output, the feature-encoder output after its layer norm and
    /// before it (<paramref name="RawFeatures"/>), the hidden states, and the time mask applied (null when none).</summary>
    internal sealed record Output(Tensor<T> Hidden, Tensor<T> Features, IReadOnlyList<Tensor<T>> LayerStates,
        Tensor<T> RawFeatures, bool[,]? Mask);

    /// <summary>
    /// The encoder output <c>[B, L, H]</c> of waveforms <c>[B, S]</c> (or <c>[S]</c>), the feature-encoder output
    /// <c>[B, L, C]</c> after its layer norm, and the hidden state after the position embedding and after every layer.
    /// </summary>
    /// <remarks>
    /// <para>With <paramref name="freezeFeatureEncoder"/> the convolutional feature encoder runs without gradients
    /// (fine-tuning: "the feature encoder is not trained"); <paramref name="featureGradientScale"/> scales its
    /// gradients instead (pre-training: "scale down the gradients for the feature encoder by a factor of 10").</para>
    /// <para>Time masking replaces the frames of <paramref name="mask"/> by the mask embedding; without one, training
    /// draws spans with <paramref name="maskProbability"/> (the configuration's when null).</para>
    /// </remarks>
    public Output Forward(Tensor<T> audio, bool training, Random random, bool freezeFeatureEncoder = false,
        bool[,]? mask = null, double? maskProbability = null, double featureGradientScale = 1.0)
    {
        var c = Configuration;
        var h = Convolve(audio, freezeFeatureEncoder);
        int batch = h.Shape[0];
        if (featureGradientScale != 1.0 && !freezeFeatureEncoder)
        {
            // GradMultiply: the value unchanged, the gradient scaled.
            var constant = _engine.StopGradient(h);
            h = _engine.TensorAdd(_engine.TensorMultiplyScalar(h, NumOps.FromDouble(featureGradientScale)),
                _engine.TensorMultiplyScalar(constant, NumOps.FromDouble(1.0 - featureGradientScale)));
        }
        var raw = h;
        var features = ProjectionNorm.Forward(h);
        var hidden = Drop(Dense(Projection, features), c.FeatureProjectionDropout, training, random);
        double probability = maskProbability ?? c.MaskTimeProbability;
        bool[,]? applied = mask;
        Tensor<T>? maskedFrames = null;
        if (mask is not null)
        {
            maskedFrames = MaskedFrames(mask, batch, hidden.Shape[1]);
        }
        else if (training && probability > 0)
        {
            // The time mask is a per-step draw: a compiled training plan refills it before every replay, and the
            // mask reported with the output is the latest drawn. A forward run only to resolve shapes draws
            // nothing, so it masks no frames.
            int length = hidden.Shape[1];
            var drawn = new bool[batch, length];
            maskedFrames = AiDotNet.Training.CompiledStepRandom<T>.Draw(new[] { batch, length, 1 }, m =>
            {
                var next = DrawMask(batch, length, probability, random);
                Array.Copy(next, drawn, next.Length);
                WriteMaskedFrames(m, next);
            });
            applied = drawn;
        }
        if (maskedFrames is not null) hidden = ApplyMask(hidden, maskedFrames);
        if (training && c.MaskFeatureProbability > 0)
        {
            // fairseq's channel masks: per utterance, spans of channels set to zero over every frame.
            int width = hidden.Shape[2];
            var kept = AiDotNet.Training.CompiledStepRandom<T>.Draw(new[] { batch, 1, width }, keep =>
            {
                var span = keep.AsWritableSpan();
                var rows = DrawFeatureMask(batch, width, random);
                for (int b = 0; b < batch; b++)
                    for (int i = 0; i < width; i++) span[(b * width) + i] = rows[b][i] ? NumOps.Zero : NumOps.One;
            });
            hidden = _engine.TensorMultiply(hidden, _engine.TensorTile(kept, new[] { 1, hidden.Shape[1], 1 }));
        }

        var states = new List<Tensor<T>>();
        hidden = _engine.TensorAdd(hidden, PositionalEmbedding(hidden));
        if (!c.StableLayerNorm) hidden = EncoderNorm.Forward(hidden);
        hidden = Drop(hidden, c.HiddenDropout, training, random);
        states.Add(hidden);
        foreach (var layer in EncoderLayers)
        {
            // LayerDrop: in training each layer is skipped with probability LayerDrop. Under SkipLayer a skipped layer
            // does not run, so it is not in the step's graph, gets no gradient and is not stepped by the optimizer (no
            // momentum update, no weight decay), as in fairseq and transformers; the models that own this network then
            // declare TrainingForwardSkipsLayersPerStep and train on the eager tape. Under StepGate the layer runs and
            // a per-step gate selects its output or its input, so one compiled graph serves every step (the gate is
            // drawn before the layer's own dropout masks).
            if (training && c.LayerDrop > 0 && c.LayerDropPolicy == LayerDropPolicy.StepGate)
                hidden = AiDotNet.Training.CompiledStepRandom<T>.Gated(_engine,
                    AiDotNet.Training.CompiledStepRandom<T>.KeepGate(random, c.LayerDrop),
                    Encode(layer, hidden, training, random), hidden);
            else if (!(training && c.LayerDrop > 0 && random.NextDouble() < c.LayerDrop))
                hidden = Encode(layer, hidden, training, random);
            states.Add(hidden);
        }
        if (c.StableLayerNorm)
        {
            // The last layer's state is the encoder output, after the final norm, as transformers returns it.
            hidden = EncoderNorm.Forward(hidden);
            states[states.Count - 1] = hidden;
        }

        return new Output(hidden, features, states, raw, applied);
    }

    /// <summary>The fewest samples the feature encoder turns into one frame.</summary>
    public int ReceptiveField
    {
        get
        {
            int receptive = 1;
            for (int i = Configuration.ConvKernels.Length - 1; i >= 0; i--)
                receptive = ((receptive - 1) * Configuration.ConvStrides[i]) + Configuration.ConvKernels[i];
            return receptive;
        }
    }

    /// <summary>Waveforms <c>[S]</c> or <c>[B, S]</c>, with zeros after them when they are shorter than one frame needs.</summary>
    public Tensor<T> PadToOneFrame(Tensor<T> waveform)
    {
        int field = ReceptiveField, length = waveform.Shape[waveform.Rank - 1];
        if (waveform.Rank > 2 || length >= field) return waveform;
        var padded = new Tensor<T>(waveform.Rank == 1 ? new[] { field } : new[] { waveform.Shape[0], field });
        int rows = waveform.Rank == 1 ? 1 : waveform.Shape[0];
        var source = waveform.Contiguous().AsSpan();
        var target = padded.AsWritableSpan();
        for (int r = 0; r < rows; r++) source.Slice(r * length, length).CopyTo(target.Slice(r * field, length));
        return padded;
    }

    // The feature encoder's convolutions, [B, L, C].
    private Tensor<T> Convolve(Tensor<T> audio, bool freeze = false)
    {
        var c = Configuration;
        // [S], [B, S], or [B, …] with every trailing axis read as samples.
        var x = audio.Rank == 1 ? _engine.Reshape(audio, new[] { 1, audio.Shape[0] })
            : audio.Rank == 2 ? audio
            : _engine.Reshape(audio, new[] { audio.Shape[0], audio.Length / audio.Shape[0] });
        int batch = x.Shape[0];
        if (Frames(x.Shape[1]) <= 0)
            throw new ArgumentException($"{x.Shape[1]} samples are fewer than the feature encoder's receptive field.", nameof(audio));
        var h = _engine.Reshape(x, new[] { batch, x.Shape[1], 1 });                                              // [B, S, 1]
        using (freeze ? new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>() : null)
            for (int i = 0; i < ConvLayers.Count; i++) h = ConvBlock(ConvLayers[i], h, c.ConvKernels[i], c.ConvStrides[i]);
        return h;
    }

    /// <summary>Audio as waveforms <c>[B, S]</c>, each brought to mean 0 and variance 1 if <paramref name="normalize"/>.</summary>
    internal static Tensor<T> Waveforms(IEngine engine, Tensor<T> audio, bool normalize)
    {
        int batch = audio.Rank == 1 ? 1 : audio.Shape[0];
        var x = engine.Reshape(audio, new[] { batch, audio.Length / batch });
        if (!normalize) return x;
        Tensor<T> Wide(Tensor<T> value) => engine.TensorBroadcastTo(value, x._shape);
        var centered = engine.TensorSubtract(x, Wide(engine.ReduceMean(x, new[] { 1 }, keepDims: true)));
        var variance = engine.ReduceMean(engine.TensorMultiply(centered, centered), new[] { 1 }, keepDims: true);
        return engine.TensorDivide(centered, Wide(engine.TensorSqrt(engine.TensorAddScalar(variance, NumOps.FromDouble(1e-5)))));
    }

    /// <summary>The projected features <c>[B, L, H]</c> of waveforms, before any position is added.</summary>
    internal Tensor<T> LocalFeatures(Tensor<T> audio) => Dense(Projection, ProjectionNorm.Forward(Convolve(audio)));

    /// <summary>
    /// The encoder's output for features <c>[B, L, H]</c>: <c>[B, L, H]</c>, or <c>[R, visible, H]</c> of the frames that each of the R
    /// <paramref name="masks"/> leaves, where R is a multiple of B and every mask hides equally many.
    /// </summary>
    /// <param name="local">The projected features.</param>
    /// <param name="masks">The hidden frames <c>[R, L]</c>, or null for none.</param>
    /// <param name="training">Whether to drop values and layers.</param>
    /// <param name="random">The generator of what is dropped.</param>
    /// <param name="feedForwards">Collects every layer's feed-forward output.</param>
    /// <param name="states">Collects the first layer's input and every layer's output.</param>
    internal Tensor<T> Contextualize(Tensor<T> local, bool[,]? masks, bool training, Random random, List<Tensor<T>>? feedForwards = null, List<Tensor<T>>? states = null)
    {
        var c = Configuration;
        int batch = local.Shape[0], length = local.Shape[1], width = c.HiddenSize;
        Tensor<T> x;
        int[][] frames;
        if (masks is null)
        {
            x = _engine.TensorAdd(local, PositionalEmbedding(local));
            frames = new[] { Enumerable.Range(0, length).ToArray() };
        }
        else
        {
            int rows = masks.GetLength(0);
            if (rows % batch != 0 || masks.GetLength(1) != length) throw new ArgumentException($"The masks must be [multiple of {batch}, {length}].", nameof(masks));
            frames = Enumerable.Range(0, rows).Select(r => Enumerable.Range(0, length).Where(t => !masks[r, t]).ToArray()).ToArray();
            int visible = frames[0].Length;
            if (visible == 0 || frames.Any(f => f.Length != visible)) throw new ArgumentException("Every mask must leave equally many frames, at least one.", nameof(masks));
            var shown = new double[rows * length];
            var places = new int[rows * visible];
            for (int r = 0; r < rows; r++)
                for (int i = 0; i < visible; i++)
                {
                    places[(r * visible) + i] = (r * length) + frames[r][i];
                    shown[(r * length) + frames[r][i]] = 1;
                }

            x = Copies(_engine, local, rows / batch);
            x = _engine.TensorMultiply(x, _engine.TensorBroadcastTo(new Tensor<double>(shown, new[] { rows, length, 1 }).Cast<T>(), x._shape));
            x = _engine.TensorAdd(x, PositionalEmbedding(x));
            x = _engine.Reshape(_engine.TensorGather(_engine.Reshape(x, new[] { rows * length, width }), new Tensor<int>(new[] { places.Length }, new Vector<int>(places)), axis: 0),
                new[] { rows, visible, width });
        }

        int tokens = LeadingTokens is null ? 0 : c.LeadingTokens;
        if (LeadingTokens is not null)
        {
            var values = _engine.Reshape(LeadingTokens.Forward(Tensor<T>.CreateDefault(new[] { 1, 1 }, NumOps.One)), new[] { 1, tokens, width });
            x = _engine.TensorConcatenate(new[] { _engine.TensorTile(values, new[] { x.Shape[0], 1, 1 }), x }, 1);
        }

        Tensor<T> Frames(Tensor<T> y) => tokens == 0 ? y : _engine.TensorSlice(y, new[] { 0, tokens, 0 }, new[] { y.Shape[0], y.Shape[1] - tokens, width });
        x = Drop(EncoderNorm.Forward(x), c.HiddenDropout, training, random);
        states?.Add(Frames(x));
        var bias = DistanceCost(frames, x.Shape[0], tokens);
        foreach (var layer in EncoderLayers)
        {
            if (!(training && c.LayerDrop > 0 && random.NextDouble() < c.LayerDrop))
            {
                x = Encode(layer, x, training, random, bias, feedForwards);
                if (feedForwards is not null) feedForwards[^1] = Frames(feedForwards[^1]);
            }

            states?.Add(Frames(x));
        }

        return Frames(x);
    }

    /// <summary>Every row of <c>[B, L, H]</c> <paramref name="copies"/> times in a row.</summary>
    internal static Tensor<T> Copies(IEngine engine, Tensor<T> x, int copies)
    {
        if (copies == 1) return x;
        int batch = x.Shape[0], length = x.Shape[1], width = x.Shape[2];
        var wide = engine.TensorTile(engine.Reshape(x, new[] { batch, 1, length, width }), new[] { 1, copies, 1, 1 });
        return engine.Reshape(wide, new[] { batch * copies, length, width });
    }

    // What attention adds for frames that lie apart, [batch · heads, N, N]: −slope · scale · |i − j|, and nothing for the tokens before them.
    // One row of frames serves the whole batch.
    private Tensor<T>? DistanceCost(int[][] frames, int batch, int tokens)
    {
        if (DistanceScale is null) return null;
        int heads = Configuration.Heads, count = tokens + frames[0].Length, rows = frames.Length;
        var slopes = AlibiSlopes(heads);
        var values = new double[rows * heads * count * count];
        int at = 0;
        foreach (var row in frames)
            foreach (double slope in slopes)
                for (int i = 0; i < count; i++)
                    for (int j = 0; j < count; j++, at++)
                        if (i >= tokens && j >= tokens) values[at] = -slope * Math.Abs(row[i - tokens] - row[j - tokens]);
        var shape = new[] { rows, heads, count, count };
        var scale = _engine.ReLU(DistanceScale.Forward(Tensor<T>.CreateDefault(new[] { 1, 1 }, NumOps.One)));
        var cost = _engine.TensorMultiply(new Tensor<double>(values, shape).Cast<T>(), _engine.TensorBroadcastTo(_engine.Reshape(scale, new[] { 1, heads, 1, 1 }), shape));
        if (rows != batch) cost = _engine.TensorTile(cost, new[] { batch, 1, 1, 1 });
        return _engine.Reshape(cost, new[] { batch * heads, count, count });
    }

    /// <summary>ALiBi's slopes (Press et al. 2022): 2^(−8i/heads), and for other head counts than powers of two every second one of twice as many after those.</summary>
    internal static double[] AlibiSlopes(int heads)
    {
        int power = 1;
        while (power * 2 <= heads) power *= 2;
        var slopes = Enumerable.Range(1, power).Select(i => Math.Pow(2, -8.0 * i / power));
        if (power < heads) slopes = slopes.Concat(AlibiSlopes(2 * power).Where((_, i) => i % 2 == 0).Take(heads - power));
        return slopes.ToArray();
    }

    // ------------------------------------------------------------------ building blocks

    internal Tensor<T> Dense(LayerBase<T> layer, Tensor<T> x)
    {
        int batch = x.Shape[0], length = x.Shape[1];
        var y = layer.Forward(_engine.Reshape(x, new[] { batch * length, x.Shape[2] }));
        return _engine.Reshape(y, new[] { batch, length, y.Shape[1] });
    }

    internal Tensor<T> Drop(Tensor<T> x, double rate, bool training, Random random)
    {
        if (!training || rate <= 0) return x;
        // The mask is a per-step draw, so a compiled training plan redraws it on every replay.
        return _engine.TensorMultiply(x, AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(x._shape, random, rate));
    }

    // A feature-encoder layer on [B, L, Cin]: the strided kernel windows [B, Lout, K·Cin] through the conv's linear map,
    // then its norm and GELU.
    private Tensor<T> ConvBlock(ConvLayer layer, Tensor<T> x, int kernel, int stride)
    {
        int batch = x.Shape[0], length = x.Shape[1], channels = x.Shape[2];
        int frames = (length - kernel) / stride + 1;
        var indices = new int[frames * kernel];
        for (int t = 0; t < frames; t++)
            for (int k = 0; k < kernel; k++) indices[t * kernel + k] = t * stride + k;
        var windows = _engine.Reshape(_engine.TensorGather(x, new Tensor<int>(new[] { indices.Length }, new Vector<int>(indices)), axis: 1),
            new[] { batch, frames, kernel * channels });
        var y = Dense(layer.Conv, windows);
        if (layer.Norm is GroupNormalizationLayer<T> group)
        {
            // Per channel over time; the layer reads rank 4 as [B, C, H, W].
            int c = y.Shape[2];
            var normed = group.Forward(_engine.Reshape(_engine.TensorPermute(y, new[] { 0, 2, 1 }), new[] { batch, c, frames, 1 }));
            y = _engine.TensorPermute(_engine.Reshape(normed, new[] { batch, c, frames }), new[] { 0, 2, 1 });
        }
        else if (layer.Norm is not null)
            y = layer.Norm.Forward(y);
        return ActivationHelper.ExactGelu(y, _engine);
    }

    // [B, L, H] → [B·heads, L, H/heads].
    private Tensor<T> Heads(DenseLayer<T> projection, Tensor<T> x)
    {
        int batch = x.Shape[0], length = x.Shape[1], heads = Configuration.Heads, e = Configuration.HiddenSize / heads;
        var y = _engine.Reshape(Dense(projection, x), new[] { batch, length, heads, e });
        return _engine.Reshape(_engine.TensorPermute(y, new[] { 0, 2, 1, 3 }), new[] { batch * heads, length, e });
    }

    private Tensor<T> Attention(EncoderLayer l, Tensor<T> x, bool training, Random random, Tensor<T>? bias = null)
    {
        int batch = x.Shape[0], length = x.Shape[1], heads = Configuration.Heads, e = Configuration.HiddenSize / heads;
        var q = Heads(l.Query, x);
        var k = Heads(l.Key, x);
        var v = Heads(l.Value, x);
        var scores = _engine.TensorMultiplyScalar(_engine.BatchMatMul(q, _engine.TensorPermute(k, new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(e)));
        if (bias is not null) scores = _engine.TensorAdd(scores, bias);
        var weights = Drop(_engine.Softmax(scores, axis: 2), Configuration.AttentionDropout, training, random);
        var context = _engine.Reshape(_engine.BatchMatMul(weights, v), new[] { batch, heads, length, e });
        var merged = _engine.Reshape(_engine.TensorPermute(context, new[] { 0, 2, 1, 3 }), new[] { batch, length, heads * e });
        return Dense(l.Output, merged);
    }

    private Tensor<T> PositionalEmbedding(Tensor<T> hidden)
    {
        if (PositionalConv is not null) return ActivationHelper.ExactGelu(PositionalConv.Forward(hidden), _engine);
        // Data2VecAudioPositionalConvEmbedding: conv -> layer norm without affine parameters -> GELU, per layer.
        var x = hidden;
        foreach (var conv in PositionalConvStack) x = ActivationHelper.ExactGelu(NormalizeLastAxis(conv.Forward(x)), _engine);
        return x;
    }

    // (x - mean) / sqrt(var + eps) over the last axis, the population variance, as nn.LayerNorm(elementwise_affine=False).
    internal Tensor<T> NormalizeLastAxis(Tensor<T> x)
    {
        int last = x.Rank - 1, width = x.Shape[last];
        var inverseWidth = new Tensor<T>(new[] { 1 }, new Vector<T>(new[] { NumOps.FromDouble(1.0 / width) }));
        var mean = _engine.TensorMultiply(_engine.ReduceSum(x, new[] { last }, keepDims: true), inverseWidth);
        var centred = _engine.TensorSubtract(x, mean);
        var variance = _engine.TensorMultiply(_engine.ReduceSum(_engine.TensorMultiply(centred, centred), new[] { last }, keepDims: true), inverseWidth);
        var epsilon = new Tensor<T>(new[] { 1 }, new Vector<T>(new[] { NumOps.FromDouble(Configuration.LayerNormEpsilon) }));
        return _engine.TensorDivide(centred, _engine.TensorSqrt(_engine.TensorAdd(variance, epsilon)));
    }

    private Tensor<T> FeedForward(EncoderLayer l, Tensor<T> x, bool training, Random random)
    {
        var c = Configuration;
        var hidden = Drop(ActivationHelper.ExactGelu(Dense(l.Intermediate, x), _engine), c.ActivationDropout, training, random);
        return Drop(Dense(l.FeedForwardOutput, hidden), c.HiddenDropout, training, random);
    }

    private Tensor<T> Encode(EncoderLayer l, Tensor<T> x, bool training, Random random, Tensor<T>? bias = null, List<Tensor<T>>? feedForwards = null)
    {
        var c = Configuration;
        if (c.StableLayerNorm)
        {
            x = _engine.TensorAdd(x, Drop(Attention(l, l.AttentionNorm.Forward(x), training, random), c.HiddenDropout, training, random));
            x = _engine.TensorAdd(x, FeedForward(l, l.FinalNorm.Forward(x), training, random));
            if (l.Adapter is { } a)
                x = _engine.TensorAdd(x, Dense(a.Up, _engine.ReLU(Dense(a.Down, a.Norm.Forward(x)))));
            return x;
        }
        x = l.AttentionNorm.Forward(_engine.TensorAdd(x, Drop(Attention(l, x, training, random, bias), c.HiddenDropout, training, random)));
        var feedForward = FeedForward(l, x, training, random);
        feedForwards?.Add(feedForward);
        return l.FinalNorm.Forward(_engine.TensorAdd(x, feedForward));
    }

    /// <summary>
    /// Span time masks as fairseq's <c>compute_mask_indices</c> draws them (static lengths, <c>idc_select_ver</c> 1): per
    /// utterance ⌊p·L/M + U(0, 1)⌋ spans of M frames (at least <see cref="Wav2Vec2Configuration.MaskTimeMinMasks"/>), starts
    /// drawn without replacement, and never every frame (see <see cref="DrawSpans"/>). Every utterance of the batch ends
    /// with the same number of masked frames (see <see cref="EqualizeMasks"/>).
    /// </summary>
    public bool[,] DrawMask(int batch, int length, double probability, Random random)
    {
        var c = Configuration;
        var rows = new bool[batch][];
        for (int b = 0; b < batch; b++)
        {
            int spans = Math.Max(c.MaskTimeMinMasks, (int)(probability * length / c.MaskTimeLength + random.NextDouble()));
            rows[b] = DrawSpans(length, spans, c.MaskTimeLength, random);
        }
        EqualizeMasks(rows, random);
        var mask = new bool[batch, length];
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < length; t++) mask[b, t] = rows[b][t];
        return mask;
    }

    /// <summary>fairseq's channel masks: one draw of the number of spans for the batch, spans of
    /// <see cref="Wav2Vec2Configuration.MaskFeatureLength"/> channels per utterance, and the same number of masked channels
    /// in every utterance.</summary>
    internal bool[][] DrawFeatureMask(int batch, int width, Random random)
    {
        var c = Configuration;
        int spans = (int)(c.MaskFeatureProbability * width / c.MaskFeatureLength + random.NextDouble());
        var rows = new bool[batch][];
        for (int b = 0; b < batch; b++) rows[b] = DrawSpans(width, spans, c.MaskFeatureLength, random);
        EqualizeMasks(rows, random);
        return rows;
    }

    /// <summary>fairseq's <c>require_same_masks</c> (its default): each row keeps a random choice of its masked positions,
    /// as many as the row with the fewest has.</summary>
    private static void EqualizeMasks(bool[][] rows, Random random)
    {
        var masked = rows.Select(row => Enumerable.Range(0, row.Length).Where(i => row[i]).ToList()).ToArray();
        int fewest = masked.Min(positions => positions.Count);
        for (int b = 0; b < rows.Length; b++)
        {
            while (masked[b].Count > fewest)
            {
                int k = random.Next(masked[b].Count);
                rows[b][masked[b][k]] = false;
                masked[b].RemoveAt(k);
            }
        }
    }

    /// <summary>
    /// The pre-training mask: the paper's start probability converted to fairseq's <c>mask_prob</c>. Baevski et al. 2020
    /// (section 4.2) "sample p = 0.065 of all time-steps to be starting indices and mask the subsequent M = 10
    /// time-steps"; fairseq states the same rate as <c>mask_prob: 0.65</c> (wav2vec2.py's default, used by
    /// wav2vec2_base_librispeech.yaml), the fraction ⌊mask_prob·L/M⌋ spans of M frames cover, so mask_prob = p·M.
    /// <see cref="DrawMask"/> takes fairseq's mask_prob.
    /// </summary>
    public bool[,] DrawPretrainingMask(int batch, int length, double startProbability, Random random) =>
        DrawMask(batch, length, SpanMaskProbability(startProbability), random);

    /// <summary>The paper's span-start probability p as fairseq's <c>mask_prob</c>, p·M (see <see cref="DrawPretrainingMask"/>).</summary>
    public double SpanMaskProbability(double startProbability) => startProbability * Configuration.MaskTimeLength;

    /// <summary>
    /// <paramref name="spans"/> spans of <paramref name="span"/> frames over <paramref name="length"/> frames, following
    /// fairseq's <c>compute_mask_indices</c> (fairseq/data/data_utils.py, <c>idc_select_ver == 1</c>):
    /// <code>
    /// min_len = min(lengths)
    /// if sz - min_len &lt;= num_mask:
    ///     min_len = sz - num_mask - 1
    /// mask_idc = rng.choice(sz - min_len, num_mask, replace=False)
    /// mask_idc = [mask_idc[j] + offset for j in range(len(mask_idc)) for offset in range(lengths[j])]
    /// mask_idc = np.unique(mask_idc[mask_idc &lt; sz])
    /// if len(mask_idc) &gt;= sz: raise ValueError("the entire sequence is masked. ...")
    /// </code>
    /// Starts come from the first sz − min_len frames and spans are cut at the end. fairseq rejects a draw that masks
    /// every frame; one is possible when the utterance is shorter than the spans (two 10-frame spans over 9 frames
    /// starting at 0 and 1), and a training step cannot be refused, so here one frame of such a draw, chosen uniformly,
    /// is left unmasked: the encoder always sees part of its input.
    /// </summary>
    internal static bool[] DrawSpans(int length, int spans, int span, Random random)
    {
        var mask = new bool[length];
        if (length <= 0 || spans <= 0 || span <= 0) return mask;
        int minLength = span;
        if (length - minLength <= spans) minLength = length - spans - 1;
        foreach (int start in Enumerable.Range(0, length - minLength).OrderBy(_ => random.Next()).Take(spans))
            for (int t = start; t < Math.Min(length, start + span); t++) mask[t] = true;
        if (length > 1 && mask.All(m => m)) mask[random.Next(length)] = false;
        return mask;
    }

    // A [B, L, 1] tensor that is 1 at the masked frames of mask and 0 elsewhere.
    private Tensor<T> MaskedFrames(bool[,] mask, int batch, int length)
    {
        if (mask.GetLength(0) != batch || mask.GetLength(1) != length)
            throw new ArgumentException($"The mask is [{mask.GetLength(0)}, {mask.GetLength(1)}]; the frames are [{batch}, {length}].");
        var masked = new Tensor<T>(new[] { batch, length, 1 });
        WriteMaskedFrames(masked, mask);
        return masked;
    }

    private static void WriteMaskedFrames(Tensor<T> masked, bool[,] mask)
    {
        var span = masked.AsWritableSpan();
        int length = mask.GetLength(1);
        for (int i = 0; i < span.Length; i++) span[i] = mask[i / length, i % length] ? NumOps.One : NumOps.Zero;
    }

    // The masked frames (1 in masked, [B, L, 1]) replaced by the learned mask embedding.
    private Tensor<T> ApplyMask(Tensor<T> hidden, Tensor<T> masked)
    {
        int batch = hidden.Shape[0], length = hidden.Shape[1], width = Configuration.HiddenSize;
        var keep = _engine.ScalarMinusTensor(NumOps.One, masked);
        var embedding = _engine.Reshape(MaskEmbedding.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One }))), new[] { 1, 1, width });
        return _engine.TensorAdd(
            _engine.TensorMultiply(hidden, _engine.TensorTile(keep, new[] { 1, 1, width })),
            _engine.TensorMultiply(_engine.TensorTile(embedding, new[] { batch, length, 1 }), _engine.TensorTile(masked, new[] { 1, 1, width })));
    }

    // ------------------------------------------------------------------ initialization and loading

    /// <summary>
    /// The reference's initialization (transformers <c>Wav2Vec2PreTrainedModel._init_weights</c>): Kaiming-normal
    /// convolutions, N(0, 0.02) encoder linears with zero biases, the feature projection U(±√(1/in)), the position
    /// convolution N(0, 2·√(1/(k·C_in))) with the weight norm's magnitude matching it, unit norms, a U(0, 1) mask
    /// embedding.
    /// </summary>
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
        for (int i = 0; i < ConvLayers.Count; i++)
        {
            int inputs = (i == 0 ? 1 : c.ConvDims[i - 1]) * c.ConvKernels[i];
            var w = Gaussian(c.ConvDims[i] * inputs, Math.Sqrt(2.0 / inputs));
            if (ConvLayers[i].Conv is BiasFreeLinearLayer<T> plain) TorchParameters.Linear(plain, inputs, c.ConvDims[i], w);
            else
            {
                double bound = 1.0 / Math.Sqrt(inputs);
                var b = new double[c.ConvDims[i]];
                for (int j = 0; j < b.Length; j++) b[j] = (2 * random.NextDouble() - 1) * bound;
                TorchParameters.Linear(_engine, (DenseLayer<T>)ConvLayers[i].Conv, inputs, c.ConvDims[i], w, b);
            }
        }
        void Linear(DenseLayer<T> layer, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, Gaussian(outputs * inputs, 0.02), new double[outputs]);
        // Wav2Vec2FeatureProjection: U(±√(1/in)) for the weight and the bias.
        double projectionBound = Math.Sqrt(1.0 / c.ConvDims[^1]);
        var projectionWeight = new double[c.HiddenSize * c.ConvDims[^1]];
        var projectionBias = new double[c.HiddenSize];
        for (int i = 0; i < projectionWeight.Length; i++) projectionWeight[i] = (2 * random.NextDouble() - 1) * projectionBound;
        for (int i = 0; i < projectionBias.Length; i++) projectionBias[i] = (2 * random.NextDouble() - 1) * projectionBound;
        TorchParameters.Linear(_engine, Projection, c.ConvDims[^1], c.HiddenSize, projectionWeight, projectionBias);
        var mask = new double[c.HiddenSize];
        for (int i = 0; i < mask.Length; i++) mask[i] = random.NextDouble();
        TorchParameters.Linear(MaskEmbedding, 1, c.HiddenSize, mask);
        int perGroup = c.HiddenSize / c.PositionalConvGroups;
        if (PositionalConv is not null)
        {
            // Wav2Vec2PositionalConvEmbedding: N(0, 2·√(1/(k·C_in))) on the weight, then weight_norm's g = ‖v‖ per tap.
            var direction = Gaussian(c.HiddenSize * perGroup * c.PositionalConvKernel, 2 * Math.Sqrt(1.0 / ((double)c.PositionalConvKernel * c.HiddenSize)));
            LoadPositional(direction, null, new double[c.HiddenSize]);
        }
        if (LeadingTokens is not null)
        {
            // The first token starts at zero, the others from N(0, 1).
            int drawn = 0;
            TorchParameters.Linear(LeadingTokens, 1, checked(c.LeadingTokens * c.HiddenSize), () => drawn++ < c.HiddenSize ? 0 : random.NextGaussian());
        }

        if (DistanceScale is not null)
        {
            // data2vec 2.0 in fairseq: PyTorch's own U(±1/√fan-in) for the positional convolutions, and scales of one.
            double positionBound = 1.0 / Math.Sqrt((double)perGroup * c.PositionalConvKernel);
            double[] Even(int count) => Enumerable.Range(0, count).Select(_ => positionBound * ((2 * random.NextDouble()) - 1)).ToArray();
            foreach (var conv in PositionalConvStack) LoadGroupedConv(conv, Even(checked(c.HiddenSize * perGroup * c.PositionalConvKernel)), Even(c.HiddenSize));
            TorchParameters.Linear(DistanceScale, 1, c.Heads, () => 1);
        }
        // Data2VecAudioPositionalConvLayer: Kaiming-normal weight (fan-in (C/G)·K), zero bias.
        else foreach (var conv in PositionalConvStack)
            LoadGroupedConv(conv, Gaussian(checked(c.HiddenSize * perGroup * c.PositionalConvKernel), Math.Sqrt(2.0 / ((double)perGroup * c.PositionalConvKernel))),
                new double[c.HiddenSize]);
        foreach (var l in EncoderLayers)
        {
            Linear(l.Query, c.HiddenSize, c.HiddenSize);
            Linear(l.Key, c.HiddenSize, c.HiddenSize);
            Linear(l.Value, c.HiddenSize, c.HiddenSize);
            Linear(l.Output, c.HiddenSize, c.HiddenSize);
            Linear(l.Intermediate, c.HiddenSize, c.IntermediateSize);
            Linear(l.FeedForwardOutput, c.IntermediateSize, c.HiddenSize);
            if (l.Adapter is { } a)
            {
                Linear(a.Down, c.HiddenSize, c.AdapterAttentionDim);
                Linear(a.Up, c.AdapterAttentionDim, c.HiddenSize);
            }
        }
    }

    /// <summary>Loads a feature-encoder convolution <c>[out, in, k]</c> into its unfolded linear map <c>[k·in, out]</c> (row
    /// <c>k·in + c</c> of the window): the stored kernel is copied once into scratch and scattered into the layer's own
    /// weight.</summary>
    internal static void LoadUnfoldedConv(IEngine engine, TorchTensorSource source, LayerBase<T> conv, string weightName, string? biasName,
        int inputs, int kernel, int outputs)
    {
        var stored = new Tensor<T>(new[] { outputs, inputs, kernel });
        source.CopyTo(weightName, stored.Shape.ToArray(), stored);
        var from = stored.AsSpan();
        Tensor<T> weights;
        if (conv is BiasFreeLinearLayer<T> plain)
        {
            weights = plain.Weights;
            if (weights.Length != stored.Length || weights.Lifetime == WeightLifetime.Streaming)
            {
                // No storage to write into: the SetParameters route.
                var storedValues = ConversionsHelper.ToDoubles<T>(from);
                var unfolded = new double[stored.Length];
                for (int o = 0; o < outputs; o++)
                    for (int ch = 0; ch < inputs; ch++)
                        for (int k = 0; k < kernel; k++) unfolded[o * kernel * inputs + k * inputs + ch] = storedValues[(o * inputs + ch) * kernel + k];
                TorchParameters.Linear(plain, kernel * inputs, outputs, unfolded);
                return;
            }
        }
        else
        {
            var dense = (DenseLayer<T>)conv;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                dense.Forward(new Tensor<T>(new[] { 1, kernel * inputs }));
            weights = dense.GetWeights();
            var bias = dense.GetBiases();
            source.CopyTo(biasName ?? throw new ArgumentNullException(nameof(biasName)), new[] { outputs }, bias);
            engine.InvalidatePersistentTensor(bias);
        }
        var to = weights.AsWritableSpan();                                                       // [k·in, out]
        for (int o = 0; o < outputs; o++)
            for (int ch = 0; ch < inputs; ch++)
                for (int k = 0; k < kernel; k++) to[(k * inputs + ch) * outputs + o] = from[(o * inputs + ch) * kernel + k];
        engine.InvalidatePersistentTensor(weights);
    }

    private void LoadGroupedConv(GroupedConv1DLayer<T> conv, double[] weight, double[] bias)
    {
        var (w, b) = conv.ConvParameters;
        ConversionsHelper.FromDoubles<T>(weight, w.AsWritableSpan().Slice(0, weight.Length));
        ConversionsHelper.FromDoubles<T>(bias, b.AsWritableSpan().Slice(0, bias.Length));
        _engine.InvalidatePersistentTensor(w);
        _engine.InvalidatePersistentTensor(b);
    }

    // v [C, C/G, K] and g [K] (null: g = ‖v‖ per tap, as weight_norm initializes it) and the bias.
    private void LoadPositional(double[] direction, double[]? magnitude, double[] bias)
    {
        var c = Configuration;
        int perGroup = c.HiddenSize / c.PositionalConvGroups, k = c.PositionalConvKernel;
        var (v, g, b) = (PositionalConv ?? throw new InvalidOperationException("This network has no weight-normed positional convolution.")).WeightNormParameters;
        ConversionsHelper.FromDoubles<T>(direction, v.AsWritableSpan().Slice(0, direction.Length));
        var magnitudes = new double[k];
        for (int t = 0; t < k; t++)
        {
            double value;
            if (magnitude is not null) value = magnitude[t];
            else
            {
                double sum = 0;
                for (int o = 0; o < c.HiddenSize; o++)
                    for (int i = 0; i < perGroup; i++)
                    {
                        double d = direction[(o * perGroup + i) * k + t];
                        sum += d * d;
                    }
                value = Math.Sqrt(sum);
            }
            magnitudes[t] = value;
        }
        ConversionsHelper.FromDoubles<T>(magnitudes, g.AsWritableSpan().Slice(0, k));
        ConversionsHelper.FromDoubles<T>(bias, b.AsWritableSpan().Slice(0, bias.Length));
        _engine.InvalidatePersistentTensor(v);
        _engine.InvalidatePersistentTensor(g);
        _engine.InvalidatePersistentTensor(b);
    }

    /// <summary>Loads parameters named as transformers' <c>Wav2Vec2Model</c> state dict (prefix included by the caller's
    /// <paramref name="read"/>).</summary>
    public void LoadTorchWeights(Func<string, int[], double[]> read) => LoadTorchWeights(TorchTensorSource.From(read));

    /// <summary>Loads a transformers <c>Wav2Vec2Model</c> state dict straight from <paramref name="source"/>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        var c = Configuration;
        int h = c.HiddenSize;
        void Lin(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, source, $"{name}.weight", $"{name}.bias");
        void Norm(LayerNormalizationLayer<T> layer, string name, int width)
            => TorchParameters.LayerNorm(_engine, layer, source, $"{name}.weight", $"{name}.bias");
        for (int i = 0; i < ConvLayers.Count; i++)
        {
            int inputs = i == 0 ? 1 : c.ConvDims[i - 1], kernel = c.ConvKernels[i], outputs = c.ConvDims[i];
            string convName = $"feature_extractor.conv_layers.{i}.conv";
            LoadUnfoldedConv(_engine, source, ConvLayers[i].Conv, convName + ".weight", ConvLayers[i].Conv is BiasFreeLinearLayer<T> ? null : convName + ".bias",
                inputs, kernel, outputs);
            string normName = $"feature_extractor.conv_layers.{i}.layer_norm";
            if (ConvLayers[i].Norm is LayerNormalizationLayer<T> ln) Norm(ln, normName, outputs);
            else if (ConvLayers[i].Norm is GroupNormalizationLayer<T> gn) gn.LoadAffine(source, $"{normName}.weight", $"{normName}.bias");
        }
        Norm(ProjectionNorm, "feature_projection.layer_norm", c.ConvDims[^1]);
        Lin(Projection, "feature_projection.projection", c.ConvDims[^1], h);
        TorchParameters.Linear(MaskEmbedding, 1, h, source, "masked_spec_embed", new[] { h });
        int perGroup = h / c.PositionalConvGroups;
        if (PositionalConv is not null)
        {
            var (v, g, b) = PositionalConv.WeightNormParameters;
            source.CopyTo("encoder.pos_conv_embed.conv.parametrizations.weight.original1", new[] { h, perGroup, c.PositionalConvKernel }, v);
            source.CopyTo("encoder.pos_conv_embed.conv.parametrizations.weight.original0", new[] { 1, 1, c.PositionalConvKernel }, g);
            source.CopyTo("encoder.pos_conv_embed.conv.bias", new[] { h }, b);
            _engine.InvalidatePersistentTensor(v);
            _engine.InvalidatePersistentTensor(g);
            _engine.InvalidatePersistentTensor(b);
        }
        for (int i = 0; i < PositionalConvStack.Count; i++)
        {
            var (w, b) = PositionalConvStack[i].ConvParameters;
            source.CopyTo($"encoder.pos_conv_embed.layers.{i}.conv.weight", new[] { h, perGroup, c.PositionalConvKernel }, w);
            source.CopyTo($"encoder.pos_conv_embed.layers.{i}.conv.bias", new[] { h }, b);
            _engine.InvalidatePersistentTensor(w);
            _engine.InvalidatePersistentTensor(b);
        }
        Norm(EncoderNorm, "encoder.layer_norm", h);
        for (int i = 0; i < EncoderLayers.Count; i++)
        {
            var l = EncoderLayers[i];
            string p = $"encoder.layers.{i}";
            Lin(l.Query, $"{p}.attention.q_proj", h, h);
            Lin(l.Key, $"{p}.attention.k_proj", h, h);
            Lin(l.Value, $"{p}.attention.v_proj", h, h);
            Lin(l.Output, $"{p}.attention.out_proj", h, h);
            Norm(l.AttentionNorm, $"{p}.layer_norm", h);
            Lin(l.Intermediate, $"{p}.feed_forward.intermediate_dense", h, c.IntermediateSize);
            Lin(l.FeedForwardOutput, $"{p}.feed_forward.output_dense", c.IntermediateSize, h);
            Norm(l.FinalNorm, $"{p}.final_layer_norm", h);
            if (l.Adapter is { } a)
            {
                Norm(a.Norm, $"{p}.adapter_layer.norm", h);
                Lin(a.Down, $"{p}.adapter_layer.linear_1", h, c.AdapterAttentionDim);
                Lin(a.Up, $"{p}.adapter_layer.linear_2", c.AdapterAttentionDim, h);
            }
        }
    }
}
