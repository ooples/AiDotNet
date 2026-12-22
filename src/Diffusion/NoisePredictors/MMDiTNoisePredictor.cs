using System.Diagnostics.CodeAnalysis;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// The multimodal diffusion transformer (MMDiT) of Stable Diffusion 3.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Image patches and text states are two streams with weights of their own that meet in one joint attention per block. The
/// timestep and the pooled text are added into one vector, and an adaptive layer normalization derives each block's shifts,
/// scales and gates from it. The last block only updates the image. <see cref="MMDiTOptions"/> sets every size; its defaults
/// are Stable Diffusion 3 Medium.
/// </para>
/// <para>
/// The text states and the pooled text come from <see cref="TripleTextConditioner{T}"/>, or from the caller through
/// <see cref="PredictNoise(Tensor{T}, int, Tensor{T}, Tensor{T})"/>. Without conditioning both are zeros.
/// </para>
/// <para>
/// <b>For Beginners:</b> The network looks at a noisy picture and a text and says which part of the picture is noise. It cuts
/// the picture into small squares and lets squares and words look at each other in every layer, so both understand the other.
/// </para>
/// <para>
/// The layer names of <see cref="MMDiTOptions.Pretrained"/> are those of diffusers' <c>SD3Transformer2DModel</c>.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Stable Diffusion 3 Medium
/// var medium = new MMDiTNoisePredictor&lt;float&gt;(new MMDiTOptions());
///
/// // The same design, smaller
/// var small = new MMDiTNoisePredictor&lt;float&gt;(new MMDiTOptions { NumLayers = 6, NumHeads = 6 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Denoising)]
[ModelTask(ModelTask.TextToImage)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Scaling Rectified Flow Transformers for High-Resolution Image Synthesis", "https://arxiv.org/abs/2403.03206")]
public partial class MMDiTNoisePredictor<T> : NoisePredictorBase<T>
{
    #region Fields

    private const int TimestepFeatures = 256;
    private const double QueryKeyNormEpsilon = 1e-6;

    private readonly int _inputChannels;
    private readonly int _hiddenSize;
    private readonly int _numJointLayers;
    private readonly int _numSingleLayers;
    private readonly int _numHeads;
    private readonly int _patchSize;
    private readonly int _contextDim;
    private readonly double _mlpRatio;
    private readonly NeuralNetworkArchitecture<T>? _architecture;
    private MMDiTOptions _options;

    [Scratch]
    private readonly DiffusionTransformerMath<T> _math;

    private DenseLayer<T> _patchEmbed;
    private DenseLayer<T> _timeEmbed1;
    private DenseLayer<T> _timeEmbed2;
    private DenseLayer<T>? _pooledEmbed1;
    private DenseLayer<T>? _pooledEmbed2;
    private DenseLayer<T> _contextProj;
    private readonly List<MMDiTBlock> _jointBlocks;
    private readonly List<MMDiTSingleBlock> _singleBlocks;
    /// <summary>
    /// True when this predictor created the joint/single blocks itself (defaults or
    /// architecture-driven), false when they were supplied by the caller via
    /// customJointBlocks/customSingleBlocks. Determines what Dispose tears down:
    /// caller-supplied blocks are NOT owned and must not be disposed.
    /// </summary>
    private readonly bool _ownsBlocks;
    private DenseLayer<T> _outputProj;
    private DenseLayer<T> _adalnModulation;

    [Scratch]
    private Tensor<T>? _posEmbed;

    [Scratch]
    private (int Rows, int Columns) _posEmbedGrid;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override int InputChannels => _inputChannels;

    /// <inheritdoc />
    public override int OutputChannels => _options.OutputChannels ?? _inputChannels;

    /// <inheritdoc />
    public override int BaseChannels => _hiddenSize;

    /// <inheritdoc />
    public override int TimeEmbeddingDim => _hiddenSize;

    /// <inheritdoc />
    internal override int TimestepSinusoidDim => TimestepFeatures;

    /// <inheritdoc />
    internal override bool TimestepCosineFirst => true;

    /// <inheritdoc />
    internal override double TimestepFrequencyShift => 0;

    /// <inheritdoc />
    internal override string SavedArchitectureNote =>
        " A transformer saved before its network was corrected to the published one (pooled text, two-dimensional positions, "
        + "normalizations without weights) can't be loaded: its weights have no counterpart. Train it again, or load published "
        + "weights with MMDiTOptions.Pretrained.";

    /// <inheritdoc />
    public override bool SupportsCFG => true;

    /// <inheritdoc />
    public override bool SupportsCrossAttention => true;

    /// <inheritdoc />
    public override int ContextDimension => _contextDim;

    /// <summary>
    /// Gets the hidden size of the transformer.
    /// </summary>
    public int HiddenSize => _hiddenSize;

    /// <summary>
    /// Gets the number of joint (double-stream) transformer layers.
    /// </summary>
    public int NumJointLayers => _numJointLayers;

    /// <summary>
    /// Gets the number of single-stream transformer layers (FLUX-style).
    /// </summary>
    public int NumSingleLayers => _numSingleLayers;

    /// <summary>
    /// Gets the patch size for latent tokenization.
    /// </summary>
    public int PatchSize => _patchSize;

    #endregion

    #region Constructor

    /// <summary>
    /// Builds the network <paramref name="options"/> describe, with random weights or the published ones they name.
    /// </summary>
    /// <param name="options">The network; copied, so later changes have no effect.</param>
    /// <param name="lossFunction">The training loss. Null uses the mean squared error.</param>
    /// <param name="seed">Seed of the random numbers. Null uses the options' seed.</param>
    /// <exception cref="ArgumentException">The options do not describe a network.</exception>
    /// <exception cref="InvalidDataException">The published weights lack a tensor of this network, hold another shape, or hold
    /// a tensor this network has no place for.</exception>
    public MMDiTNoisePredictor(MMDiTOptions options, ILossFunction<T>? lossFunction = null, int? seed = null)
        : this(options, numSingleLayers: 0, lossFunction, seed)
    {
    }

    /// <summary>The network of <paramref name="options"/> followed by single-stream blocks.</summary>
    internal MMDiTNoisePredictor(MMDiTOptions options, int numSingleLayers, ILossFunction<T>? lossFunction, int? seed)
        : base(lossFunction, seed ?? options?.Seed)
    {
        _options = Checked(options);
        _inputChannels = _options.InputChannels;
        _hiddenSize = _options.HiddenSize;
        _numJointLayers = _options.NumLayers;
        _numSingleLayers = numSingleLayers;
        _numHeads = _options.NumHeads;
        _patchSize = _options.PatchSize;
        _contextDim = _options.ContextDimension;
        _mlpRatio = _options.MlpRatio;
        _math = new DiffusionTransformerMath<T>(_hiddenSize, _numHeads);
        _jointBlocks = new List<MMDiTBlock>();
        _singleBlocks = new List<MMDiTSingleBlock>();
        _ownsBlocks = true;
        InitializeLayers(null, null);
        LoadPublishedWeights();
    }

    /// <summary>
    /// Initializes a new instance of the MMDiTNoisePredictor class from separate sizes.
    /// <see cref="MMDiTNoisePredictor{T}(MMDiTOptions, ILossFunction{T}, int?)"/> sets everything else as well.
    /// </summary>
    /// <param name="architecture">
    /// Optional neural network architecture with custom layers. If the architecture's Layers
    /// list contains layers, those will be used for the transformer blocks. If null or empty,
    /// industry-standard layers are created automatically.
    /// </param>
    /// <param name="inputChannels">Number of input channels (default: 16 for SD3/FLUX).</param>
    /// <param name="hiddenSize">Hidden dimension size (default: 1536 for SD3 Medium).</param>
    /// <param name="numJointLayers">Number of joint/double-stream layers (default: 24).</param>
    /// <param name="numSingleLayers">Number of single-stream layers for FLUX (default: 0).</param>
    /// <param name="numHeads">Number of attention heads (default: 24).</param>
    /// <param name="patchSize">Patch size for latent tokenization (default: 2).</param>
    /// <param name="contextDim">Text conditioning dimension (default: 4096 for T5-XXL).</param>
    /// <param name="mlpRatio">MLP hidden dimension ratio (default: 4.0).</param>
    /// <param name="customJointBlocks">Optional custom joint transformer blocks.</param>
    /// <param name="customSingleBlocks">Optional custom single-stream blocks.</param>
    /// <param name="lossFunction">Optional loss function (default: MSE).</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    /// <remarks>
    /// Without single-stream blocks this is Stable Diffusion 3's network at the given sizes, pooled text included. With them it
    /// has no pooled text input.
    /// </remarks>
    public MMDiTNoisePredictor(
        NeuralNetworkArchitecture<T>? architecture = null,
        int inputChannels = 16,
        int hiddenSize = 1536,
        int numJointLayers = 24,
        int numSingleLayers = 0,
        int numHeads = 24,
        int patchSize = 2,
        int contextDim = 4096,
        double mlpRatio = 4.0,
        List<MMDiTBlock>? customJointBlocks = null,
        List<MMDiTSingleBlock>? customSingleBlocks = null,
        ILossFunction<T>? lossFunction = null,
        int? seed = null)
        : base(lossFunction, seed)
    {
        _architecture = architecture;
        // An architecture's layer list, or a list of blocks, sets the number of blocks.
        if (customJointBlocks is { Count: > 0 })
            (numJointLayers, numSingleLayers) = (customJointBlocks.Count, customSingleBlocks?.Count ?? 0);
        else if (architecture?.Layers is { Count: > 0 } layers)
            (numJointLayers, numSingleLayers) = (layers.Count, 0);

        _options = Checked(new MMDiTOptions
        {
            InputChannels = inputChannels,
            NumLayers = numJointLayers,
            NumHeads = numHeads,
            HeadDimension = MMDiTOptions.HeadWidth(hiddenSize, numHeads),
            PatchSize = patchSize,
            ContextDimension = contextDim,
            MlpRatio = mlpRatio,
            PooledTextDimension = numSingleLayers > 0 ? 0 : new MMDiTOptions().PooledTextDimension,
            SampleSize = new MMDiTOptions().SampleSize / 2 * patchSize,
        });
        _inputChannels = inputChannels;
        _hiddenSize = hiddenSize;
        _numJointLayers = numJointLayers;
        _numSingleLayers = numSingleLayers;
        _numHeads = numHeads;
        _patchSize = patchSize;
        _contextDim = contextDim;
        _mlpRatio = mlpRatio;
        _math = new DiffusionTransformerMath<T>(_hiddenSize, _numHeads);

        _jointBlocks = new List<MMDiTBlock>();
        _singleBlocks = new List<MMDiTSingleBlock>();
        // Own the blocks unless the caller supplied them — in the latter case
        // the caller is responsible for the block's lifetime.
        _ownsBlocks = !(customJointBlocks != null && customJointBlocks.Count > 0);

        InitializeLayers(customJointBlocks, customSingleBlocks);
    }

    private static MMDiTOptions Checked(MMDiTOptions? options)
    {
        var own = new MMDiTOptions(options ?? throw new ArgumentNullException(nameof(options)));
        own.Validate();
        return own;
    }

    /// <inheritdoc />
    /// <remarks>The copy's constructor may have been the one that takes separate sizes, which cannot express every option.</remarks>
    private protected override void ReplayPostConstructionStructureFrom(NoisePredictorBase<T> source)
    {
        base.ReplayPostConstructionStructureFrom(source);
        if (source is not MMDiTNoisePredictor<T> original || !original._ownsBlocks) return;
        _options = new MMDiTOptions(original._options);
        _jointBlocks.Clear();
        _singleBlocks.Clear();
        InitializeLayers(null, null);
    }

    #endregion

    #region Layer Initialization

    /// <summary>Builds the layers; their weights are allocated when first used.</summary>
    [MemberNotNull(nameof(_patchEmbed), nameof(_timeEmbed1), nameof(_timeEmbed2),
                   nameof(_contextProj), nameof(_outputProj), nameof(_adalnModulation))]
    private void InitializeLayers(List<MMDiTBlock>? customJointBlocks, List<MMDiTSingleBlock>? customSingleBlocks)
    {
        _patchEmbed = LazyDense(PatchDimension, _hiddenSize);
        // Every width is the exact one: a wrong declaration is resized on first use, after the parameter layout was read.
        _timeEmbed1 = LazyDense(TimestepFeatures, _hiddenSize, new SiLUActivation<T>());
        _timeEmbed2 = LazyDense(_hiddenSize, _hiddenSize);
        bool pooled = _options.PooledTextDimension > 0;
        _pooledEmbed1 = pooled ? LazyDense(_options.PooledTextDimension, _hiddenSize, new SiLUActivation<T>()) : null;
        _pooledEmbed2 = pooled ? LazyDense(_hiddenSize, _hiddenSize) : null;
        _contextProj = LazyDense(_contextDim, _hiddenSize);
        // Every modulation starts at zero, so a fresh block is the identity (adaLN-Zero, Peebles and Xie 2022, Sec. 3.2).
        _adalnModulation = LazyDenseZero(_hiddenSize, _hiddenSize * 2);
        // The published SD3 and FLUX code only runs trained weights and shows no start values. The SD3 paper says its network
        // builds on DiT, and DiT starts this layer at zero; that it does so here is a conclusion, not a quoted value.
        _outputProj = LazyDenseZero(_hiddenSize, OutputChannels * _patchSize * _patchSize);

        if (customJointBlocks != null && customJointBlocks.Count > 0)
        {
            _jointBlocks.AddRange(customJointBlocks);
            if (customSingleBlocks != null) _singleBlocks.AddRange(customSingleBlocks);
            return;
        }

        for (int i = 0; i < _numJointLayers; i++) _jointBlocks.Add(CreateJointBlock(i));
        for (int i = 0; i < _numSingleLayers; i++) _singleBlocks.Add(CreateDefaultSingleBlock());
    }

    private int MlpHidden => (int)(_hiddenSize * _mlpRatio);

    /// <summary>The width of the pooled text the network reads; 0 when it reads none.</summary>
    internal int PooledTextDimension => _options.PooledTextDimension;

    /// <summary>Whether nothing after block <paramref name="index"/> reads its text, so that it only updates the image.</summary>
    private bool IsLastText(int index) => index == _numJointLayers - 1 && _numSingleLayers == 0;

    private DenseLayer<T> Projection() => LazyDense(_hiddenSize, _hiddenSize);

    private RMSNormalizationLayer<T>? QueryKeyNorm(bool present) =>
        present ? new RMSNormalizationLayer<T>(_hiddenSize / _numHeads, QueryKeyNormEpsilon) : null;

    private MMDiTBlock CreateJointBlock(int index)
    {
        bool dual = Array.IndexOf(_options.DualAttentionLayers, index) >= 0;
        bool normalized = _options.UseQueryKeyNormalization;
        bool imageOnly = IsLastText(index);
        return new MMDiTBlock
        {
            ImageAdaLN = LazyDenseZero(_hiddenSize, _hiddenSize * (dual ? 9 : 6)),
            ImageQProj = Projection(),
            ImageKProj = Projection(),
            ImageVProj = Projection(),
            ImageOutProj = Projection(),
            ImageQNorm = QueryKeyNorm(normalized),
            ImageKNorm = QueryKeyNorm(normalized),
            ImageMLP1 = LazyDense(_hiddenSize, MlpHidden, new GELUActivation<T>()),
            ImageMLP2 = LazyDense(MlpHidden, _hiddenSize),

            DualQProj = dual ? Projection() : null,
            DualKProj = dual ? Projection() : null,
            DualVProj = dual ? Projection() : null,
            DualOutProj = dual ? Projection() : null,
            DualQNorm = QueryKeyNorm(dual && normalized),
            DualKNorm = QueryKeyNorm(dual && normalized),

            TextAdaLN = LazyDenseZero(_hiddenSize, _hiddenSize * (imageOnly ? 2 : 6)),
            TextQProj = Projection(),
            TextKProj = Projection(),
            TextVProj = Projection(),
            TextOutProj = imageOnly ? null : Projection(),
            TextQNorm = QueryKeyNorm(normalized),
            TextKNorm = QueryKeyNorm(normalized),
            TextMLP1 = imageOnly ? null : LazyDense(_hiddenSize, MlpHidden, new GELUActivation<T>()),
            TextMLP2 = imageOnly ? null : LazyDense(MlpHidden, _hiddenSize),
        };
    }

    private MMDiTSingleBlock CreateDefaultSingleBlock() =>
        new MMDiTSingleBlock
        {
            Norm = EagerLayerNorm(_hiddenSize),
            QProj = Projection(),
            KProj = Projection(),
            VProj = Projection(),
            OutProj = Projection(),
            MLP1 = LazyDense(_hiddenSize, MlpHidden, new GELUActivation<T>()),
            MLP2 = LazyDense(MlpHidden, _hiddenSize),
            AdaLN = LazyDenseZero(_hiddenSize, _hiddenSize * 3)
        };

    /// <summary>
    /// Yields only the layers this predictor owns so <see cref="NoisePredictorBase{T}.Dispose(bool)"/>
    /// tears down their pool-rented weight tensors. Caller-supplied <c>customJointBlocks</c> /
    /// <c>customSingleBlocks</c> are skipped — disposing them would break callers that share
    /// blocks across multiple pipelines.
    /// </summary>
    protected override IEnumerable<ILayer<T>> EnumerateLayers()
    {
        // Top-level predictor-owned layers (always created here).
        yield return _patchEmbed;
        yield return _timeEmbed1;
        yield return _timeEmbed2;
        if (_pooledEmbed1 is not null) yield return _pooledEmbed1;
        if (_pooledEmbed2 is not null) yield return _pooledEmbed2;
        yield return _contextProj;
        yield return _adalnModulation;
        yield return _outputProj;

        if (!_ownsBlocks) yield break;

        // Joint and single blocks: only enumerate sublayers when this predictor
        // created them. Caller-supplied blocks are external resources.
        foreach (var b in _jointBlocks)
            foreach (var layer in JointBlockLayers(b))
                yield return layer;
        foreach (var s in _singleBlocks)
            foreach (var layer in SingleBlockLayers(s))
                yield return layer;
    }

    /// <summary>The layers of a joint block. Two blocks of one structure list them in the same order.</summary>
    internal static IEnumerable<ILayer<T>> JointBlockLayers(MMDiTBlock b) => new ILayer<T>?[]
    {
        b.ImageAdaLN, b.ImageQProj, b.ImageKProj, b.ImageVProj, b.ImageOutProj, b.ImageQNorm, b.ImageKNorm, b.ImageMLP1, b.ImageMLP2,
        b.DualQProj, b.DualKProj, b.DualVProj, b.DualOutProj, b.DualQNorm, b.DualKNorm,
        b.TextAdaLN, b.TextQProj, b.TextKProj, b.TextVProj, b.TextOutProj, b.TextQNorm, b.TextKNorm, b.TextMLP1, b.TextMLP2,
    }.OfType<ILayer<T>>();

    /// <summary>The layers of a single-stream block, in parameter order.</summary>
    internal static IEnumerable<ILayer<T>> SingleBlockLayers(MMDiTSingleBlock s)
    {
        yield return s.Norm;
        yield return s.QProj;
        yield return s.KProj;
        yield return s.VProj;
        yield return s.OutProj;
        yield return s.MLP1;
        yield return s.MLP2;
        yield return s.AdaLN;
    }

    #endregion

    #region Noise Prediction

    /// <inheritdoc />
    /// <exception cref="ArgumentException">The network reads a pooled text and <paramref name="conditioning"/> has none.</exception>
    public override Tensor<T> PredictNoise(Tensor<T> noisySample, int timestep, Tensor<T>? conditioning = null)
    {
        ValidatePatchInput(noisySample);
        var pooledText = PooledTextOf(conditioning);
        using var streaming = BeginWeightStreamingForward();
        var steering = Steering(GetTimestepEmbedding(timestep), pooledText);
        return streaming.Complete(Forward(noisySample, steering, conditioning));
    }

    /// <summary>Predicts the noise from text states and the pooled text that belongs to them.</summary>
    /// <param name="noisySample">The noisy latent, <c>[batch, channels, height, width]</c>.</param>
    /// <param name="timestep">The timestep.</param>
    /// <param name="conditioning">The text states, <c>[batch, tokens, ContextDimension]</c>.</param>
    /// <param name="pooledText">The pooled text, <c>[batch, PooledTextDimension]</c>.</param>
    /// <returns>The prediction, shaped like the latent.</returns>
    /// <exception cref="ArgumentException">The pooled text has another width, or the network does not read one.</exception>
    public Tensor<T> PredictNoise(Tensor<T> noisySample, int timestep, Tensor<T> conditioning, Tensor<T> pooledText)
    {
        ValidatePatchInput(noisySample);
        if (conditioning is null) throw new ArgumentNullException(nameof(conditioning));
        CheckPooledText(pooledText);
        using var streaming = BeginWeightStreamingForward();
        var steering = Steering(GetTimestepEmbedding(timestep), pooledText);
        return streaming.Complete(Forward(noisySample, steering, conditioning));
    }

    /// <inheritdoc />
    /// <exception cref="ArgumentException">The network reads a pooled text and <paramref name="conditioning"/> has none.</exception>
    public override Tensor<T> PredictNoiseWithEmbedding(Tensor<T> noisySample, Tensor<T> timeEmbedding, Tensor<T>? conditioning = null)
    {
        ValidatePatchInput(noisySample);
        var pooledText = PooledTextOf(conditioning);
        using var streaming = BeginWeightStreamingForward();
        // The input is GetTimestepEmbedding's sinusoids, as in PredictNoise.
        return streaming.Complete(Forward(noisySample, Steering(timeEmbedding, pooledText), conditioning));
    }

    /// <summary>The pooled text the conditioner attached to <paramref name="conditioning"/>; null means zeros.</summary>
    private Tensor<T>? PooledTextOf(Tensor<T>? conditioning)
    {
        if (conditioning is null || _options.PooledTextDimension == 0) return null;
        var pooledText = PooledText<T>.For(conditioning) ?? throw new ArgumentException(
            "This network also reads a pooled text, and the text states carry none. Encode the text with TripleTextConditioner, or call "
            + "PredictNoise(noisySample, timestep, conditioning, pooledText).", nameof(conditioning));
        CheckPooledText(pooledText);
        return pooledText;
    }

    private void CheckPooledText(Tensor<T> pooledText)
    {
        if (pooledText is null) throw new ArgumentNullException(nameof(pooledText));
        if (_options.PooledTextDimension == 0)
            throw new ArgumentException("This network does not read a pooled text.", nameof(pooledText));
        if (pooledText.Rank != 2 || pooledText.Shape[1] != _options.PooledTextDimension)
            throw new ArgumentException(
                $"The pooled text must be [batch, {_options.PooledTextDimension}]; got [{string.Join(", ", pooledText.Shape)}].", nameof(pooledText));
    }

    /// <summary>
    /// SiLU(time embedding + pooled text embedding), <c>[batch, width]</c>: what the adaptive normalizations read. Each of them
    /// starts with this SiLU, so it is computed once.
    /// </summary>
    private Tensor<T> Steering(Tensor<T> sinusoids, Tensor<T>? pooledText, ControlNetCopy? copy = null)
    {
        var embedded = (copy?.TimeEmbed2 ?? _timeEmbed2).Forward((copy?.TimeEmbed1 ?? _timeEmbed1).Forward(sinusoids));
        if ((copy is null ? _pooledEmbed1 : copy.PooledEmbed1) is { } first && (copy is null ? _pooledEmbed2 : copy.PooledEmbed2) is { } second)
        {
            var pooled = pooledText ?? new Tensor<T>(new[] { 1, _options.PooledTextDimension });
            embedded = Engine.TensorAdd(embedded, second.Forward(first.Forward(pooled)));
        }
        return Engine.TensorSiLU(embedded);
    }

    private Tensor<T> Forward(
        Tensor<T> x, Tensor<T> steering, Tensor<T>? conditioning,
        IReadOnlyList<Tensor<T>>? jointResiduals = null, IReadOnlyList<Tensor<T>>? singleResiduals = null)
    {
        int batch = x.Shape[0], height = x.Shape[2], width = x.Shape[3];
        var imageTokens = AddPositions(PatchifyAndEmbed(x), height, width);
        int numImageTokens = imageTokens.Shape[1];

        // Without conditioning the text is one token of zeros rather than an empty stream, whose zero-row products the matrix
        // kernels cannot divide into blocks.
        var textTokens = _contextProj.Forward(conditioning ?? new Tensor<T>(new[] { batch, 1, _contextDim }));

        // Process through joint (double-stream) blocks.
        // G4 (#1624): the joint blocks are DUAL-stream — each threads an (image, text) token PAIR — so
        // they don't fit the single-residual-stream CheckpointBlocks primitive directly. Pack the two
        // streams into one tensor along the token axis [B, Ni+Nt, D], checkpoint the packed stack, then
        // unpack. The per-block wrapper splits the packed tensor back into image/text with the
        // differentiable TensorNarrow (records NarrowBackward) and re-concatenates with the
        // differentiable TensorConcatenate, so the wrapper is a pure differentiable function of the
        // packed residual stream — exactly what the (multi-segment-correct, 0.101.5) primitive needs.
        // Token counts are invariant across joint blocks, so the split sizes are constant. Only an image-only last block
        // returns the image tokens alone.
        int numTextTokens = textTokens.Shape[1];
        var packed = ConcatenateSequences(imageTokens, textTokens); // [B, Ni+Nt, D]
        var jointForwards = new System.Func<Tensor<T>, Tensor<T>>[_jointBlocks.Count];
        for (int i = 0; i < _jointBlocks.Count; i++)
        {
            var block = _jointBlocks[i];
            int index = i;
            jointForwards[i] = p =>
            {
                var img = Engine.TensorNarrow(p, 1, 0, numImageTokens);
                var txt = Engine.TensorNarrow(p, 1, numImageTokens, numTextTokens);
                var (imgOut, txtOut) = ForwardJointBlock(img, txt, steering, block);
                // Nothing reads the text of an image-only block. diffusers' SD3 transformer adds no ControlNet residual there.
                if (txtOut is null) return imgOut;
                // A ControlNet's residual for this block is added to its image tokens.
                var residual = ControlResidualFor(jointResiduals, index, _jointBlocks.Count);
                if (residual is not null) imgOut = AddControlResidual(imgOut, residual);
                return Engine.TensorConcatenate<T>(new[] { imgOut, txtOut }, axis: 1);
            };
        }
        packed = CheckpointBlocks(jointForwards, packed);
        bool textRemains = packed.Shape[1] > numImageTokens;
        imageTokens = textRemains ? Engine.TensorNarrow(packed, 1, 0, numImageTokens) : packed;

        // Process through single-stream blocks (FLUX-style)
        if (_singleBlocks.Count > 0)
        {
            if (!textRemains)
                throw new InvalidOperationException("Single-stream blocks need the text the last joint block did not return.");
            textTokens = Engine.TensorNarrow(packed, 1, numImageTokens, numTextTokens);
            // Concatenate text and image tokens for single-stream processing
            var combined = ConcatenateSequences(textTokens, imageTokens);
            // G4 (#1624): checkpoint the single-stream block stack (recompute activations in backward)
            // — gradient-equivalent. steering is captured as a constant in each closure.
            var blockForwards = new System.Func<Tensor<T>, Tensor<T>>[_singleBlocks.Count];
            int textLength = textTokens.Shape[1];
            for (int i = 0; i < _singleBlocks.Count; i++)
            {
                var block = _singleBlocks[i];
                var residual = ControlResidualFor(singleResiduals, i, _singleBlocks.Count);
                blockForwards[i] = residual is null
                    ? h => ForwardSingleBlock(h, steering, block)
                    : h =>
                    {
                        // FLUX adds a single-stream ControlNet residual to the image part of the joint sequence.
                        var output = ForwardSingleBlock(h, steering, block);
                        var text = Engine.TensorNarrow(output, 1, 0, textLength);
                        var image = Engine.TensorNarrow(output, 1, textLength, numImageTokens);
                        return Engine.TensorConcatenate<T>(new[] { text, AddControlResidual(image, residual) }, axis: 1);
                    };
            }
            combined = CheckpointBlocks(blockForwards, combined);
            // Extract image tokens from the combined sequence
            imageTokens = ExtractImageTokens(combined, textTokens.Shape[1], numImageTokens);
        }

        // Final norm and projection
        imageTokens = FinalLayer(imageTokens, steering);

        // Unpatchify back to image
        return Unpatchify(imageTokens, height, width);
    }

    #endregion

    #region ControlNet

    /// <summary>
    /// The trainable copy a transformer ControlNet runs (diffusers' <c>SD3ControlNetModel</c> and
    /// <c>FluxControlNetModel</c>): its own patch embedding, time and text embeddings, and copies of the first joint
    /// and single-stream blocks.
    /// </summary>
    internal sealed class ControlNetCopy
    {
        internal ControlNetCopy(
            DenseLayer<T> patchEmbed, DenseLayer<T> timeEmbed1, DenseLayer<T> timeEmbed2,
            DenseLayer<T>? pooledEmbed1, DenseLayer<T>? pooledEmbed2, DenseLayer<T> contextProj,
            List<MMDiTBlock> jointBlocks, List<MMDiTSingleBlock> singleBlocks)
        {
            PatchEmbed = patchEmbed;
            TimeEmbed1 = timeEmbed1;
            TimeEmbed2 = timeEmbed2;
            PooledEmbed1 = pooledEmbed1;
            PooledEmbed2 = pooledEmbed2;
            ContextProj = contextProj;
            JointBlocks = jointBlocks;
            SingleBlocks = singleBlocks;
        }

        internal DenseLayer<T> PatchEmbed { get; }
        internal DenseLayer<T> TimeEmbed1 { get; }
        internal DenseLayer<T> TimeEmbed2 { get; }
        internal DenseLayer<T>? PooledEmbed1 { get; }
        internal DenseLayer<T>? PooledEmbed2 { get; }
        internal DenseLayer<T> ContextProj { get; }
        internal List<MMDiTBlock> JointBlocks { get; }
        internal List<MMDiTSingleBlock> SingleBlocks { get; }

        /// <summary>Every layer of the copy, in parameter order.</summary>
        internal IEnumerable<ILayer<T>> Layers()
        {
            yield return PatchEmbed;
            yield return TimeEmbed1;
            yield return TimeEmbed2;
            if (PooledEmbed1 is not null) yield return PooledEmbed1;
            if (PooledEmbed2 is not null) yield return PooledEmbed2;
            yield return ContextProj;
            foreach (var block in JointBlocks)
                foreach (var layer in JointBlockLayers(block))
                    yield return layer;
            foreach (var block in SingleBlocks)
                foreach (var layer in SingleBlockLayers(block))
                    yield return layer;
        }
    }

    /// <summary>The number of values in one patch of the latent: what a patch embedding reads.</summary>
    internal int PatchDimension => _inputChannels * _patchSize * _patchSize;

    /// <summary>
    /// Builds the layers of a transformer ControlNet's copy of this predictor: the embeddings and the first
    /// <paramref name="numJointLayers"/> joint and <paramref name="numSingleLayers"/> single-stream blocks, with this
    /// predictor's widths. The layers start lazy; <see cref="PairControlNetCopyLayers"/> pairs them with the layers
    /// they copy.
    /// </summary>
    internal ControlNetCopy CreateControlNetCopy(int numJointLayers, int numSingleLayers)
    {
        if (!_ownsBlocks)
            throw new InvalidOperationException(
                "A transformer ControlNet copies the predictor's blocks, so it needs a predictor that built its own blocks.");
        if (numJointLayers < 0 || numJointLayers > _jointBlocks.Count)
            throw new ArgumentOutOfRangeException(nameof(numJointLayers),
                $"The predictor has {_jointBlocks.Count} joint blocks; a ControlNet cannot copy {numJointLayers}.");
        if (numSingleLayers < 0 || numSingleLayers > _singleBlocks.Count)
            throw new ArgumentOutOfRangeException(nameof(numSingleLayers),
                $"The predictor has {_singleBlocks.Count} single-stream blocks; a ControlNet cannot copy {numSingleLayers}.");
        if (numJointLayers + numSingleLayers == 0)
            throw new ArgumentException("A ControlNet needs at least one block.", nameof(numJointLayers));

        var joint = new List<MMDiTBlock>(numJointLayers);
        for (int i = 0; i < numJointLayers; i++) joint.Add(CreateJointBlock(i));
        var single = new List<MMDiTSingleBlock>(numSingleLayers);
        for (int i = 0; i < numSingleLayers; i++) single.Add(CreateDefaultSingleBlock());

        bool pooled = _options.PooledTextDimension > 0;
        return new ControlNetCopy(
            LazyDense(PatchDimension, _hiddenSize),
            LazyDense(TimestepFeatures, _hiddenSize, new SiLUActivation<T>()),
            Projection(),
            pooled ? LazyDense(_options.PooledTextDimension, _hiddenSize, new SiLUActivation<T>()) : null,
            pooled ? Projection() : null,
            LazyDense(_contextDim, _hiddenSize),
            joint, single);
    }

    /// <summary>
    /// Pairs each layer of <paramref name="copy"/> with the layer of this predictor it copies: the embeddings, then the
    /// first joint and single-stream blocks (diffusers' <c>from_transformer</c>).
    /// </summary>
    internal List<(ILayer<T> Source, ILayer<T> Copy)> PairControlNetCopyLayers(ControlNetCopy copy)
    {
        if (copy is null) throw new ArgumentNullException(nameof(copy));
        if (copy.JointBlocks.Count > _jointBlocks.Count || copy.SingleBlocks.Count > _singleBlocks.Count)
            throw new InvalidOperationException("The ControlNet copy has more blocks than the predictor it copies.");

        var pairs = new List<(ILayer<T> Source, ILayer<T> Copy)>
        {
            (_patchEmbed, copy.PatchEmbed),
            (_timeEmbed1, copy.TimeEmbed1),
            (_timeEmbed2, copy.TimeEmbed2),
        };
        if (_pooledEmbed1 is not null && copy.PooledEmbed1 is not null) pairs.Add((_pooledEmbed1, copy.PooledEmbed1));
        if (_pooledEmbed2 is not null && copy.PooledEmbed2 is not null) pairs.Add((_pooledEmbed2, copy.PooledEmbed2));
        pairs.Add((_contextProj, copy.ContextProj));
        for (int i = 0; i < copy.JointBlocks.Count; i++)
            pairs.AddRange(JointBlockLayers(_jointBlocks[i]).Zip(JointBlockLayers(copy.JointBlocks[i]), (a, b) => (a, b)));
        for (int i = 0; i < copy.SingleBlocks.Count; i++)
            pairs.AddRange(SingleBlockLayers(_singleBlocks[i]).Zip(SingleBlockLayers(copy.SingleBlocks[i]), (a, b) => (a, b)));
        foreach (var (source, target) in pairs)
        {
            if (source.ParameterCount != target.ParameterCount)
                throw new InvalidOperationException("The ControlNet copy does not have this predictor's layer sizes.");
        }
        return pairs;
    }

    /// <summary>
    /// Runs a transformer ControlNet's copy on the noisy latent, with the control latent embedded by
    /// <paramref name="controlEmbed"/> (zero-initialized: SD3's <c>pos_embed_input</c>, FLUX's
    /// <c>controlnet_x_embedder</c>) added to its image tokens.
    /// </summary>
    /// <returns>The image tokens after each joint block and after each single-stream block, [batch, tokens, hidden].</returns>
    internal (List<Tensor<T>> Joint, List<Tensor<T>> Single) ForwardControlNetCopy(
        ControlNetCopy copy, DenseLayer<T> controlEmbed,
        Tensor<T> noisySample, int timestep, Tensor<T>? conditioning, Tensor<T> controlLatent)
    {
        if (copy is null) throw new ArgumentNullException(nameof(copy));
        if (controlEmbed is null) throw new ArgumentNullException(nameof(controlEmbed));
        ValidatePatchInput(noisySample);
        ValidatePatchInput(controlLatent);
        if (!noisySample.Shape.ToArray().SequenceEqual(controlLatent.Shape.ToArray()))
            throw new ArgumentException(
                $"The control latent must be [{string.Join(", ", noisySample.Shape)}]; got [{string.Join(", ", controlLatent.Shape)}].",
                nameof(controlLatent));

        var steering = Steering(GetTimestepEmbedding(timestep), PooledTextOf(conditioning), copy);
        var imageTokens = AddPositions(PatchifyAndEmbed(noisySample, copy.PatchEmbed), noisySample.Shape[2], noisySample.Shape[3]);
        int numImageTokens = imageTokens.Shape[1];
        imageTokens = Engine.TensorAdd(imageTokens, PatchifyAndEmbed(controlLatent, controlEmbed));

        var textConditioning = conditioning ?? new Tensor<T>(new[] { noisySample.Shape[0], 1, _contextDim });
        var textTokens = copy.ContextProj.Forward(textConditioning);

        var joint = new List<Tensor<T>>(copy.JointBlocks.Count);
        foreach (var block in copy.JointBlocks)
        {
            var (image, text) = ForwardJointBlock(imageTokens, textTokens, steering, block);
            (imageTokens, textTokens) = (image, text ?? textTokens);
            joint.Add(imageTokens);
        }

        var single = new List<Tensor<T>>(copy.SingleBlocks.Count);
        if (copy.SingleBlocks.Count > 0)
        {
            int textLength = textTokens.Shape[1];
            var combined = ConcatenateSequences(textTokens, imageTokens);
            foreach (var block in copy.SingleBlocks)
            {
                combined = ForwardSingleBlock(combined, steering, block);
                single.Add(ExtractImageTokens(combined, textLength, numImageTokens));
            }
        }

        return (joint, single);
    }

    /// <summary>
    /// Predicts noise with transformer ControlNet residuals added to the image tokens after the joint and
    /// single-stream blocks. With fewer residuals than blocks, block <c>i</c> takes residual <c>i / (blocks / residuals)</c>,
    /// where diffusers' FLUX transformer rounds the quotient up and its SD3 transformer does not.
    /// </summary>
    /// <param name="noisySample">The noisy latent.</param>
    /// <param name="timestep">The timestep.</param>
    /// <param name="conditioning">Optional text conditioning.</param>
    /// <param name="jointResiduals">Residuals for the joint blocks, each [batch, image tokens, hidden]; may be empty.</param>
    /// <param name="singleResiduals">Residuals for the single-stream blocks; may be empty.</param>
    internal Tensor<T> PredictNoiseWithControlResiduals(
        Tensor<T> noisySample, int timestep, Tensor<T>? conditioning,
        IReadOnlyList<Tensor<T>> jointResiduals, IReadOnlyList<Tensor<T>> singleResiduals)
    {
        if (jointResiduals is null) throw new ArgumentNullException(nameof(jointResiduals));
        if (singleResiduals is null) throw new ArgumentNullException(nameof(singleResiduals));
        if (jointResiduals.Count > _jointBlocks.Count)
            throw new ArgumentException(
                $"The predictor has {_jointBlocks.Count} joint blocks; got {jointResiduals.Count} residuals.", nameof(jointResiduals));
        if (singleResiduals.Count > _singleBlocks.Count)
            throw new ArgumentException(
                $"The predictor has {_singleBlocks.Count} single-stream blocks; got {singleResiduals.Count} residuals.",
                nameof(singleResiduals));

        ValidatePatchInput(noisySample);
        var pooledText = PooledTextOf(conditioning);
        using var streaming = BeginWeightStreamingForward();
        var steering = Steering(GetTimestepEmbedding(timestep), pooledText);
        return streaming.Complete(Forward(noisySample, steering, conditioning, jointResiduals, singleResiduals));
    }

    /// <summary>The residual block <paramref name="index"/> of <paramref name="blockCount"/> takes, if any.</summary>
    private Tensor<T>? ControlResidualFor(IReadOnlyList<Tensor<T>>? residuals, int index, int blockCount)
    {
        if (residuals is null || residuals.Count == 0) return null;
        double interval = (double)blockCount / residuals.Count;
        if (_numSingleLayers > 0) interval = Math.Ceiling(interval);
        return residuals[(int)(index / interval)];
    }

    private Tensor<T> AddControlResidual(Tensor<T> imageTokens, Tensor<T> residual)
    {
        if (!imageTokens.Shape.ToArray().SequenceEqual(residual.Shape.ToArray()))
            throw new ArgumentException(
                $"A ControlNet residual must be [{string.Join(", ", imageTokens.Shape)}]; got [{string.Join(", ", residual.Shape)}].");
        return Engine.TensorAdd(imageTokens, residual);
    }

    #endregion

    #region Forward Helpers

    private void ValidatePatchInput(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank != 4)
            throw new ArgumentException("MMDiT requires rank-4 [batch, channels, height, width] input.", nameof(input));
        var shape = input._shape;
        if (shape[0] <= 0 || shape[1] != _inputChannels || shape[2] <= 0 || shape[3] <= 0)
            throw new ArgumentException($"MMDiT requires a positive batch/spatial extent and {_inputChannels} input channels.", nameof(input));
        if (_patchSize <= 0 || shape[2] % _patchSize != 0 || shape[3] % _patchSize != 0)
            throw new ArgumentException($"MMDiT spatial dimensions must be divisible by patch size {_patchSize}.", nameof(input));
    }

    private Tensor<T> PatchifyAndEmbed(Tensor<T> x, DenseLayer<T>? embed = null)
    {
        ValidatePatchInput(x);
        var shape = x._shape;
        int batch = shape[0], channels = shape[1];
        int patchRows = shape[2] / _patchSize, patchColumns = shape[3] / _patchSize;
        int numPatches = patchRows * patchColumns, patchDim = channels * _patchSize * _patchSize;
        // A token's channels are ordered [channel, patchY, patchX], and tokens [patchRow, patchColumn].
        var grid = Engine.Reshape(x, new[] { batch, channels, patchRows, _patchSize, patchColumns, _patchSize });
        var patches = Engine.TensorPermute(grid, new[] { 0, 2, 4, 1, 3, 5 });
        var flatPatches = Engine.Reshape(patches, new[] { batch * numPatches, patchDim });
        return Engine.Reshape((embed ?? _patchEmbed).Forward(flatPatches), new[] { batch, numPatches, _hiddenSize });
    }

    private Tensor<T> AddPositions(Tensor<T> tokens, int height, int width)
    {
        var grid = (Rows: height / _patchSize, Columns: width / _patchSize);
        if (_posEmbed is null || _posEmbedGrid != grid)
        {
            _posEmbed = _math.CentredPositions(grid.Rows, grid.Columns, _options.PositionTableSize, _options.SampleSize, _patchSize);
            _posEmbedGrid = grid;
        }

        // [1, tokens, width] broadcasts over the batch.
        return Engine.TensorAdd<T>(tokens, _posEmbed);
    }

    /// <summary>One joint block: the image tokens, and the text tokens unless the block only updates the image.</summary>
    private (Tensor<T> Image, Tensor<T>? Text) ForwardJointBlock(
        Tensor<T> imageTokens, Tensor<T> textTokens, Tensor<T> steering, MMDiTBlock block)
    {
        // Image parts: shift, scale, gate for the attention, the same for the MLP and, with dual attention, for that.
        var image = block.ImageAdaLN.Forward(steering);
        var imageNorm = _math.Normalize(imageTokens);
        var imageIn = _math.Modulate(imageNorm, _math.Part(image, 0), _math.Part(image, 1));

        // A text side that ends here has only a scale and a shift, in that order.
        bool imageOnly = block.TextOutProj is null || block.TextMLP1 is null || block.TextMLP2 is null;
        var text = block.TextAdaLN.Forward(steering);
        var textIn = _math.Modulate(_math.Normalize(textTokens), _math.Part(text, imageOnly ? 1 : 0), _math.Part(text, imageOnly ? 0 : 1));

        // One attention over both streams: every query sees the keys of text and image.
        var keys = Join(Heads(block.TextKProj, block.TextKNorm, textIn), Heads(block.ImageKProj, block.ImageKNorm, imageIn));
        var values = Join(Heads(block.TextVProj, null, textIn), Heads(block.ImageVProj, null, imageIn));
        var imageAttention = _math.Attend(Heads(block.ImageQProj, block.ImageQNorm, imageIn), keys, values);
        imageTokens = _math.AddGated(imageTokens, block.ImageOutProj.Forward(imageAttention), _math.Part(image, 2));

        if (block.DualQProj is { } dualQ && block.DualKProj is { } dualK && block.DualVProj is { } dualV && block.DualOutProj is { } dualOut)
        {
            var dualIn = _math.Modulate(imageNorm, _math.Part(image, 6), _math.Part(image, 7));
            var dual = _math.Attend(Heads(dualQ, block.DualQNorm, dualIn), Heads(dualK, block.DualKNorm, dualIn), Heads(dualV, null, dualIn));
            imageTokens = _math.AddGated(imageTokens, dualOut.Forward(dual), _math.Part(image, 8));
        }

        var imageMlp = _math.Modulate(_math.Normalize(imageTokens), _math.Part(image, 3), _math.Part(image, 4));
        imageTokens = _math.AddGated(imageTokens, block.ImageMLP2.Forward(block.ImageMLP1.Forward(imageMlp)), _math.Part(image, 5));

        if (block.TextOutProj is not { } textOut || block.TextMLP1 is not { } textMlp1 || block.TextMLP2 is not { } textMlp2)
            return (imageTokens, null);
        var textAttention = _math.Attend(Heads(block.TextQProj, block.TextQNorm, textIn), keys, values);
        textTokens = _math.AddGated(textTokens, textOut.Forward(textAttention), _math.Part(text, 2));
        var textMlp = _math.Modulate(_math.Normalize(textTokens), _math.Part(text, 3), _math.Part(text, 4));
        textTokens = _math.AddGated(textTokens, textMlp2.Forward(textMlp1.Forward(textMlp)), _math.Part(text, 5));
        return (imageTokens, textTokens);
    }

    /// <summary>A projection split into heads, each normalized when the block has a norm for it.</summary>
    private Tensor<T> Heads(DenseLayer<T> projection, RMSNormalizationLayer<T>? norm, Tensor<T> tokens)
    {
        var heads = _math.SplitHeads(projection.Forward(tokens));
        return norm is null ? heads : norm.Forward(heads);
    }

    private Tensor<T> Join(Tensor<T> text, Tensor<T> image) => Engine.TensorConcatenate<T>(new[] { text, image }, axis: 2);

    /// <summary>One single-stream block over the joined text and image tokens.</summary>
    private Tensor<T> ForwardSingleBlock(Tensor<T> combined, Tensor<T> steering, MMDiTSingleBlock block)
    {
        var modulation = block.AdaLN.Forward(steering);
        var normed = _math.Modulate(block.Norm.Forward(combined), _math.Part(modulation, 0), _math.Part(modulation, 1));
        var attention = _math.Attend(Heads(block.QProj, null, normed), Heads(block.KProj, null, normed), Heads(block.VProj, null, normed));
        // Attention and MLP run side by side and share the gate.
        var residual = Engine.TensorAdd(block.OutProj.Forward(attention), block.MLP2.Forward(block.MLP1.Forward(normed)));
        return _math.AddGated(combined, residual, _math.Part(modulation, 2));
    }

    private Tensor<T> FinalLayer(Tensor<T> imageTokens, Tensor<T> steering)
    {
        var modulation = _adalnModulation.Forward(steering);
        var normed = _math.Modulate(_math.Normalize(imageTokens), _math.Part(modulation, 1), _math.Part(modulation, 0));
        int batch = normed.Shape[0], numPatches = normed.Shape[1];
        var rows = Engine.Reshape(normed, new[] { batch * numPatches, _hiddenSize });
        return Engine.Reshape(_outputProj.Forward(rows), new[] { batch, numPatches, OutputChannels * _patchSize * _patchSize });
    }

    private Tensor<T> Unpatchify(Tensor<T> patches, int height, int width)
    {
        int batch = patches.Shape[0];
        // A predicted patch is ordered [patchY, patchX, channel], unlike the embedded one.
        var grid = Engine.Reshape(patches,
            new[] { batch, height / _patchSize, width / _patchSize, _patchSize, _patchSize, OutputChannels });
        var image = Engine.TensorPermute(grid, new[] { 0, 5, 1, 3, 2, 4 });
        return Engine.Reshape(image, new[] { batch, OutputChannels, height, width });
    }

    #endregion

    #region Tensor Utilities

    private Tensor<T> ConcatenateSequences(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorConcatenate<T>(new[] { a, b }, axis: 1);
    }

    private Tensor<T> ExtractImageTokens(Tensor<T> combined, int textLen, int imageLen)
    {
        return Engine.TensorNarrow(combined, 1, textLen, imageLen);
    }

    #endregion

    #region Published Weights

    private void LoadPublishedWeights()
    {
        if (_options.Pretrained is not { } source || AiDotNet.Models.CloneEngine.IsRebuildingModel) return;
        using var published = new PretrainedFiles(source).OpenWeights(PretrainedFiles.DiffusersWeights, _ => true);
        LoadTorchWeights(published.Weights);
        published.RequireAllUsed();
    }

    /// <summary>Loads the state dict of a diffusers <c>SD3Transformer2DModel</c>.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        if (_singleBlocks.Count > 0)
            throw new NotSupportedException("Stable Diffusion 3's published transformers have no single-stream blocks.");
        int patch = _patchSize;
        var kernel = _patchEmbed.GetWeights();
        source.CopyTransposedTo("pos_embed.proj.weight", new[] { _hiddenSize, _inputChannels, patch, patch }, _hiddenSize, PatchDimension, kernel);
        Engine.InvalidatePersistentTensor(kernel);
        var bias = _patchEmbed.GetBiases();
        source.CopyTo("pos_embed.proj.bias", new[] { _hiddenSize }, bias);
        Engine.InvalidatePersistentTensor(bias);
        if (source.Contains("pos_embed.pos_embed")) CheckStoredPositions(source);

        Load(_timeEmbed1, TimestepFeatures, _hiddenSize, "time_text_embed.timestep_embedder.linear_1");
        Load(_timeEmbed2, _hiddenSize, _hiddenSize, "time_text_embed.timestep_embedder.linear_2");
        Load(_pooledEmbed1, _options.PooledTextDimension, _hiddenSize, "time_text_embed.text_embedder.linear_1");
        Load(_pooledEmbed2, _hiddenSize, _hiddenSize, "time_text_embed.text_embedder.linear_2");
        Load(_contextProj, _contextDim, _hiddenSize, "context_embedder");
        Load(_adalnModulation, _hiddenSize, 2 * _hiddenSize, "norm_out.linear");
        Load(_outputProj, _hiddenSize, OutputChannels * patch * patch, "proj_out");

        for (int i = 0; i < _jointBlocks.Count; i++)
        {
            var block = _jointBlocks[i];
            string name = $"transformer_blocks.{i}";
            Load(block.ImageAdaLN, _hiddenSize, (block.DualQProj is null ? 6 : 9) * _hiddenSize, $"{name}.norm1.linear");
            Load(block.TextAdaLN, _hiddenSize, (block.TextOutProj is null ? 2 : 6) * _hiddenSize, $"{name}.norm1_context.linear");
            LoadSquare(block.ImageQProj, $"{name}.attn.to_q");
            LoadSquare(block.ImageKProj, $"{name}.attn.to_k");
            LoadSquare(block.ImageVProj, $"{name}.attn.to_v");
            LoadSquare(block.ImageOutProj, $"{name}.attn.to_out.0");
            LoadSquare(block.TextQProj, $"{name}.attn.add_q_proj");
            LoadSquare(block.TextKProj, $"{name}.attn.add_k_proj");
            LoadSquare(block.TextVProj, $"{name}.attn.add_v_proj");
            LoadSquare(block.TextOutProj, $"{name}.attn.to_add_out");
            LoadNorm(block.ImageQNorm, $"{name}.attn.norm_q");
            LoadNorm(block.ImageKNorm, $"{name}.attn.norm_k");
            LoadNorm(block.TextQNorm, $"{name}.attn.norm_added_q");
            LoadNorm(block.TextKNorm, $"{name}.attn.norm_added_k");
            LoadSquare(block.DualQProj, $"{name}.attn2.to_q");
            LoadSquare(block.DualKProj, $"{name}.attn2.to_k");
            LoadSquare(block.DualVProj, $"{name}.attn2.to_v");
            LoadSquare(block.DualOutProj, $"{name}.attn2.to_out.0");
            LoadNorm(block.DualQNorm, $"{name}.attn2.norm_q");
            LoadNorm(block.DualKNorm, $"{name}.attn2.norm_k");
            Load(block.ImageMLP1, _hiddenSize, MlpHidden, $"{name}.ff.net.0.proj");
            Load(block.ImageMLP2, MlpHidden, _hiddenSize, $"{name}.ff.net.2");
            Load(block.TextMLP1, _hiddenSize, MlpHidden, $"{name}.ff_context.net.0.proj");
            Load(block.TextMLP2, MlpHidden, _hiddenSize, $"{name}.ff_context.net.2");
        }
        InvalidateCompiledPlans();

        void Load(DenseLayer<T>? layer, int inputs, int outputs, string name)
        {
            if (layer is not null) TextEncoderMath<T>.LoadLinear(Engine, layer, inputs, outputs, source, name);
        }

        void LoadSquare(DenseLayer<T>? layer, string name) => Load(layer, _hiddenSize, _hiddenSize, name);

        void LoadNorm(RMSNormalizationLayer<T>? layer, string name)
        {
            if (layer is null) return;
            var gamma = layer.GetGammaTensor();
            source.CopyTo($"{name}.weight", new[] { _hiddenSize / _numHeads }, gamma);
            Engine.InvalidatePersistentTensor(gamma);
        }
    }

    /// <summary>
    /// A checkpoint stores its position table. This network computes its own, so a checkpoint made with other positions must
    /// not load as if they were the same.
    /// </summary>
    private void CheckStoredPositions(TorchTensorSource source)
    {
        // The published tables are stored in half precision.
        const double tolerance = 0.004;
        int side = _options.PositionTableSize, half = _hiddenSize / 2;
        var axis = DiffusionTransformerMath<T>.PositionValues(side, 0, side, _options.SampleSize, _patchSize, half / 2);
        source.ReadChunks("pos_embed.pos_embed", new[] { 1, side * side, _hiddenSize }, (start, values) =>
        {
            for (int k = 0; k < values.Length; k++)
            {
                long index = (long)start + k;
                int token = (int)(index / _hiddenSize), channel = (int)(index % _hiddenSize);
                double expected = channel < half ? axis[token % side * half + channel] : axis[token / side * half + channel - half];
                if (!(Math.Abs(values[k] - expected) <= tolerance))
                    throw new InvalidDataException(
                        $"The checkpoint's positions differ from this network's at table row {token / side}, column {token % side}; "
                        + "SampleSize and PositionTableSize must be the ones it was trained with.");
            }
        });
    }

    #endregion

    #region Parameter Management

    /// <summary>
    /// True once this predictor's lazy weights have been materialized (its patch-embed is initialized,
    /// which the first forward triggers). A never-materialized foundation-scale model has nothing to copy,
    /// so internal callers (e.g. a wrapping model's <c>Clone</c>) can skip the multi-GB parameter copy and
    /// stay lazy. Internal: this is clone/streaming materialization plumbing, not public model behavior.
    /// </summary>
    internal bool WeightsMaterialized => _patchEmbed.IsInitialized;

    #endregion

    #region ICloneable Implementation

    /// <summary>
    /// Materializes <paramref name="clone"/> through one throwaway probe forward (the same path the
    /// source's weights resolved on) and then copies this predictor's weights into it.
    /// </summary>
    /// <remarks>
    /// The LazyDense weights resolve+allocate through the FORWARD path (EnsureInitializedFromInput)
    /// — a different entry than the SetParameters/GetParameters path (EnsureInitialized). Copying
    /// parameters into a clone whose layers were never forwarded leaves its first real forward to
    /// re-resolve and RNG-initialize along the forward path, discarding the copied values and
    /// diverging from the source (the #1706 HiDream/MMDiTX Clone_ShouldProduceIdenticalOutput
    /// failure). Run one throwaway forward to materialize the clone through the same path the source
    /// used, THEN copy the source's weights so they persist. Shared by the base <see cref="Clone"/>
    /// and the <c>MMDiTXNoisePredictor</c> override so both materialize-then-copy rather than copy
    /// onto unmaterialized layers. Gated on the source having been forwarded (a never-forwarded
    /// foundation-scale model has nothing materialized to copy and must not pay a full forward here).
    /// </remarks>
    protected void ProbeMaterializeAndCopyInto(MMDiTNoisePredictor<T> clone)
    {
        if (!_patchEmbed.IsInitialized) return;

        int probeSpatial = _patchSize * 2;
        var probe = new Tensor<T>(new[] { 1, _inputChannels, probeSpatial, probeSpatial });
        // A null-conditioned probe only materializes the unconditional (image-stream) path.
        // When the source ran conditioned forwards its context projection (_contextProj) and
        // text-stream block layers are materialized, so probe the clone WITH a representative
        // text-conditioning tensor — otherwise those layers stay lazy on the clone and re-init
        // with fresh RNG on the first conditioned forward, diverging from the source.
        Tensor<T>? probeConditioning = _contextProj.IsInitialized
            ? new Tensor<T>(new[] { 1, 1, _contextDim })
            : null;
        if (probeConditioning is not null && _options.PooledTextDimension > 0)
            PooledText<T>.Attach(probeConditioning, new Tensor<T>(new[] { 1, _options.PooledTextDimension }));
        clone.PredictNoise(probe, timestep: 0, conditioning: probeConditioning);
        // Layer-by-layer copy: each layer's GetParameters/SetParameters works on its own small
        // vector, so cloning never materializes one contiguous foundation-scale parameter vector
        // (the flat List<T> -> ToArray() path in GetParameters that OOMs at SD3/FLUX scale).
        clone.CopyParametersFrom(this);
        // The probe forward traced a compiled plan over the clone's random init; drop it so
        // the next real forward re-traces against the copied weights.
        clone.InvalidateCompiledPlans();
    }

    /// <summary>
    /// Copies trained weights from <paramref name="source"/> into this predictor layer by layer,
    /// without ever materializing a single contiguous parameter vector. Both predictors enumerate
    /// their layers via the same <see cref="EnumerateLayers"/> order, so each source layer is paired
    /// with its target and copied through that layer's own (small) <c>GetParameters</c>/
    /// <c>SetParameters</c>. This is the foundation-scale-safe path that <see cref="Clone"/> uses
    /// instead of <c>SetParameters(GetParameters())</c>, whose flat allocation OOMs at SD3/FLUX scale.
    /// </summary>
    private void CopyParametersFrom(MMDiTNoisePredictor<T> source)
    {
        Guard.NotNull(source);

        using var src = source.EnumerateLayers().GetEnumerator();
        using var dst = EnumerateLayers().GetEnumerator();

        while (src.MoveNext())
        {
            if (!dst.MoveNext())
            {
                throw new InvalidOperationException(
                    "Clone has fewer layers than the source MMDiT predictor; architectures differ.");
            }

            // Per-layer copy. A lazy source layer reports an empty vector and the corresponding
            // SetParameters is a no-op, which is correct: the clone's matching layer was probed to
            // the same materialization state, so both stay lazy together.
            AiDotNet.Models.Parameters.ParameterTransfer.CopyLayer(src.Current, dst.Current);
        }

        if (dst.MoveNext())
        {
            throw new InvalidOperationException(
                "Clone has more layers than the source MMDiT predictor; architectures differ.");
        }
    }

    #endregion

    #region Block Structures

    /// <summary>
    /// A joint block: an image and a text stream with weights of their own that share one attention.
    /// </summary>
    /// <remarks>
    /// The layer normalizations have no weights and are not listed. The adaptive layers turn the network's timestep and pooled
    /// text vector, after its SiLU, into shift, scale and gate for the attention, then the MLP and then the dual attention.
    /// </remarks>
    public class MMDiTBlock
    {
        /// <summary>The image stream's modulation: 6 widths out, or 9 with dual attention.</summary>
        public required DenseLayer<T> ImageAdaLN { get; set; }
        public required DenseLayer<T> ImageQProj { get; set; }
        public required DenseLayer<T> ImageKProj { get; set; }
        public required DenseLayer<T> ImageVProj { get; set; }
        public required DenseLayer<T> ImageOutProj { get; set; }
        /// <summary>Normalizes each head's image queries; null leaves them as they are.</summary>
        public RMSNormalizationLayer<T>? ImageQNorm { get; set; }
        /// <summary>Normalizes each head's image keys; null leaves them as they are.</summary>
        public RMSNormalizationLayer<T>? ImageKNorm { get; set; }
        public required DenseLayer<T> ImageMLP1 { get; set; }
        public required DenseLayer<T> ImageMLP2 { get; set; }

        /// <summary>The queries of the image stream's second attention, over the image alone; null for a block without one.</summary>
        public DenseLayer<T>? DualQProj { get; set; }
        /// <summary>The keys of the second attention.</summary>
        public DenseLayer<T>? DualKProj { get; set; }
        /// <summary>The values of the second attention.</summary>
        public DenseLayer<T>? DualVProj { get; set; }
        /// <summary>The output projection of the second attention.</summary>
        public DenseLayer<T>? DualOutProj { get; set; }
        /// <summary>Normalizes each head's queries in the second attention; null leaves them as they are.</summary>
        public RMSNormalizationLayer<T>? DualQNorm { get; set; }
        /// <summary>Normalizes each head's keys in the second attention; null leaves them as they are.</summary>
        public RMSNormalizationLayer<T>? DualKNorm { get; set; }

        /// <summary>The text stream's modulation: 6 widths out, or 2 (scale, shift) in a last block.</summary>
        public required DenseLayer<T> TextAdaLN { get; set; }
        public required DenseLayer<T> TextQProj { get; set; }
        public required DenseLayer<T> TextKProj { get; set; }
        public required DenseLayer<T> TextVProj { get; set; }
        /// <summary>The text stream's output projection; null, like the text MLP, in a last block, which only updates the image.</summary>
        public DenseLayer<T>? TextOutProj { get; set; }
        /// <summary>Normalizes each head's text queries; null leaves them as they are.</summary>
        public RMSNormalizationLayer<T>? TextQNorm { get; set; }
        /// <summary>Normalizes each head's text keys; null leaves them as they are.</summary>
        public RMSNormalizationLayer<T>? TextKNorm { get; set; }
        /// <summary>The first layer of the text MLP; null in a last block.</summary>
        public DenseLayer<T>? TextMLP1 { get; set; }
        /// <summary>The second layer of the text MLP; null in a last block.</summary>
        public DenseLayer<T>? TextMLP2 { get; set; }
    }

    /// <summary>
    /// Single-stream MMDiT block (FLUX-style) where text and image tokens
    /// are processed together through shared self-attention and parallel MLP.
    /// </summary>
    public class MMDiTSingleBlock
    {
        public required LayerNormalizationLayer<T> Norm { get; set; }
        public required DenseLayer<T> QProj { get; set; }
        public required DenseLayer<T> KProj { get; set; }
        public required DenseLayer<T> VProj { get; set; }
        public required DenseLayer<T> OutProj { get; set; }
        public required DenseLayer<T> MLP1 { get; set; }
        public required DenseLayer<T> MLP2 { get; set; }
        public required DenseLayer<T> AdaLN { get; set; }
    }

    #endregion

    #region Layer-Level Backpropagation

    /// <inheritdoc />
    protected override Vector<T> GetParameterGradients() =>
        new Vector<T>(ReflectInstanceLayers(this).SelectMany(layer => layer.GetParameterGradients().AsSpan().ToArray()).ToArray());

    #endregion
}
