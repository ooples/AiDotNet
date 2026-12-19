using System.Diagnostics.CodeAnalysis;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.Attention;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// U-Net architecture for noise prediction in diffusion models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The U-Net is the most common architecture for diffusion model noise prediction.
/// It has an encoder-decoder structure with skip connections that help preserve
/// fine-grained details during the denoising process.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of U-Net like a funnel:
/// 1. Encoder (going down): Compresses the image, capturing patterns at different scales
/// 2. Middle: Processes the most compressed representation
/// 3. Decoder (going up): Expands back to original size, using skip connections
///
/// Skip connections are like "shortcuts" that connect encoder layers directly to
/// decoder layers, helping the network preserve fine details that might otherwise
/// be lost during compression.
/// </para>
/// <para>
/// This implementation follows the Stable Diffusion architecture with:
/// - Residual blocks with group normalization
/// - Self-attention at lower resolutions
/// - Cross-attention for text conditioning
/// - Time embedding injection via adaptive normalization
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var predictor = new UNetNoisePredictor&lt;float&gt;(inputChannels: 4, baseChannels: 320, contextDim: 768);
/// var noisyLatent = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 4, 64, 64 });
/// var predicted = predictor.PredictNoise(noisyLatent, timestep: 500);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Denoising)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Denoising Diffusion Probabilistic Models", "https://arxiv.org/abs/2006.11239")]
public partial class UNetNoisePredictor<T> : NoisePredictorBase<T>
{

    /// <summary>
    /// Channel multipliers for each resolution level.
    /// </summary>
    private readonly int[] _channelMultipliers;

    /// <summary>
    /// Number of residual blocks per resolution level.
    /// </summary>
    private readonly int _numResBlocks;

    /// <summary>
    /// Resolutions at which to apply attention.
    /// </summary>
    private readonly int[] _attentionResolutions;

    /// <summary>
    /// Encoder blocks (downsampling path).
    /// </summary>
    private readonly List<UNetBlock> _encoderBlocks;

    /// <summary>
    /// Middle blocks (bottleneck).
    /// </summary>
    private readonly List<UNetBlock> _middleBlocks;

    /// <summary>
    /// Decoder blocks (upsampling path).
    /// </summary>
    private readonly List<UNetBlock> _decoderBlocks;

    /// <summary>
    /// Input convolution.
    /// </summary>
    private ConvolutionalLayer<T>? _inputConv;

    /// <summary>
    /// Output convolution.
    /// </summary>
    private ConvolutionalLayer<T>? _outputConv;

    /// <summary>
    /// GroupNorm over the last decoder feature map, followed by SiLU, ahead of <see cref="_outputConv"/>: LDM's
    /// UNetModel.out = Sequential(normalization(ch), SiLU(), conv_nd(...)), diffusers' conv_norm_out + conv_act.
    /// </summary>
    private GroupNormalizationLayer<T>? _outputNorm;

    // SDXL's add_embedding (Linear, SiLU, Linear), present when the architecture options give its input width.
    private DenseLayer<T>? _addEmbedding1;
    private DenseLayer<T>? _addEmbedding2;

    /// <summary>
    /// Time embedding MLP.
    /// </summary>
    private DenseLayer<T>? _timeEmbedMlp1;
    private DenseLayer<T>? _timeEmbedMlp2;

    /// <summary>
    /// Cached input for backward pass.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastInput;

    /// <summary>
    /// Cached output for backward pass.
    /// </summary>
    [Scratch]
    private Tensor<T>? _lastOutput;

    /// <summary>
    /// True once this instance has runtime weight state that a clone must
    /// preserve. Constructor-time eager placeholders do not count: default
    /// paper-scale scaffolds should clone structurally until a caller forwards
    /// data or assigns parameters.
    /// </summary>
    private bool _preserveMaterializedParameters;

    /// <summary>
    /// Number of input channels.
    /// </summary>
    private readonly int _inputChannels;

    /// <summary>
    /// Number of output channels.
    /// </summary>
    private readonly int _outputChannels;

    /// <summary>
    /// Base channel count.
    /// </summary>
    private readonly int _baseChannels;

    /// <summary>
    /// Time embedding dimension.
    /// </summary>
    private readonly int _timeEmbeddingDim;

    /// <summary>
    /// Context dimension for cross-attention.
    /// </summary>
    private readonly int _contextDim;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    private readonly int _numHeads;

    // The attention module settings (LDM spatial transformer by default).
    private readonly UNetArchitectureOptions _attention;

    /// <summary>
    /// Latent spatial height for the noise predictor (default: 64).
    /// </summary>
    private readonly int _inputHeight;

    /// <summary>
    /// The neural network architecture configuration, if provided.
    /// </summary>
    private readonly NeuralNetworkArchitecture<T>? _architecture;

    /// <summary>
    /// Tracks whether the U-Net layer graph has been built. Default paper-scale
    /// constructors defer this work so simple model construction stays cheap.
    /// </summary>
    /// <remarks>A latch, not model state: the constructor rebuilds the graph and the payload carries its weights.</remarks>
    [Scratch]
    private bool _layersInitialized;

    /// <inheritdoc />
    public override int InputChannels => _inputChannels;

    /// <inheritdoc />
    public override int OutputChannels => _outputChannels;

    /// <inheritdoc />
    public override int BaseChannels => _baseChannels;

    /// <summary>Gets the number of attention heads in the U-Net's transformer blocks.</summary>
    public int NumHeads => _numHeads;

    /// <summary>
    /// Gets the per-level channel multipliers of this UNet's encoder/decoder. Exposed so a paired
    /// ControlNet control branch can mirror the base UNet's channel configuration exactly. Returns a
    /// defensive copy so callers cannot mutate the predictor's internal architecture array.
    /// </summary>
    public int[] ChannelMultipliers => (int[])_channelMultipliers.Clone();

    /// <inheritdoc />
    public override int TimeEmbeddingDim => _timeEmbeddingDim;

    /// <inheritdoc />
    public override bool SupportsCFG => true;

    /// <inheritdoc />
    public override bool SupportsCrossAttention => _contextDim > 0;

    /// <inheritdoc />
    public override int ContextDimension => _contextDim;

    /// <summary>
    /// Initializes a new instance of the UNetNoisePredictor class with full customization support.
    /// </summary>
    /// <param name="architecture">
    /// Optional neural network architecture with custom layers. If the architecture's Layers
    /// list contains layers, those will be used for the encoder blocks. If null or empty,
    /// industry-standard layers from the Stable Diffusion paper are created automatically.
    /// </param>
    /// <param name="inputChannels">Number of input channels (default: 4 for latent diffusion).</param>
    /// <param name="outputChannels">Number of output channels (default: same as input).</param>
    /// <param name="baseChannels">Base channel count (default: 320 for SD).</param>
    /// <param name="channelMultipliers">Channel multipliers per level (default: [1, 2, 4, 4]).</param>
    /// <param name="numResBlocks">Number of residual blocks per level (default: 2).</param>
    /// <param name="attentionResolutions">
    /// The downsampling factors at which the U-Net attends, as LDM's <c>attention_resolutions</c>: level l of the
    /// encoder and decoder (feature maps 2^l times smaller than the input) has self- and cross-attention when 2^l is
    /// in the list. Default [4, 2, 1]: Stable Diffusion's attention at levels 0, 1 and 2 and none at the lowest level.
    /// Each factor must be a power of two that one of the U-Net's levels reaches.
    /// </param>
    /// <param name="contextDim">Context dimension for cross-attention (default: 768 for CLIP).</param>
    /// <param name="numHeads">Number of attention heads (default: 8).</param>
    /// <param name="inputHeight">Latent spatial height (default: 64 for SD 512/8).</param>
    /// <param name="encoderBlocks">
    /// Optional custom encoder blocks. If provided, these blocks are used instead of creating
    /// default blocks. This allows full customization of the encoder path.
    /// </param>
    /// <param name="middleBlocks">
    /// Optional custom middle (bottleneck) blocks.
    /// </param>
    /// <param name="decoderBlocks">
    /// Optional custom decoder blocks.
    /// </param>
    /// <param name="lossFunction">Optional loss function (default: MSE).</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> All parameters are optional with industry-standard defaults
    /// from the original Stable Diffusion paper. You can create a ready-to-use U-Net
    /// with no arguments, or customize any component:
    ///
    /// <code>
    /// // Default configuration (recommended for most users)
    /// var unet = new UNetNoisePredictor&lt;float&gt;();
    ///
    /// // Custom layers via NeuralNetworkArchitecture
    /// var arch = new NeuralNetworkArchitecture&lt;float&gt;(..., layers: myCustomLayers);
    /// var unet2 = new UNetNoisePredictor&lt;float&gt;(architecture: arch);
    ///
    /// // SDXL configuration
    /// var unet3 = new UNetNoisePredictor&lt;float&gt;(
    ///     baseChannels: 320,
    ///     channelMultipliers: new[] { 1, 2, 4 },
    ///     contextDim: 2048);
    /// </code>
    /// </para>
    /// </remarks>
    public UNetNoisePredictor(
        NeuralNetworkArchitecture<T>? architecture = null,
        int inputChannels = 4,
        int? outputChannels = null,
        int baseChannels = 320,
        int[]? channelMultipliers = null,
        int numResBlocks = 2,
        int[]? attentionResolutions = null,
        int contextDim = 768,
        int numHeads = 8,
        int inputHeight = 64,
        List<UNetBlock>? encoderBlocks = null,
        List<UNetBlock>? middleBlocks = null,
        List<UNetBlock>? decoderBlocks = null,
        ILossFunction<T>? lossFunction = null,
        int? seed = null,
        UNetArchitectureOptions? architectureOptions = null)
        : base(lossFunction, seed)
    {
        _architecture = architecture;
        _inputChannels = inputChannels;
        _outputChannels = outputChannels ?? inputChannels;
        _baseChannels = baseChannels;
        _channelMultipliers = channelMultipliers ?? [1, 2, 4, 4];
        _numResBlocks = numResBlocks;
        _attentionResolutions = attentionResolutions ?? [4, 2, 1];
        ValidateAttentionResolutions(_attentionResolutions, _channelMultipliers.Length);
        _contextDim = contextDim;
        _numHeads = numHeads;
        _attention = architectureOptions ?? new UNetArchitectureOptions();
        ValidateAttentionOptions(_attention, _channelMultipliers.Length);
        _timeEmbeddingDim = baseChannels * 4;
        _inputHeight = inputHeight;

        _encoderBlocks = new List<UNetBlock>();
        _middleBlocks = new List<UNetBlock>();
        _decoderBlocks = new List<UNetBlock>();

        bool hasCustomBlocks =
            encoderBlocks is { Count: > 0 } &&
            middleBlocks is { Count: > 0 } &&
            decoderBlocks is { Count: > 0 };
        // Building the module graph is allocation-free: every paper-scale weight uses a lazy
        // factory below. Construct it once here so parameter/layout/clone code can discover the
        // same graph mechanically without a model-specific readiness override.
        InitializeLayers(
            architecture,
            hasCustomBlocks ? encoderBlocks : null,
            hasCustomBlocks ? middleBlocks : null,
            hasCustomBlocks ? decoderBlocks : null);
    }

    [MemberNotNull(nameof(_inputConv), nameof(_outputConv), nameof(_timeEmbedMlp1), nameof(_timeEmbedMlp2))]
    private void EnsureLayersInitialized()
    {
        if (!_layersInitialized)
        {
            InitializeLayers(_architecture, null, null, null);
        }

        if (_inputConv is null || _outputConv is null || _timeEmbedMlp1 is null || _timeEmbedMlp2 is null)
        {
            throw new InvalidOperationException("U-Net layer initialization completed without required projection layers.");
        }
    }

    /// <summary>
    /// Initializes all layers of the U-Net, using custom layers from the user
    /// if provided or creating industry-standard layers from the Stable Diffusion paper.
    /// </summary>
    /// <param name="architecture">Optional architecture with custom layers.</param>
    /// <param name="customEncoderBlocks">Optional custom encoder blocks.</param>
    /// <param name="customMiddleBlocks">Optional custom middle blocks.</param>
    /// <param name="customDecoderBlocks">Optional custom decoder blocks.</param>
    /// <remarks>
    /// <para>
    /// Layer resolution order:
    /// 1. If custom encoder/middle/decoder blocks are provided directly, use those
    /// 2. If a NeuralNetworkArchitecture with layers is provided, wrap those as encoder blocks
    /// 3. Otherwise, create industry-standard layers from the Stable Diffusion paper
    /// </para>
    /// </remarks>
    private void InitializeLayers(
        NeuralNetworkArchitecture<T>? architecture,
        List<UNetBlock>? customEncoderBlocks,
        List<UNetBlock>? customMiddleBlocks,
        List<UNetBlock>? customDecoderBlocks)
    {
        if (_layersInitialized)
        {
            return;
        }

        // All four fan-ins are fixed by the U-Net architecture. These factories record their
        // exact shapes without allocating values, so metadata stays cheap while the shared layer
        // lifecycle can materialize reads/restores without a dummy forward.
        _inputConv = CreateInputConv();
        _timeEmbedMlp1 = CreateTimeEmbeddingProjection(first: true);
        _timeEmbedMlp2 = CreateTimeEmbeddingProjection(first: false);
        if (_attention.AdditionEmbeddingInputDim is int addDim)
        {
            _addEmbedding1 = LazyDense(addDim, _timeEmbeddingDim, new SiLUActivation<T>());
            _addEmbedding2 = LazyDense(_timeEmbeddingDim, _timeEmbeddingDim, new IdentityActivation<T>());
        }
        int outputNormChannels = _baseChannels * _channelMultipliers[0];
        _outputNorm = new GroupNormalizationLayer<T>(
            DiffusionResBlock<T>.ComputeNumGroups(outputNormChannels, 32), outputNormChannels, 1e-5);
        // The output conv starts at zero, as in Ho et al. (init_scale=0.) and LDM (zero_module): an untrained
        // predictor predicts zero noise instead of a random field, which is the MSE-optimal start.
        _outputConv = ConvolutionalLayer<T>.WithInputDepth(
            _baseChannels * _channelMultipliers[0], _outputChannels,
            kernelSize: 3, stride: 1, padding: 1,
            activationFunction: new IdentityActivation<T>(),
            initializationStrategy: InitializationStrategies<T>.Zero);

        // Priority 1: Use custom blocks passed directly
        if (customEncoderBlocks != null && customEncoderBlocks.Count > 0 &&
            customMiddleBlocks != null && customMiddleBlocks.Count > 0 &&
            customDecoderBlocks != null && customDecoderBlocks.Count > 0)
        {
            _encoderBlocks.AddRange(customEncoderBlocks);
            _middleBlocks.AddRange(customMiddleBlocks);
            _decoderBlocks.AddRange(customDecoderBlocks);
            _layersInitialized = true;
            return;
        }

        // Priority 2: Use layers from NeuralNetworkArchitecture as encoder ResBlocks
        if (architecture?.Layers != null && architecture.Layers.Count > 0)
        {
            foreach (var layer in architecture.Layers)
            {
                _encoderBlocks.Add(new UNetBlock { ResBlock = layer });
            }
            CreateDefaultMiddleBlocks(_middleBlocks, _baseChannels * _channelMultipliers[^1]);
            CreateDefaultDecoderBlocks(ldmSkips: false);
            _layersInitialized = true;
            return;
        }

        // Priority 3: Create industry-standard layers from the Stable Diffusion paper
        CreateDefaultEncoderBlocks(_encoderBlocks);
        CreateDefaultMiddleBlocks(_middleBlocks, _baseChannels * _channelMultipliers[^1]);
        CreateDefaultDecoderBlocks(ldmSkips: true);
        _layersInitialized = true;
    }

    /// <summary>
    /// Whether encoder/decoder level <paramref name="level"/> attends: its downsampling factor 2^level is one of the
    /// attention resolutions (LDM's <c>ds in attention_resolutions</c>). The list used to be read as level indices,
    /// so the LDM configurations' [4, 2, 1] gave levels 1 and 2 attention, none at full resolution, and the 4 was
    /// silently dropped.
    /// </summary>
    private bool AttendsAtLevel(int level) =>
        Array.IndexOf(_attentionResolutions, 1 << level) >= 0
        // A transformer depth of 0 (SDXL's first level) means no attention module at that level.
        && !(_attention.Kind == UNetAttentionKind.SpatialTransformer
             && _attention.TransformerDepth is { } depths && depths[level] == 0);

    private static void ValidateAttentionResolutions(int[] resolutions, int levels)
    {
        int deepest = 1 << Math.Max(0, levels - 1);
        foreach (int factor in resolutions)
        {
            if (factor <= 0 || (factor & (factor - 1)) != 0 || factor > deepest)
                throw new ArgumentOutOfRangeException(nameof(resolutions),
                    $"Attention resolution {factor} is not a downsampling factor of this U-Net: with {levels} levels the " +
                    $"factors are 1, 2, ..., {deepest} (LDM attention_resolutions).");
        }
    }

    private ConvolutionalLayer<T> CreateInputConv() =>
        LazyConv2D(
            _inputChannels, _inputHeight, _inputHeight, _baseChannels,
            kernelSize: 3, stride: 1, padding: 1,
            activation: new IdentityActivation<T>());

    /// <summary>
    /// The time-embedding MLP, W2 SiLU(W1 e(t)) (LDM's time_embed = Sequential(linear, SiLU, linear), diffusers'
    /// TimestepEmbedding(act_fn="silu")): SiLU after the first projection and none after the second. Each res block
    /// applies its own SiLU before its time projection. Both projections used to end in ReLU, which zeroed every
    /// negative time channel.
    /// </summary>
    /// <remarks>
    /// The first projection reads the base-channel-wide sinusoid (<see cref="TimestepProjectionDim"/>) and widens it
    /// to 4 x base, as LDM's <c>linear(model_channels, time_embed_dim)</c> and diffusers' <c>linear_1</c>
    /// (320 -> 1280 for SD 1.5: 410,880 parameters). It used to read a 4 x base sinusoid.
    /// </remarks>
    private DenseLayer<T> CreateTimeEmbeddingProjection(bool first) =>
        first
            ? LazyDense(TimestepProjectionDim, _timeEmbeddingDim, new SiLUActivation<T>())
            : LazyDense(_timeEmbeddingDim, _timeEmbeddingDim, new IdentityActivation<T>());

    /// <inheritdoc />
    protected override int TimestepProjectionDim => _baseChannels;

    /// <summary>
    /// Creates industry-standard encoder blocks based on the Stable Diffusion U-Net.
    /// </summary>
    /// <remarks>
    /// The skips follow LDM's <c>input_blocks</c> (diffusers <c>down_block_res_samples</c>): the input convolution's
    /// output, every res block's output and every downsample's output each reach the decoder. A block with no layers
    /// passes its input through and records it as a skip, which is how the convolution and downsample outputs are
    /// recorded. Stable Diffusion's encoder therefore has 12 skips, as diffusers' ControlNet has 12 down residuals.
    /// </remarks>
    private void CreateDefaultEncoderBlocks(List<UNetBlock> target)
    {
        var inChannels = _baseChannels;
        int spatialSize = _inputHeight;
        target.Add(new UNetBlock { AttentionChannels = _baseChannels });
        for (int level = 0; level < _channelMultipliers.Length; level++)
        {
            var outChannels = _baseChannels * _channelMultipliers[level];
            var useAttention = AttendsAtLevel(level);

            for (int block = 0; block < _numResBlocks; block++)
            {
                target.Add(new UNetBlock
                {
                    ResBlock = CreateResBlock(inChannels, outChannels, spatialSize),
                    AttentionBlock = useAttention ? CreateAttentionBlock(outChannels, spatialSize, level) : null,
                    CrossAttentionBlock = useAttention ? CreateCrossAttentionBlock(outChannels, spatialSize) : null,
                    AttentionChannels = outChannels
                });
                inChannels = outChannels;
            }

            // Add downsampling except for last level
            if (level < _channelMultipliers.Length - 1)
            {
                target.Add(new UNetBlock
                {
                    Downsample = CreateDownsample(outChannels, spatialSize)
                });
                spatialSize = Math.Max(1, spatialSize / 2);
                target.Add(new UNetBlock { AttentionChannels = outChannels });
            }
        }
    }

    /// <summary>
    /// Creates industry-standard middle (bottleneck) blocks.
    /// </summary>
    private void CreateDefaultMiddleBlocks(List<UNetBlock> target, int channels)
    {
        // Spatial size at the bottleneck = _inputHeight / (2^(numDownsamples))
        int numDownsamples = _channelMultipliers.Length - 1;
        int bottleneckSpatial = Math.Max(1, _inputHeight >> numDownsamples);

        target.Add(new UNetBlock
        {
            ResBlock = CreateResBlock(channels, channels, bottleneckSpatial),
            AttentionBlock = CreateAttentionBlock(channels, bottleneckSpatial, _channelMultipliers.Length - 1),
            CrossAttentionBlock = CreateCrossAttentionBlock(channels, bottleneckSpatial),
            AttentionChannels = channels
        });
        target.Add(new UNetBlock
        {
            ResBlock = CreateResBlock(channels, channels, bottleneckSpatial)
        });
    }

    /// <summary>
    /// Creates industry-standard decoder blocks (reverse of encoder).
    /// </summary>
    /// <param name="ldmSkips">
    /// True for the default encoder's LDM skips: each level has <c>numResBlocks + 1</c> decoder res blocks, each
    /// concatenating the next skip from the end of the encoder's list (LDM <c>output_blocks</c> popping
    /// <c>input_block_chans</c>). False for an encoder built from architecture layers, whose skips are one per
    /// layer: <c>numResBlocks</c> decoder blocks per level, each taking a skip as wide as its output.
    /// </param>
    private void CreateDefaultDecoderBlocks(bool ldmSkips)
    {
        var inChannels = _baseChannels * _channelMultipliers[^1];
        int numDownsamples = _channelMultipliers.Length - 1;
        int spatialSize = Math.Max(1, _inputHeight >> numDownsamples);

        // LDM's input_block_chans: the stem, each res block, each downsample.
        var skipStack = new Stack<int>();
        if (ldmSkips)
        {
            skipStack.Push(_baseChannels);
            for (int level = 0; level < _channelMultipliers.Length; level++)
            {
                int width = _baseChannels * _channelMultipliers[level];
                for (int block = 0; block < _numResBlocks; block++) skipStack.Push(width);
                if (level < _channelMultipliers.Length - 1) skipStack.Push(width);
            }
        }

        int blocksPerLevel = ldmSkips ? _numResBlocks + 1 : _numResBlocks;
        for (int level = _channelMultipliers.Length - 1; level >= 0; level--)
        {
            var outChannels = _baseChannels * _channelMultipliers[level];
            var useAttention = AttendsAtLevel(level);

            for (int block = 0; block < blocksPerLevel; block++)
            {
                var skipChannels = ldmSkips ? skipStack.Pop() : outChannels;

                _decoderBlocks.Add(new UNetBlock
                {
                    ResBlock = CreateResBlock(inChannels + skipChannels, outChannels, spatialSize),
                    AttentionBlock = useAttention ? CreateAttentionBlock(outChannels, spatialSize, level) : null,
                    CrossAttentionBlock = useAttention ? CreateCrossAttentionBlock(outChannels, spatialSize) : null,
                    AttentionChannels = outChannels
                });
                inChannels = outChannels;
            }

            // Add upsampling except for first level
            if (level > 0)
            {
                _decoderBlocks.Add(new UNetBlock
                {
                    Upsample = CreateUpsample(outChannels, spatialSize)
                });
                spatialSize = Math.Min(_inputHeight, spatialSize * 2);
            }
        }
    }


    /// <inheritdoc />
    // #1650/#638 diffusion CUDA-graph capture (opt-in AIDOTNET_DIFFUSION_CUDA_GRAPH=1):
    // captures the eager ForwardUNet into a CUDA graph once (warmup) and replays it per
    // denoising step — collapsing the UNet's hundreds of kernel launches into one
    // cuGraphLaunch. Per-instance; lazily created on first GPU forward.
    private AiDotNet.Tensors.Engines.Gpu.ResidentInferenceGraph? _residentGraph;
    // Read live each call (expression-bodied property), NOT cached at type-load — mirrors
    // DiffusionModelBase.PredictorStreamCapture so a test/harness that sets AIDOTNET_DIFFUSION_CUDA_GRAPH
    // after startup isn't stuck with a stale mutual-exclusion decision. A per-call env read is negligible.
    private static bool DiffusionCudaGraphEnabled =>
        System.Environment.GetEnvironmentVariable("AIDOTNET_DIFFUSION_CUDA_GRAPH") == "1";

    /// <inheritdoc />
    public override Tensor<T> PredictNoise(Tensor<T> noisySample, int timestep, Tensor<T>? conditioning = null)
        => PredictNoiseCore(noisySample, timestep, conditioning, null);

    /// <summary>
    /// Predicts noise with an additional embedding added to the projected timestep embedding, as SDXL's
    /// <c>add_embedding</c> (and diffusers' <c>class_embedding</c>) does: <c>emb = time_mlp(t) + added</c>.
    /// </summary>
    /// <param name="noisySample">The noisy latent.</param>
    /// <param name="timestep">The timestep.</param>
    /// <param name="conditioning">Optional cross-attention conditioning.</param>
    /// <param name="addedTimeEmbedding">
    /// The embedding to add, with <see cref="TimeEmbeddingDim"/> values per batch item: [dim] or [1, dim] (shared by
    /// the whole batch) or [batch, dim] with the batch size of <paramref name="noisySample"/>.
    /// </param>
    /// <returns>The predicted noise.</returns>
    /// <remarks>Model-to-model plumbing for SDXL's add-embedding and MVDream's camera embedding.</remarks>
    internal Tensor<T> PredictNoiseWithAddedTimeEmbedding(
        Tensor<T> noisySample, int timestep, Tensor<T>? conditioning, Tensor<T> addedTimeEmbedding)
    {
        if (noisySample is null)
            throw new ArgumentNullException(nameof(noisySample));
        if (addedTimeEmbedding is null)
            throw new ArgumentNullException(nameof(addedTimeEmbedding));
        // An unbatched [channels, height, width] sample is one batch item.
        int batch = noisySample.Shape.Length >= 4 ? noisySample.Shape[0] : 1;
        ValidateAddedTimeEmbedding(addedTimeEmbedding, TimeEmbeddingDim, batch);
        return PredictNoiseCore(noisySample, timestep, conditioning, addedTimeEmbedding);
    }

    /// <summary>
    /// Predicts noise with ControlNet residuals added to the skip connections and the middle block (Zhang et al. 2023,
    /// section 3.3; diffusers' <c>down_block_additional_residuals</c> and <c>mid_block_additional_residual</c>).
    /// </summary>
    /// <param name="noisySample">The noisy latent.</param>
    /// <param name="timestep">The timestep.</param>
    /// <param name="conditioning">Optional cross-attention conditioning.</param>
    /// <param name="skipResiduals">
    /// One residual per skip connection, in encoder order, each the shape of the encoder output it is added to. The
    /// encoder itself runs on the unmodified features; only what the decoder receives through the skip changes.
    /// </param>
    /// <param name="middleResidual">The residual added to the middle block's output.</param>
    /// <returns>The predicted noise.</returns>
    internal Tensor<T> PredictNoiseWithControlResiduals(
        Tensor<T> noisySample, int timestep, Tensor<T>? conditioning,
        IReadOnlyList<Tensor<T>> skipResiduals, Tensor<T> middleResidual)
    {
        if (noisySample is null) throw new ArgumentNullException(nameof(noisySample));
        if (skipResiduals is null) throw new ArgumentNullException(nameof(skipResiduals));
        if (middleResidual is null) throw new ArgumentNullException(nameof(middleResidual));

        EnsureLayersInitialized();
        int skipCount = _encoderBlocks.Count(block => block.Downsample is null);
        if (skipResiduals.Count != skipCount)
            throw new ArgumentException(
                $"The U-Net has {skipCount} skip connections; got {skipResiduals.Count} residuals.", nameof(skipResiduals));

        return PredictNoiseWithControl(noisySample, timestep, conditioning, skipResiduals, middleResidual, null);
    }

    /// <summary>
    /// Predicts noise with <paramref name="inputFeatureTransform"/> applied to the features the input convolution
    /// produces, before the first encoder block: ControlNeXt (Peng et al. 2024) adds its control features there.
    /// </summary>
    /// <param name="noisySample">The noisy latent.</param>
    /// <param name="timestep">The timestep.</param>
    /// <param name="conditioning">Optional cross-attention conditioning.</param>
    /// <param name="inputFeatureTransform">
    /// Maps the input convolution's output [batch, base channels, height, width] to the features the encoder reads; it
    /// must keep the shape.
    /// </param>
    /// <returns>The predicted noise.</returns>
    internal Tensor<T> PredictNoiseWithInputFeatureTransform(
        Tensor<T> noisySample, int timestep, Tensor<T>? conditioning, Func<Tensor<T>, Tensor<T>> inputFeatureTransform)
    {
        if (noisySample is null) throw new ArgumentNullException(nameof(noisySample));
        if (inputFeatureTransform is null) throw new ArgumentNullException(nameof(inputFeatureTransform));
        EnsureLayersInitialized();
        return PredictNoiseWithControl(noisySample, timestep, conditioning, null, null, inputFeatureTransform);
    }

    /// <summary>
    /// The width of each skip connection in encoder order, and of the middle block's output: the shapes a control
    /// branch's residuals must have (channels; the resolution halves after each downsample).
    /// </summary>
    /// <returns>
    /// The encoder's blocks in order, each a skip connection (<c>Downsample</c> false, with its channels) or a
    /// downsample (<c>Downsample</c> true, with the channels it keeps), and the middle block's channels.
    /// </returns>
    internal (IReadOnlyList<(bool Downsample, int Channels)> Encoder, int MiddleChannels) ControlResidualLayout()
    {
        EnsureLayersInitialized();
        var layout = new List<(bool Downsample, int Channels)>(_encoderBlocks.Count);
        int channels = _baseChannels;
        foreach (var block in _encoderBlocks)
        {
            if (block.Downsample is null) channels = block.AttentionChannels;
            layout.Add((block.Downsample is not null, channels));
        }
        int middle = _middleBlocks.Count > 0 && _middleBlocks[0].AttentionChannels > 0
            ? _middleBlocks[0].AttentionChannels
            : _baseChannels * _channelMultipliers[^1];
        return (layout, middle);
    }

    private Tensor<T> PredictNoiseWithControl(
        Tensor<T> noisySample, int timestep, Tensor<T>? conditioning,
        IReadOnlyList<Tensor<T>>? skipResiduals, Tensor<T>? middleResidual,
        Func<Tensor<T>, Tensor<T>>? inputFeatureTransform)
    {
        using var streaming = LayerBase<T>.IsInferringShapes ? null : BeginWeightStreamingForward();
        if (!LayerBase<T>.IsInferringShapes)
            _preserveMaterializedParameters = true;
        _lastInput = noisySample;

        // The same inference handling as PredictNoise: eval mode unless a tape is recording, so a controlled
        // prediction runs every layer exactly as the uncontrolled one does.
        bool evalForInference = !LayerBase<T>.IsInferringShapes
            && !AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>();
        if (evalForInference) SetAllLayersTrainingMode(false);
        try
        {
            var timeEmbed = ProjectTimeEmbedding(GetTimestepEmbedding(timestep));
            var (output, skips) = ForwardUNetWithSkips(
                noisySample, timeEmbed, conditioning, skipResiduals, middleResidual, inputFeatureTransform);
            SaveForwardState(skips, timeEmbed);

            _lastOutput = output;
            return streaming is null ? output : streaming.Complete(output);
        }
        finally
        {
            if (evalForInference) SetAllLayersTrainingMode(true);
        }
    }

    /// <summary>
    /// Builds the layers of a ControlNet's trainable copy of this U-Net (Zhang et al. 2023, section 3.2): a new input
    /// convolution, time-embedding projection, encoder blocks and middle blocks with exactly this U-Net's topology.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// The U-Net's encoder or middle blocks do not have the layout its sizes describe (custom blocks or architecture
    /// layers), so there is no topology to copy.
    /// </exception>
    internal (ConvolutionalLayer<T> InputConv, DenseLayer<T> TimeMlp1, DenseLayer<T> TimeMlp2,
        List<UNetBlock> Encoder, List<UNetBlock> Middle) CreateEncoderCopy()
    {
        EnsureLayersInitialized();

        var encoder = new List<UNetBlock>();
        var middle = new List<UNetBlock>();
        CreateDefaultEncoderBlocks(encoder);
        CreateDefaultMiddleBlocks(middle, _baseChannels * _channelMultipliers[^1]);

        // The blocks are rebuilt from the sizes, so they must match the blocks this U-Net holds. A U-Net restored or
        // cloned from its standard blocks matches; one built from custom blocks or architecture layers does not.
        if (!SameLayout(encoder, _encoderBlocks) || !SameLayout(middle, _middleBlocks))
            throw new InvalidOperationException(
                "A ControlNet copies the U-Net's encoder, so it needs a U-Net whose encoder and middle blocks have the " +
                "standard layout of its sizes; this one was built from custom blocks or architecture layers.");
        return (CreateInputConv(), CreateTimeEmbeddingProjection(first: true), CreateTimeEmbeddingProjection(first: false), encoder, middle);
    }

    /// <summary>
    /// Pairs each layer of an encoder copy built by <see cref="CreateEncoderCopy"/> with the layer of this U-Net it
    /// copies: the input convolution, the time-embedding projection, then every encoder and middle block layer in order.
    /// A ControlNet initializes its trainable copy from these pairs (Zhang et al. 2023, section 3.2).
    /// </summary>
    /// <exception cref="InvalidOperationException">The copy does not have this U-Net's encoder layout.</exception>
    internal List<(ILayer<T> Source, ILayer<T> Copy)> PairEncoderCopyLayers(
        ConvolutionalLayer<T> inputConv, DenseLayer<T> timeMlp1, DenseLayer<T> timeMlp2,
        IReadOnlyList<UNetBlock> encoder, IReadOnlyList<UNetBlock> middle)
    {
        if (inputConv is null) throw new ArgumentNullException(nameof(inputConv));
        if (timeMlp1 is null) throw new ArgumentNullException(nameof(timeMlp1));
        if (timeMlp2 is null) throw new ArgumentNullException(nameof(timeMlp2));
        if (encoder is null) throw new ArgumentNullException(nameof(encoder));
        if (middle is null) throw new ArgumentNullException(nameof(middle));

        EnsureLayersInitialized();
        if (!SameLayout(encoder, _encoderBlocks) || !SameLayout(middle, _middleBlocks))
            throw new InvalidOperationException("The encoder copy does not have this U-Net's encoder layout.");

        var pairs = new List<(ILayer<T> Source, ILayer<T> Copy)>
        {
            (_inputConv, inputConv),
            (_timeEmbedMlp1, timeMlp1),
            (_timeEmbedMlp2, timeMlp2),
        };
        AddBlockPairs(pairs, _encoderBlocks, encoder);
        AddBlockPairs(pairs, _middleBlocks, middle);
        return pairs;
    }

    private static void AddBlockPairs(
        List<(ILayer<T> Source, ILayer<T> Copy)> pairs, IReadOnlyList<UNetBlock> held, IReadOnlyList<UNetBlock> copy)
    {
        for (int i = 0; i < held.Count; i++)
        {
            using var source = EnumerateBlockLayers(held[i]).GetEnumerator();
            using var target = EnumerateBlockLayers(copy[i]).GetEnumerator();
            while (source.MoveNext() && target.MoveNext())
            {
                if (source.Current is null || target.Current is null) continue;
                pairs.Add((source.Current, target.Current));
            }
        }
    }

    /// <summary>
    /// Runs a ControlNet's encoder copy (built by <see cref="CreateEncoderCopy"/>) with this U-Net's block semantics,
    /// adding <paramref name="inputAddition"/> (the encoded control image) after the input convolution and
    /// <paramref name="addedTimeEmbedding"/>, when given, to the copy's projected time embedding.
    /// </summary>
    /// <returns>The skip features in encoder order, and the middle block's output.</returns>
    internal (List<Tensor<T>> Skips, Tensor<T> Middle) ForwardEncoderCopy(
        ConvolutionalLayer<T> inputConv, DenseLayer<T> timeMlp1, DenseLayer<T> timeMlp2,
        IReadOnlyList<UNetBlock> encoder, IReadOnlyList<UNetBlock> middle,
        Tensor<T> noisySample, int timestep, Tensor<T>? conditioning, Tensor<T> inputAddition,
        Tensor<T>? addedTimeEmbedding = null)
    {
        if (inputConv is null) throw new ArgumentNullException(nameof(inputConv));
        if (timeMlp1 is null) throw new ArgumentNullException(nameof(timeMlp1));
        if (timeMlp2 is null) throw new ArgumentNullException(nameof(timeMlp2));
        if (encoder is null) throw new ArgumentNullException(nameof(encoder));
        if (middle is null) throw new ArgumentNullException(nameof(middle));
        if (noisySample is null) throw new ArgumentNullException(nameof(noisySample));
        if (inputAddition is null) throw new ArgumentNullException(nameof(inputAddition));

        // The copy's layers are put in eval mode by the ControlNet that owns them; the U-Net's own time embedding is
        // not used here.
        var timeEmbed = timeMlp2.Forward(timeMlp1.Forward(GetTimestepEmbedding(timestep)));
        if (addedTimeEmbedding is not null)
        {
            // ControlNet-Union adds its control-type embedding to the copy's time embedding (emb = emb + control_emb).
            int batch = noisySample.Shape.Length >= 4 ? noisySample.Shape[0] : 1;
            ValidateAddedTimeEmbedding(addedTimeEmbedding, TimeEmbeddingDim, batch);
            timeEmbed = AddToTimeEmbedding(timeEmbed, addedTimeEmbedding);
        }
        var x = AddResidual(inputConv.Forward(noisySample), inputAddition, "encoded control image");

        var skips = new List<Tensor<T>>();
        foreach (var block in encoder)
        {
            if (block.Downsample != null)
            {
                x = block.Downsample.Forward(x);
                continue;
            }

            x = ApplyResBlock(block.ResBlock, x, timeEmbed);
            if (block.AttentionBlock != null) x = ApplyAttention(block.AttentionBlock, x, conditioning);
            if (block.CrossAttentionBlock != null && conditioning != null)
                x = ApplyCrossAttention(block.CrossAttentionBlock, x, conditioning);
            skips.Add(x);
        }

        foreach (var block in middle)
        {
            x = ApplyResBlock(block.ResBlock, x, timeEmbed);
            if (block.AttentionBlock != null) x = ApplyAttention(block.AttentionBlock, x, conditioning);
            if (block.CrossAttentionBlock != null && conditioning != null)
                x = ApplyCrossAttention(block.CrossAttentionBlock, x, conditioning);
        }

        return (skips, x);
    }

    /// <summary>
    /// Whether two block lists have the same layout: the same kinds of layer in the same places, the same widths and
    /// residual blocks of the same size.
    /// </summary>
    private static bool SameLayout(IReadOnlyList<UNetBlock> built, IReadOnlyList<UNetBlock> held)
    {
        if (built.Count != held.Count) return false;
        for (int i = 0; i < built.Count; i++)
        {
            var a = built[i];
            var b = held[i];
            if ((a.Downsample is null) != (b.Downsample is null)
                || (a.ResBlock is null) != (b.ResBlock is null)
                || (a.AttentionBlock is null) != (b.AttentionBlock is null)
                || (a.CrossAttentionBlock is null) != (b.CrossAttentionBlock is null)
                || a.AttentionChannels != b.AttentionChannels
                || a.ResBlock?.ParameterCount != b.ResBlock?.ParameterCount)
                return false;
        }
        return true;
    }

    /// <summary>Adds a residual of exactly the feature's shape; anything else is a wiring error, not a broadcast.</summary>
    private Tensor<T> AddResidual(Tensor<T> features, Tensor<T> residual, string what)
    {
        if (!features.Shape.ToArray().SequenceEqual(residual.Shape.ToArray()))
            throw new ArgumentException(
                $"The {what} must be [{string.Join(", ", features.Shape)}]; got [{string.Join(", ", residual.Shape)}].");
        return Engine.TensorAdd(features, residual);
    }

    /// <summary>
    /// Rejects an added time embedding that is not [dim], [1, dim] or [batch, dim]: an equal element count alone
    /// would let [2, dim / 2] collapse into one shared row, or [3, dim] pass for a batch of two.
    /// </summary>
    internal static void ValidateAddedTimeEmbedding(Tensor<T> added, int dim, int batch)
    {
        var shape = added.Shape;
        bool valid = (shape.Length == 1 && shape[0] == dim)
            || (shape.Length == 2 && shape[1] == dim && (shape[0] == 1 || shape[0] == batch));
        if (!valid)
            throw new ArgumentException(
                $"The added time embedding must be [{dim}], [1, {dim}] or [{batch}, {dim}]; " +
                $"got [{string.Join(", ", shape)}].", nameof(added));
    }

    /// <summary>
    /// Adds <paramref name="added"/> ([dim], [1, dim] or [batch, dim], validated by the caller) to the projected
    /// time embedding.
    /// </summary>
    private Tensor<T> AddToTimeEmbedding(Tensor<T> timeEmbed, Tensor<T> added)
    {
        int dim = timeEmbed.Length;
        if (added.Length == dim)
            return Engine.TensorAdd(timeEmbed, added.Reshape(timeEmbed._shape));
        var batched = new[] { added.Length / dim, dim };
        return Engine.TensorAdd(Engine.TensorBroadcastTo(timeEmbed.Reshape(new[] { 1, dim }), batched), added.Reshape(batched));
    }

    private Tensor<T> PredictNoiseCore(Tensor<T> noisySample, int timestep, Tensor<T>? conditioning, Tensor<T>? addedTimeEmbedding)
    {
        EnsureLayersInitialized();
        using var streaming = LayerBase<T>.IsInferringShapes ? null : BeginWeightStreamingForward();
        if (!LayerBase<T>.IsInferringShapes)
            _preserveMaterializedParameters = true;
        _lastInput = noisySample;

        // #638/#1650: genuine inference runs in eval mode so every Conv / Dense layer takes
        // its zero-allocation, GPU-resident inference fast path (Conv2DInto + in-place bias,
        // resident FusedLinear) instead of the allocating tape/training Forward branch
        // (Conv2D + host TensorAdd, which de-residents the buffer). That residency
        // is what lets the resident inference graph capture the whole UNet forward as one
        // CUDA graph. This UNet contains no Dropout / eval-dependent layers, so eval is
        // numerically identical to training mode here. Skipped when a gradient tape is
        // active (training-time sampling) so eager backward state is retained. Restored in
        // the finally so the model's steady-state (training) is preserved for the next step.
        bool evalForInference = !LayerBase<T>.IsInferringShapes
            && !AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>();
        if (evalForInference) SetAllLayersTrainingMode(false);
        try
        {

        // Compute timestep embedding (already cached per-timestep in the base class).
        var timeEmbed = GetTimestepEmbedding(timestep);
        timeEmbed = ProjectTimeEmbedding(timeEmbed);
        if (addedTimeEmbedding is not null)
            timeEmbed = AddToTimeEmbedding(timeEmbed, addedTimeEmbedding);

        Tensor<T> output;
        // #1650/#638 speedup: when enabled and the active engine is a capture-capable CUDA
        // DirectGpuTensorEngine, run the forward through the resident inference graph — it runs
        // ForwardUNet on its own STABLE input copies (capture-address-stable across steps), captures
        // the kernel stream once, then replays via cuGraphLaunch. Any non-capturable op disables it
        // and falls back to eager, so correctness is never affected.
        var captureEngine = DiffusionCudaGraphEnabled
            ? AiDotNet.Tensors.Engines.AiDotNetEngine.Current as AiDotNet.Tensors.Engines.DirectGpuTensorEngine
            : null;
        if (captureEngine is not null && captureEngine.SupportsInferenceGraphCapture)
        {
            _residentGraph ??= new AiDotNet.Tensors.Engines.Gpu.ResidentInferenceGraph(captureEngine);
            var capInputs = conditioning is not null
                ? new[] { noisySample, timeEmbed, conditioning }
                : new[] { noisySample, timeEmbed };
            output = _residentGraph.Forward(capInputs, fwd =>
                ForwardUNet(fwd[0], fwd[1], conditioning is not null ? fwd[2] : null));
        }
        else
        {
            // Compiled fast path — only when TensorCodecOptions.EnableCompilation is on.
            // First call traces the eager ForwardUNet and compiles the plan; subsequent
            // calls at the same shape replay the compiled plan.
            output = PredictCompiledForward(noisySample, timeEmbed, conditioning);
        }

        _lastOutput = output;
        return streaming is null ? output : streaming.Complete(output);

        }
        finally
        {
            if (evalForInference) SetAllLayersTrainingMode(true);
        }
    }

    /// <summary>
    /// Releases the lazily-created resident GPU execution graph (which holds device allocations / capture
    /// buffers) before delegating to the base cleanup. The base only disposes <see cref="ILayer{T}"/>
    /// members, so without this the graph's GPU resources would leak until finalization (or indefinitely
    /// for a long-lived predictor). Null-out makes a second Dispose a no-op.
    /// </summary>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _residentGraph?.Dispose();
            _residentGraph = null;
        }
        base.Dispose(disposing);
    }

    /// <summary>
    /// Sets the training/eval mode on every layer in the UNet (input/output convs, time
    /// MLPs, and every encoder/middle/decoder block sublayer). NoisePredictorBase is not a
    /// LayerBase, so there is no inherited recursive SetTrainingMode — this walks the same
    /// layer set used for parameter collection. Composite blocks (ResBlock / Attention)
    /// override SetTrainingMode to forward the flag to their own private sublayers.
    /// </summary>
    private void SetAllLayersTrainingMode(bool isTraining)
    {
        foreach (var layer in EnumerateAllLayers())
            layer?.SetTrainingMode(isTraining);
    }

    /// <summary>
    /// Replaces every self- and cross-attention block with the result of <paramref name="decorator"/>,
    /// so an adapter (LoRA and friends) can be injected without this class knowing about it.
    /// </summary>
    /// <param name="decorator">
    /// Receives each attention block and a flag that is <c>true</c> for cross-attention, and returns
    /// the layer to use in its place. Returning the block unchanged is allowed and is a no-op.
    /// </param>
    /// <returns>The number of blocks replaced.</returns>
    /// <remarks>
    /// <para>
    /// This exists so parameter-efficient fine-tuning methods that target attention — T-LoRA
    /// (arXiv:2507.05964) is the first caller — do not have to modify
    /// <see cref="AiDotNet.Diffusion.Attention.DiffusionAttention{T}"/>, <c>MultiHeadAttentionLayer</c>
    /// or <c>FlashAttentionLayer</c>, all of which are shared by every other diffusion model in the
    /// library. Putting one model's mechanism in those would place it on everyone's hot path.
    /// </para>
    /// <para>
    /// Replacements land in the same block slots, so <c>EnumerateAllLayers</c> continues to see them
    /// in the same order and the index-identical <c>GetParameters</c>/<c>SetParameters</c> contract
    /// still holds — provided the decorator's own parameter vector concatenates the wrapped block's
    /// parameters ahead of its own, which is the contract a decorator must honour.
    /// </para>
    /// <para>
    /// Call this BEFORE any forward pass. It changes the network's shape-resolved graph, so a plan
    /// compiled by <see cref="CompileForward"/> beforehand would replay the undecorated network.
    /// </para>
    /// </remarks>
    public int DecorateAttentionBlocks(Func<ILayer<T>, int, bool, ILayer<T>> decorator)
    {
        if (decorator is null) throw new ArgumentNullException(nameof(decorator));

        // The block lists are built LAZILY. Without this the encoder/middle/decoder lists are still
        // empty when a model decorates from its own constructor, so nothing gets wrapped and the model
        // ends up undecorated while a clone — built from a predictor whose layers were realized by an
        // earlier forward pass — gets wrapped for real. That asymmetry is invisible until parameter
        // chunks are exchanged between the two, where it surfaced as "chunk length 16448 does not match
        // layer parameter length 24704" with the difference being exactly one adapter.
        EnsureLayersInitialized();

        int replaced = 0;
        foreach (var block in _encoderBlocks.Concat(_middleBlocks).Concat(_decoderBlocks))
        {
            // AttentionChannels is the width recorded when the block was BUILT. It is handed to the
            // decorator so an adapter never has to infer it from GetOutputShape(), which answers
            // differently before and after lazy shape resolution and so would decorate a different
            // set of blocks in a fresh predictor than in one cloned from a resolved one.
            int channels = block.AttentionChannels;

            if (block.AttentionBlock is not null)
            {
                block.AttentionBlock = decorator(block.AttentionBlock, channels, false)
                    ?? throw new InvalidOperationException(
                        "The attention-block decorator returned null; return the original block to skip it.");
                replaced++;
            }

            if (block.CrossAttentionBlock is not null)
            {
                block.CrossAttentionBlock = decorator(block.CrossAttentionBlock, channels, true)
                    ?? throw new InvalidOperationException(
                        "The cross-attention-block decorator returned null; return the original block to skip it.");
                replaced++;
            }
        }

        return replaced;
    }

    /// <summary>
    /// Eagerly compiles the UNet forward pass for the given sample input shape,
    /// storing the plan in the per-instance cache. Addresses the
    /// "UNetNoisePredictor compiled forward" checklist item on
    /// github.com/ooples/AiDotNet#1015.
    /// </summary>
    /// <param name="sampleNoisy">Representative noisy-sample tensor whose shape keys the plan.</param>
    /// <param name="sampleTimestep">Timestep used for tracing. Any valid integer works — the plan's replay uses whichever timestep <see cref="PredictNoise"/> is called with.</param>
    /// <param name="conditioning">Optional conditioning tensor of the shape production will use.</param>
    /// <returns><c>true</c> when a compiled plan is cached; <c>false</c> when compilation is disabled or tracing throws.</returns>
    /// <remarks>
    /// Call this at startup with a representative input shape to avoid the
    /// one-time trace+compile cost hitting the first real inference. Multiple
    /// calls with different shapes pre-warm multiple plans in the same cache.
    /// </remarks>
    public bool CompileForward(Tensor<T> sampleNoisy, int sampleTimestep = 0, Tensor<T>? conditioning = null)
    {
        if (sampleNoisy is null)
            throw new ArgumentNullException(nameof(sampleNoisy));
        if (!AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current.EnableCompilation)
            return false;

        try
        {
            EnsureLayersInitialized();
            var timeEmbed = GetTimestepEmbedding(sampleTimestep);
            timeEmbed = ProjectTimeEmbedding(timeEmbed);

            // Warm the SAME multi-input compiled path PredictNoise replays: one gated
            // forward at the representative shapes traces + compiles the plan and records
            // the verify-then-trust verdict, so the first real inference skips the trace
            // cost. Conditioning is declared as an input only when present, matching the
            // production call's leaf set (#1620 / AiDotNet.Tensors#616 multi-input compile).
            var inputs = conditioning is not null
                ? new[] { sampleNoisy, timeEmbed, conditioning }
                : new[] { sampleNoisy, timeEmbed };
            _ = PredictCompiledMulti(inputs, () => ForwardUNet(sampleNoisy, timeEmbed, conditioning));
            return true;
        }
        catch (Exception ex) when (
            ex is not OutOfMemoryException &&
            ex is not StackOverflowException &&
            ex is not AccessViolationException)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"UNetNoisePredictor.CompileForward failed for shape [{string.Join(",", sampleNoisy._shape)}]: " +
                $"{ex.GetType().Name}: {ex.Message}");
            return false;
        }
    }

    /// <summary>
    /// Internal: dispatches to the compiled plan when available + enabled,
    /// falling back to eager <see cref="ForwardUNet"/> otherwise. Mirrors
    /// <see cref="AiDotNet.NeuralNetworks.NeuralNetworkBase{T}.PredictCompiled"/>.
    /// </summary>
    private Tensor<T> PredictCompiledForward(Tensor<T> noisySample, Tensor<T> timeEmbed, Tensor<T>? conditioning)
    {
        // Multi-input compiled replay: mark the noisy sample, the per-step timestep
        // embedding, and optional conditioning as mutable input slots the plan re-binds
        // every step (AiDotNet.Tensors#616), so the changing timestep is never baked as a
        // constant. The single-input path re-bound only the noisy sample and baked the rest,
        // which replayed step 0's timeEmbed for the whole denoising loop (silent corruption —
        // #1620). The expensive ForwardUNet is compiled once; the verify-then-trust gate
        // adopts the plan for a shape only after it matches eager, so output is numerically
        // identical to eager (rejected shapes stay eager).
        var inputs = conditioning is not null
            ? new[] { noisySample, timeEmbed, conditioning }
            : new[] { noisySample, timeEmbed };
        return PredictCompiledMulti(inputs, () => ForwardUNet(noisySample, timeEmbed, conditioning));
    }

    /// <inheritdoc />
    public override bool SupportsBatchedTimeEmbedding => true;

    /// <inheritdoc />
    public override Tensor<T> PredictNoiseWithEmbedding(Tensor<T> noisySample, Tensor<T> timeEmbedding, Tensor<T>? conditioning = null)
    {
        EnsureLayersInitialized();
        using var streaming = LayerBase<T>.IsInferringShapes ? null : BeginWeightStreamingForward();
        if (!LayerBase<T>.IsInferringShapes)
            _preserveMaterializedParameters = true;
        _lastInput = noisySample;

        // Project time embedding
        var timeEmbed = ProjectTimeEmbedding(timeEmbedding);

        // Forward pass — saves skip connections for backward
        var (output, skips) = ForwardUNetWithSkips(noisySample, timeEmbed, conditioning);
        SaveForwardState(skips, timeEmbed);

        _lastOutput = output;
        return streaming is null ? output : streaming.Complete(output);
    }

    /// <summary>SiLU(GroupNorm(h)): the normalization and activation ahead of the output convolution.</summary>
    private Tensor<T> ApplyOutputNorm(Tensor<T> x) =>
        _outputNorm is null ? x : Engine.Swish(_outputNorm.Forward(x));

    /// <summary>
    /// Projects the sinusoidal timestep embedding through the MLP.
    /// </summary>
    private Tensor<T> ProjectTimeEmbedding(Tensor<T> timeEmbed)
    {
        if (_timeEmbedMlp1 == null || _timeEmbedMlp2 == null)
        {
            throw new InvalidOperationException("Time embedding layers not initialized.");
        }

        var x = _timeEmbedMlp1.Forward(timeEmbed);
        x = _timeEmbedMlp2.Forward(x);
        return x;
    }

    /// <summary>
    /// Performs the forward pass through the U-Net architecture.
    /// </summary>
    /// <summary>
    /// Forward pass returning skip connections for backward pass gradient routing.
    /// </summary>
    private (Tensor<T> output, List<Tensor<T>> skips) ForwardUNetWithSkips(
        Tensor<T> x, Tensor<T> timeEmbed, Tensor<T>? conditioning,
        IReadOnlyList<Tensor<T>>? skipResiduals = null, Tensor<T>? middleResidual = null,
        Func<Tensor<T>, Tensor<T>>? inputFeatureTransform = null)
    {
        if (_inputConv == null || _outputConv == null)
            throw new InvalidOperationException("Convolutional layers not initialized.");

        x = _inputConv.Forward(x);
        if (inputFeatureTransform is not null)
        {
            var transformed = inputFeatureTransform(x);
            if (!transformed.Shape.ToArray().SequenceEqual(x.Shape.ToArray()))
                throw new InvalidOperationException(
                    $"The input-feature transform must keep the shape [{string.Join(", ", x.Shape)}]; got " +
                    $"[{string.Join(", ", transformed.Shape)}].");
            x = transformed;
        }
        var skips = new List<Tensor<T>>(_encoderBlocks.Count);

        for (int i = 0; i < _encoderBlocks.Count; i++)
        {
            var block = _encoderBlocks[i];
            if (block.Downsample != null)
            {
                x = block.Downsample.Forward(x);
            }
            else
            {
                x = ApplyResBlock(block.ResBlock, x, timeEmbed);
                if (block.AttentionBlock != null) x = ApplyAttention(block.AttentionBlock, x, conditioning);
                if (block.CrossAttentionBlock != null && conditioning != null)
                    x = ApplyCrossAttention(block.CrossAttentionBlock, x, conditioning);
                // A ControlNet residual reaches the decoder through the skip; the encoder continues unchanged.
                skips.Add(skipResiduals is null
                    ? x
                    : AddResidual(x, skipResiduals[skips.Count], $"residual for skip connection {skips.Count}"));
            }
        }

        for (int i = 0; i < _middleBlocks.Count; i++)
        {
            var block = _middleBlocks[i];
            x = ApplyResBlock(block.ResBlock, x, timeEmbed);
            if (block.AttentionBlock != null) x = ApplyAttention(block.AttentionBlock, x, conditioning);
            if (block.CrossAttentionBlock != null && conditioning != null)
                x = ApplyCrossAttention(block.CrossAttentionBlock, x, conditioning);
        }

        if (middleResidual is not null)
            x = AddResidual(x, middleResidual, "middle-block residual");

        var skipIdx = skips.Count - 1;
        for (int i = 0; i < _decoderBlocks.Count; i++)
        {
            var block = _decoderBlocks[i];
            if (block.Upsample != null)
            {
                x = block.Upsample.Forward(x);
            }
            else
            {
                if (skipIdx >= 0)
                {
                    x = ConcatenateChannels(x, skips[skipIdx]);
                    skipIdx--;
                }
                x = ApplyResBlock(block.ResBlock, x, timeEmbed);
                if (block.AttentionBlock != null) x = ApplyAttention(block.AttentionBlock, x, conditioning);
                if (block.CrossAttentionBlock != null && conditioning != null)
                    x = ApplyCrossAttention(block.CrossAttentionBlock, x, conditioning);
            }
        }

        x = _outputConv.Forward(ApplyOutputNorm(x));
        return (x, skips);
    }

    /// <summary>
    /// Optional sub-phase profiling hook. When non-null, <see cref="ForwardUNet"/>
    /// emits one entry per encoder/middle/decoder block + the input/output convs
    /// containing the section name and elapsed milliseconds. No-op (and zero
    /// alloc) when null — production callers don't pay the cost. Used by
    /// <c>tools/ConsistencyModelPerfDiag</c> to break down the ~14.95 s/step
    /// UNet forward cost surfaced in #1305.
    /// </summary>
    // Internal diagnostics plumbing — external consumers must NOT bind to it
    // (per the facade contract: users only touch AiModelBuilder / AiModelResult).
    // ConsistencyModelPerfDiag reads this via the InternalsVisibleTo grant on
    // src/AiDotNet.csproj for that assembly.
    internal static System.Collections.Concurrent.ConcurrentQueue<(string section, double ms)>? ForwardProfilingSink = null;

    /// <summary>
    /// Forward pass for inference (no skip storage needed).
    /// </summary>
    private Tensor<T> ForwardUNet(Tensor<T> x, Tensor<T> timeEmbed, Tensor<T>? conditioning)
    {
        if (_inputConv == null || _outputConv == null)
        {
            throw new InvalidOperationException("Convolutional layers not initialized.");
        }

        var sink = ForwardProfilingSink;
        var sw = sink is null ? null : System.Diagnostics.Stopwatch.StartNew();
        // When profiling GPU compute (not host enqueue), block on the stream before each stamp so the elapsed
        // captures that section's actual GPU time (AIDOTNET_PROFILE_SYNC=1). Off by default — adds a sync/section.
        var syncEngine = sink is not null
            && System.Environment.GetEnvironmentVariable("AIDOTNET_PROFILE_SYNC") == "1"
            ? Engine as AiDotNet.Tensors.Engines.DirectGpuTensorEngine : null;
        void Tick(string section)
        {
            if (sw is null || sink is null) return;
            syncEngine?.SynchronizeStream();
            sw.Stop();
            sink.Enqueue((section, sw.Elapsed.TotalMilliseconds));
            sw.Restart();
        }

        // Input convolution
        x = _inputConv.Forward(x);
        Tick("input_conv");

        // Store skip connections — pre-allocate capacity to avoid List resizing
        var skips = new List<Tensor<T>>(_encoderBlocks.Count);

        // Encoder
        for (int i = 0; i < _encoderBlocks.Count; i++)
        {
            var block = _encoderBlocks[i];
            if (block.Downsample != null)
            {
                x = block.Downsample.Forward(x);
                Tick($"enc[{i}].downsample");
            }
            else
            {
                x = ApplyResBlock(block.ResBlock, x, timeEmbed);
                Tick($"enc[{i}].resblock");
                if (block.AttentionBlock != null)
                {
                    x = ApplyAttention(block.AttentionBlock, x, conditioning);
                    Tick($"enc[{i}].attn");
                }
                if (block.CrossAttentionBlock != null && conditioning != null)
                {
                    x = ApplyCrossAttention(block.CrossAttentionBlock, x, conditioning);
                    Tick($"enc[{i}].xattn");
                }
                skips.Add(x);
            }
        }

        // Middle
        for (int i = 0; i < _middleBlocks.Count; i++)
        {
            var block = _middleBlocks[i];
            x = ApplyResBlock(block.ResBlock, x, timeEmbed);
            Tick($"mid[{i}].resblock");
            if (block.AttentionBlock != null)
            {
                x = ApplyAttention(block.AttentionBlock, x, conditioning);
                Tick($"mid[{i}].attn");
            }
            if (block.CrossAttentionBlock != null && conditioning != null)
            {
                x = ApplyCrossAttention(block.CrossAttentionBlock, x, conditioning);
                Tick($"mid[{i}].xattn");
            }
        }

        // Decoder
        var skipIdx = skips.Count - 1;
        for (int i = 0; i < _decoderBlocks.Count; i++)
        {
            var block = _decoderBlocks[i];
            if (block.Upsample != null)
            {
                x = block.Upsample.Forward(x);
                Tick($"dec[{i}].upsample");
            }
            else
            {
                // Concatenate skip connection
                if (skipIdx >= 0)
                {
                    x = ConcatenateChannels(x, skips[skipIdx]);
                    Tick($"dec[{i}].concat");
                    skipIdx--;
                }

                x = ApplyResBlock(block.ResBlock, x, timeEmbed);
                Tick($"dec[{i}].resblock");
                if (block.AttentionBlock != null)
                {
                    x = ApplyAttention(block.AttentionBlock, x, conditioning);
                    Tick($"dec[{i}].attn");
                }
                if (block.CrossAttentionBlock != null && conditioning != null)
                {
                    x = ApplyCrossAttention(block.CrossAttentionBlock, x, conditioning);
                    Tick($"dec[{i}].xattn");
                }
            }
        }

        // Output GroupNorm + SiLU, then the output convolution
        x = _outputConv.Forward(ApplyOutputNorm(x));
        Tick("output_conv");

        return x;
    }

    /// <summary>
    /// Applies a residual block with time embedding conditioning.
    /// </summary>
    private Tensor<T> ApplyResBlock(ILayer<T>? resBlock, Tensor<T> x, Tensor<T> timeEmbed)
    {
        if (resBlock == null) return x;

        // Use time-conditioned forward if the block supports it (DiffusionResBlock)
        if (resBlock is DiffusionResBlock<T> diffResBlock)
        {
            return diffResBlock.Forward(x, timeEmbed);
        }

        return resBlock.Forward(x);
    }

    /// <summary>
    /// Applies cross-attention between the sample and conditioning.
    /// </summary>
    /// <param name="crossAttn">The cross-attention layer.</param>
    /// <param name="x">Spatial features [batch, channels, height, width].</param>
    /// <param name="conditioning">Text embeddings [batch, seq_len, context_dim].</param>
    /// <returns>Attended spatial features with same shape as x.</returns>
    private Tensor<T> ApplyCrossAttention(ILayer<T>? crossAttn, Tensor<T> x, Tensor<T> conditioning)
    {
        if (crossAttn == null) return x;

        // CrossAttentionLayer handles:
        // - Query: spatial features from x (reshaped internally)
        // - Key/Value: text embeddings from conditioning
        // - Output: attended features with same shape as x

        // A decorated block must be unwrapped FIRST, so the inner block still gets the conditioning
        // through its own dispatch below. Without this a wrapper matches none of the type tests and
        // falls through to the single-argument Forward, which drops the conditioning silently: the
        // model keeps running, computing cross-attention with no text embedding at all. Recursive, so
        // stacked decorators all get their turn.
        if (crossAttn is IAttentionBlockDecorator<T> decorator)
        {
            return decorator.PostProcess(ApplyCrossAttention(decorator.Inner, x, conditioning));
        }

        // DiffusionCrossAttention uses ForwardWithContext for conditioning
        if (crossAttn is DiffusionCrossAttention<T> diffusionCrossAttn)
        {
            return diffusionCrossAttn.ForwardWithContext(x, conditioning);
        }

        // CrossAttentionLayer has Forward(input, context) overload
        if (crossAttn is CrossAttentionLayer<T> crossAttnLayer)
        {
            return crossAttnLayer.Forward(x, conditioning);
        }

        // Fallback for other layers
        return crossAttn.Forward(x);
    }

    // Pooled output buffers for the channel-concat skip merges. Each
    // entry corresponds to one decoder skip-merge position; sized to the
    // (B, Ca + Cb, H, W) shape and reused across Predict calls. SD UNet
    // has up to 11 decoder positions, the largest of which is [1, 1920,
    // 32, 32] = ~60 MB — without pooling that's a fresh allocation every
    // step. Eval-mode (no tape) routes through the manual concat-into,
    // tape-mode keeps the allocating Engine.TensorConcatenate so the
    // backward op can recover the gradient split.
    // Pool key is a (batch, totalC, h, w) tuple — using a tuple instead of a
    // packed int avoids the silent-collision bug the prior 32-bit packing
    // had at higher resolutions: spatial = H*W can exceed 65 535 once
    // H ≥ 256, so two distinct shapes (e.g. [1, 320, 256, 256] vs
    // [1, 320, 1, 65 536]) would have hashed to the same key and the
    // pool would have served back a wrong-shape buffer.
    private readonly System.Collections.Generic.Dictionary<(int batch, int totalC, int h, int w), Tensor<T>> _concatPool = new();

    /// <summary>
    /// Maximum number of distinct concat-shape entries to retain. A typical
    /// SD UNet decoder has 4 levels × 1–2 skip merges per level = ~8 distinct
    /// shapes during a single inference run. Cap at 16 so a model that sees
    /// a few different input resolutions across inference calls (training,
    /// var-res evaluation) doesn't unboundedly grow memory by retaining
    /// every shape it ever saw.
    /// </summary>
    private const int MaxConcatPoolEntries = 16;

    /// <summary>
    /// Trims an upsampled decoder feature map to the spatial size of the skip connection it is
    /// about to be concatenated with.
    /// </summary>
    /// <remarks>
    /// The encoder's stride-2, kernel-3, padding-1 convolution rounds UP (H becomes ceil(H/2))
    /// while the decoder's stride-2, kernel-4, padding-1 transposed convolution always doubles
    /// (H becomes 2H), so the two paths agree only while every level's resolution stays even. A
    /// 4x4 latent under Stable Diffusion's four-level geometry collapses 4 -> 2 -> 1 -> 1: the
    /// third downsample cannot halve 1, but the matching upsample still doubles it, and the merge
    /// arrives with 2 rows against the skip's 1. Diffusers resolves the same asymmetry by forcing
    /// the upsampler's output size to the stored skip's (UNet2DConditionModel passes
    /// down_block_res_samples[-1].shape[2:] as upsample_size), and the original U-Net
    /// (Ronneberger et al. 2015) cropped for the same reason. The deconvolution used here takes no
    /// output-size argument, so the equivalent is to crop the doubled map back down - at most one
    /// row and one column, because 2*ceil(H/2) - H is 0 or 1.
    /// A map SMALLER than its skip is left alone: that cannot arise from this geometry, and
    /// concatenation then reports the real mismatch instead of a padded-over one.
    /// </remarks>
    private Tensor<T> AlignSpatialToSkip(Tensor<T> upsampled, Tensor<T> skip)
    {
        if (upsampled.Rank != 4 || skip.Rank != 4)
        {
            return upsampled;
        }

        int targetHeight = skip._shape[2];
        int targetWidth = skip._shape[3];
        if (upsampled._shape[2] < targetHeight || upsampled._shape[3] < targetWidth)
        {
            return upsampled;
        }
        if (upsampled._shape[2] == targetHeight && upsampled._shape[3] == targetWidth)
        {
            return upsampled;
        }

        return Engine.TensorSlice(
            upsampled,
            new[] { 0, 0, 0, 0 },
            new[] { upsampled._shape[0], upsampled._shape[1], targetHeight, targetWidth });
    }

    /// <summary>
    /// Concatenates two tensors along the channel dimension, cropping the first to the second's
    /// spatial size first so a decoder feature map always merges cleanly with its skip.
    /// </summary>
    /// <remarks>
    /// Eval-mode uses a pooled manual-copy buffer keyed by exact shape so repeated decoder
    /// skip-merges at the same shape don't allocate. Under a live gradient tape the engine op is
    /// used instead, because the pooled buffer would not be recorded.
    /// </remarks>
    private Tensor<T> ConcatenateChannels(Tensor<T> a, Tensor<T> b)
    {
        // Skip merges are the only caller, so the crop belongs here rather than at each of the two
        // decoder loops - that is what keeps the eager and the skip-returning forward in step.
        a = AlignSpatialToSkip(a, b);

        bool useInPlace = !AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>();
        if (!useInPlace || a.Rank != 4 || b.Rank != 4
            || a._shape[0] != b._shape[0]
            || a._shape[2] != b._shape[2]
            || a._shape[3] != b._shape[3])
        {
            return Engine.TensorConcatenate(new[] { a, b }, axis: 1);
        }

        int batch = a._shape[0];
        int cA = a._shape[1];
        int cB = b._shape[1];
        int h = a._shape[2];
        int w = a._shape[3];
        int totalC = cA + cB;
        int spatial = h * w;

        // Tuple key — collision-free (each component is its own field, no
        // packing into a fixed-width integer that could overflow).
        var key = (batch, totalC, h, w);
        if (!_concatPool.TryGetValue(key, out var output))
        {
            // Bounded eviction: when the pool reaches MaxConcatPoolEntries,
            // drop the entire pool before inserting. Selective LRU eviction
            // is tempting but adds bookkeeping for what is a thin perf
            // optimization — full clear at the cap is sufficient to bound
            // memory without complicating the hot path. A pool that varies
            // shape every call (a degenerate case the user shouldn't hit)
            // would defeat pooling either way.
            if (_concatPool.Count >= MaxConcatPoolEntries)
            {
                _concatPool.Clear();
            }
            output = new Tensor<T>(new[] { batch, totalC, h, w });
            _concatPool[key] = output;
        }

        // #638/#1650: on the resident-capture path do the channel concat device-to-device into the pooled
        // output's resident buffer (no host span-copy → the decoder skip-concat stays GPU-resident and the
        // whole UNet forward remains CUDA-graph-capturable). Returns false off the resident step, so plain
        // eager inference keeps the host span-copy below unchanged.
        if (Engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine dgConcat
            && dgConcat.TryConcatenateChannelsResidentInto(output, a, b))
        {
            return output;
        }

        // Manual NCHW channel-axis concat. For each batch b, layout is
        // [cA channels of A, then cB channels of B], all contiguous in the
        // C × H × W slab. Per-batch stride in the output = totalC * spatial.
        // Tensors 0.75.x can hand back non-contiguous views from upstream ops
        // (Permute / Reshape that share storage with their parent); .Data
        // throws "Cannot get contiguous Memory from a non-contiguous tensor view"
        // on those. Force materialization via Contiguous() before the manual
        // span-copy — for already-contiguous tensors this is a no-op (returns
        // the same instance).
        var aContig = a.Contiguous();
        var bContig = b.Contiguous();
        var aSpan = aContig.Data.Span;
        var bSpan = bContig.Data.Span;
        var oSpan = output.Data.Span;
        int outBatchStride = totalC * spatial;
        int aBatchStride = cA * spatial;
        int bBatchStride = cB * spatial;
        for (int bi = 0; bi < batch; bi++)
        {
            aSpan.Slice(bi * aBatchStride, aBatchStride)
                .CopyTo(oSpan.Slice(bi * outBatchStride, aBatchStride));
            bSpan.Slice(bi * bBatchStride, bBatchStride)
                .CopyTo(oSpan.Slice(bi * outBatchStride + aBatchStride, bBatchStride));
        }
        return output;
    }

    #region Layer Factory Methods

    private ILayer<T> CreateResBlock(int inChannels, int outChannels)
    {
        return CreateResBlock(inChannels, outChannels, _inputHeight);
    }

    private ILayer<T> CreateResBlock(int inChannels, int outChannels, int spatialSize)
    {
        // Per DDPM (Ho et al. 2020) and Stable Diffusion (Rombach et al. 2022):
        // ResBlock = GroupNorm → SiLU → Conv3x3 → (+time) → GroupNorm → SiLU → Conv3x3 → (+skip)
        return new DiffusionResBlock<T>(
            inChannels: inChannels,
            outChannels: outChannels,
            spatialSize: spatialSize,
            timeEmbedDim: _timeEmbeddingDim);
    }

    /// <summary>
    /// The attention module of a level: an LDM spatial transformer (default) or, for
    /// <see cref="UNetAttentionKind.SelfThenCrossAttention"/>, the residual self-attention block.
    /// </summary>
    private ILayer<T> CreateAttentionBlock(int channels, int spatialSize, int level)
    {
        if (_attention.Kind == UNetAttentionKind.SelfThenCrossAttention)
        {
            return new DiffusionAttention<T>(
                channels: channels,
                numHeads: _numHeads,
                spatialSize: spatialSize,
                residualGroupNorm: true);
        }

        return CreateSpatialTransformer(channels, spatialSize, level);
    }

    /// <summary>
    /// The separate cross-attention block of <see cref="UNetAttentionKind.SelfThenCrossAttention"/>; null when the
    /// spatial transformer holds the cross-attention or there is no conditioning.
    /// </summary>
    private ILayer<T>? CreateCrossAttentionBlock(int channels, int spatialSize)
    {
        if (_contextDim <= 0 || _attention.Kind != UNetAttentionKind.SelfThenCrossAttention) return null;
        return new DiffusionCrossAttention<T>(
            queryDim: channels,
            contextDim: _contextDim,
            numHeads: _numHeads,
            spatialSize: spatialSize);
    }

    /// <summary>
    /// LDM's <c>SpatialTransformer(channels, heads, dim_head, depth, context_dim)</c>: GroupNorm(32, eps 1e-6), a 1x1
    /// convolution or linear projection in, <c>depth</c> transformer blocks, the projection out (zero-initialised,
    /// LDM's <c>zero_module</c>) and a residual.
    /// </summary>
    private LdmSpatialTransformer<T> CreateSpatialTransformer(int channels, int spatialSize, int level)
    {
        int depth = _attention.TransformerDepth is { } depths ? depths[level] : 1;
        int heads = _attention.HeadDim is int headDim ? Math.Max(1, channels / headDim) : _numHeads;
        int sequence = spatialSize * spatialSize;
        int hidden = channels * _attention.FeedForwardMultiplier;
        bool geglu = _attention.FeedForward == LdmFeedForwardType.Geglu;

        var blocks = new List<LdmTransformerBlock<T>>(depth);
        for (int b = 0; b < depth; b++)
        {
            blocks.Add(new LdmTransformerBlock<T>(
                channels,
                hidden,
                _attention.FeedForward,
                LazyLayerNorm(channels),
                new CrossAttentionLayer<T>(queryDim: channels, contextDim: channels, headCount: heads, sequenceLength: sequence),
                LazyLayerNorm(channels),
                LazyLayerNorm(channels),
                LazyDense(channels, geglu ? 2 * hidden : hidden),
                LazyDense(hidden, channels),
                _contextDim > 0
                    ? new CrossAttentionLayer<T>(queryDim: channels, contextDim: _contextDim, headCount: heads, sequenceLength: sequence)
                    : null));
        }

        ILayer<T> projIn, projOut;
        if (_attention.LinearProjection)
        {
            projIn = LazyDense(channels, channels);
            projOut = LazyDenseZero(channels, channels);
        }
        else
        {
            projIn = LazyConv2D(channels, spatialSize, spatialSize, channels,
                kernelSize: 1, stride: 1, padding: 0, activation: new IdentityActivation<T>());
            projOut = ConvolutionalLayer<T>.WithInputDepth(
                channels, channels, kernelSize: 1, stride: 1, padding: 0,
                activationFunction: new IdentityActivation<T>(),
                initializationStrategy: InitializationStrategies<T>.Zero);
        }

        return new LdmSpatialTransformer<T>(
            channels,
            spatialSize,
            _attention.LinearProjection,
            new GroupNormalizationLayer<T>(DiffusionResBlock<T>.ComputeNumGroups(channels, 32), channels, 1e-6),
            projIn,
            blocks,
            projOut);
    }

    /// <summary>
    /// Whether this U-Net owns SDXL's added-condition embedding (<see cref="UNetArchitectureOptions.AdditionEmbeddingInputDim"/>).
    /// </summary>
    public bool HasAddedConditionEmbedding => _attention.AdditionEmbeddingInputDim is not null;

    /// <summary>
    /// diffusers' <c>add_embedding</c>: maps the raw added conditions ([dim] or [batch, dim], the pooled text embedding
    /// followed by the size and crop sinusoids) to the vector <see cref="PredictNoiseWithAddedTimeEmbedding"/> adds
    /// to the time embedding.
    /// </summary>
    /// <param name="conditions">The concatenated added conditions.</param>
    /// <returns>The projected embedding, <see cref="TimeEmbeddingDim"/> wide.</returns>
    public Tensor<T> ProjectAddedConditions(Tensor<T> conditions)
    {
        if (conditions is null) throw new ArgumentNullException(nameof(conditions));
        EnsureLayersInitialized();
        if (_addEmbedding1 is null || _addEmbedding2 is null)
            throw new InvalidOperationException(
                "This U-Net has no added-condition embedding; set UNetArchitectureOptions.AdditionEmbeddingInputDim.");
        return _addEmbedding2.Forward(_addEmbedding1.Forward(conditions));
    }

    private static void ValidateAttentionOptions(UNetArchitectureOptions options, int levels)
    {
        if (options.AdditionEmbeddingInputDim is int addDim && addDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "The added-condition embedding width must be positive.");
        if (options.FeedForwardMultiplier <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "The feed-forward multiplier must be positive.");
        if (options.HeadDim is int headDim && headDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "The attention head width must be positive.");
        if (options.TransformerDepth is { } depths)
        {
            if (depths.Length != levels)
                throw new ArgumentException(
                    $"TransformerDepth needs one entry per U-Net level ({levels}); got {depths.Length}.", nameof(options));
            foreach (int depth in depths)
            {
                if (depth < 0)
                    throw new ArgumentOutOfRangeException(nameof(options), "Transformer depths cannot be negative.");
            }
        }
    }

    /// <summary>
    /// Runs a level's attention module: a spatial transformer receives the conditioning (null for an unconditional
    /// forward, which skips its cross-attention); any other block runs as before. Decorators around a spatial
    /// transformer are unwrapped so the transformer still gets the conditioning, then applied to its output.
    /// </summary>
    private Tensor<T> ApplyAttention(ILayer<T> attention, Tensor<T> x, Tensor<T>? conditioning)
    {
        if (attention is IAttentionBlockDecorator<T> decorator && WrapsSpatialTransformer(decorator))
            return decorator.PostProcess(ApplyAttention(decorator.Inner, x, conditioning));
        if (attention is LdmSpatialTransformer<T> transformer)
            return transformer.ForwardWithContext(x, conditioning);
        return attention.Forward(x);
    }

    private static bool WrapsSpatialTransformer(IAttentionBlockDecorator<T> decorator)
    {
        ILayer<T> inner = decorator.Inner;
        while (inner is IAttentionBlockDecorator<T> next) inner = next.Inner;
        return inner is LdmSpatialTransformer<T>;
    }

    private ILayer<T> CreateDownsample(int channels, int spatialSize)
    {
        // LazyConv2D: kernel tensor stays unallocated until first Forward() call.
        // Fully lazy: the predictor's ResolveShapesViaForward resolves this conv's
        // true InputDepth through the forward topology (no construction-time estimate).
        return LazyConv2D(
            inputDepth: channels,
            inputHeight: spatialSize,
            inputWidth: spatialSize,
            outputDepth: channels,
            kernelSize: 3,
            stride: 2,
            padding: 1,
            activation: new IdentityActivation<T>());
    }

    private ILayer<T> CreateUpsample(int channels, int spatialSize)
    {
        // spatialSize here is the current (smaller) spatial size before upsampling.
        if (_attention.Upsample == UNetUpsampleKind.NearestConvolution)
        {
            int outSize = spatialSize * 2;
            return new LdmUpsample<T>(channels, LazyConv2D(
                inputDepth: channels,
                inputHeight: outSize,
                inputWidth: outSize,
                outputDepth: channels,
                kernelSize: 3,
                stride: 1,
                padding: 1,
                activation: new IdentityActivation<T>()));
        }

        // Fully lazy: shape resolved by the predictor's shape-only forward.
        return DeconvolutionalLayer<T>.WithInputDepth(
            inputDepth: channels,
            outputDepth: channels,
            kernelSize: 4,
            stride: 2,
            padding: 1,
            activationFunction: new IdentityActivation<T>());
    }

    #endregion

    #region Parameter Management


    private static void AddLayerCount(ref long count, ILayer<T>? layer)
    {
        if (layer != null) count += (int)layer.ParameterCount;
    }

    private static void AddBlockCount(ref long count, UNetBlock block)
    {
        AddLayerCount(ref count, block.ResBlock);
        AddLayerCount(ref count, block.AttentionBlock);
        AddLayerCount(ref count, block.CrossAttentionBlock);
        AddLayerCount(ref count, block.Downsample);
        AddLayerCount(ref count, block.Upsample);
    }

    private static void CollectLayerParams(List<Vector<T>> dest, ref int totalCount, ILayer<T>? layer)
    {
        if (layer == null) return;
        var p = layer.GetParameters();
        dest.Add(p);
        totalCount += p.Length;
    }

    private static void CollectBlockParams(List<Vector<T>> dest, ref int totalCount, UNetBlock block)
    {
        CollectLayerParams(dest, ref totalCount, block.ResBlock);
        CollectLayerParams(dest, ref totalCount, block.AttentionBlock);
        CollectLayerParams(dest, ref totalCount, block.CrossAttentionBlock);
        CollectLayerParams(dest, ref totalCount, block.Downsample);
        CollectLayerParams(dest, ref totalCount, block.Upsample);
    }

    /// <summary>
    /// Single source of truth for WHICH layers participate in the chunked parameter API and in WHAT order.
    /// Both <see cref="GetParameterChunks"/> and <see cref="SetParameterChunks"/> iterate this, so their skip
    /// predicate can never diverge: a layer participates iff its materialized <c>GetParameters().Length &gt; 0</c>
    /// (the gate the flat GetParameters/SetParameters walk uses), NOT the <c>ParameterCount</c> property, which
    /// an ill-behaved <see cref="ILayer{T}"/> could report inconsistently. Yields the layer with its
    /// already-materialized vector so GetParameterChunks reuses it (no second GetParameters call); peak stays
    /// one layer in flight, never a flat aggregate.
    /// </summary>
    private IEnumerable<(ILayer<T> Layer, Vector<T> Parameters)> EnumerateParameterizedLayers()
    {
        foreach (var layer in EnumerateAllLayers())
        {
            if (layer is null) continue;
            var p = layer.GetParameters();
            if (p.Length > 0) yield return (layer, p);
        }
    }

    private IEnumerable<ILayer<T>?> EnumerateAllLayers()
    {
        yield return _inputConv;
        yield return _timeEmbedMlp1;
        yield return _timeEmbedMlp2;
        yield return _addEmbedding1;
        yield return _addEmbedding2;

        foreach (var block in _encoderBlocks)
        {
            foreach (var layer in EnumerateBlockLayers(block))
                yield return layer;
        }

        foreach (var block in _middleBlocks)
        {
            foreach (var layer in EnumerateBlockLayers(block))
                yield return layer;
        }

        foreach (var block in _decoderBlocks)
        {
            foreach (var layer in EnumerateBlockLayers(block))
                yield return layer;
        }

        yield return _outputNorm;
        yield return _outputConv;
    }

    private static IEnumerable<ILayer<T>?> EnumerateBlockLayers(UNetBlock block)
    {
        yield return block.ResBlock;
        yield return block.AttentionBlock;
        yield return block.CrossAttentionBlock;
        yield return block.Downsample;
        yield return block.Upsample;
    }

    private static IEnumerable<Tensor<T>> EnumerateMaterializedParameters(ILayer<T>? layer)
    {
        if (layer is null) yield break;

        if (layer is ITrainableLayer<T> trainable)
        {
            foreach (var parameter in trainable.GetTrainableParameters())
            {
                if (parameter is null || parameter.Length == 0) continue;
                yield return parameter;
            }
        }

        foreach (var subLayer in layer.GetSubLayers())
        {
            foreach (var parameter in EnumerateMaterializedParameters(subLayer))
                yield return parameter;
        }
    }

    private void SetLayerParameters(ILayer<T>? layer, Vector<T> parameters, ref int index)
    {
        if (layer == null) return;
        var layerParams = layer.GetParameters();
        var newParams = new Vector<T>(layerParams.Length);
        int copied = Math.Max(0, Math.Min(layerParams.Length, parameters.Length - index));
        if (copied > 0)
        {
            parameters.AsSpan().Slice(index, copied).CopyTo(newParams.AsWritableSpan());
            index += copied;
        }
        layer.SetParameters(newParams);
    }

    private void SetBlockParameters(UNetBlock block, Vector<T> parameters, ref int index)
    {
        SetLayerParameters(block.ResBlock, parameters, ref index);
        SetLayerParameters(block.AttentionBlock, parameters, ref index);
        SetLayerParameters(block.CrossAttentionBlock, parameters, ref index);
        SetLayerParameters(block.Downsample, parameters, ref index);
        SetLayerParameters(block.Upsample, parameters, ref index);
    }

    #endregion

    #region ICloneable Implementation

    private void CopyMaterializedParametersTo(UNetNoisePredictor<T> clone)
        => CopyMaterializedParametersTo(clone, this);

    private static void CopyMaterializedParametersTo(
        UNetNoisePredictor<T> clone, UNetNoisePredictor<T> sourceModel)
    {
        using var source = sourceModel.EnumerateAllLayers().GetEnumerator();
        using var target = clone.EnumerateAllLayers().GetEnumerator();
        while (true)
        {
            bool hasSource = source.MoveNext();
            bool hasTarget = target.MoveNext();
            if (hasSource != hasTarget)
                throw new InvalidOperationException(
                    "Clone and source U-Net layer structures do not match.");
            if (!hasSource) break;
            if (source.Current is null || target.Current is null)
                continue;
            AiDotNet.Models.Parameters.ParameterTransfer.CopyLayer(source.Current, target.Current);
        }
    }

    private IEnumerable<Tensor<T>> EnumerateMaterializedModelParameters()
    {
        foreach (var layer in EnumerateAllLayers())
        {
            foreach (var parameter in EnumerateMaterializedParameters(layer))
                yield return parameter;
        }
    }

    private static void CopyTensorData(Tensor<T> source, Tensor<T> target)
    {
        if (source.Length != target.Length)
        {
            throw new InvalidOperationException(
                $"Cannot copy tensor with {source.Length} elements into tensor " +
                $"with {target.Length} elements.");
        }

        AiDotNet.Training.TensorCheckpoint<T>.CopyValues(source, target);
    }

    /// <summary>
    /// Runs a single dummy forward through the network at the configured
    /// <c>_inputHeight</c> spatial size so every lazy layer resolves its
    /// weight shapes. Used by <see cref="Clone"/> to make the clone's
    /// layer parameter counts match the original's before
    /// <see cref="SetParameters"/> copies weights across. Also exposed
    /// internally so diffusion-model wrappers that copy parameters
    /// manually (instead of delegating to <see cref="Clone"/>) can
    /// force lazy shape resolution on both sides too.
    /// </summary>
    private bool _lazyShapesResolved;

    internal void TriggerLazyShapeResolution()
    {
        EnsureLayersInitialized();
        // Idempotent: a single dummy forward resolves every lazy layer's weight
        // shapes; shapes never change afterwards (SetParameters overwrites values,
        // not shapes), so cache it. The guard is set BEFORE the forward so any
        // re-entrant parameter access during resolution short-circuits instead of
        // recursing. Without this, GetParameters / SetParameters / ParameterCount
        // disagreed before the first real forward — the lazy layers reported their
        // architectural ParameterCount but an empty GetParameters() vector — which
        // broke the parameter round-trip, count-equality, Clone, and SaveState
        // contracts (the whole DDPM parameter-management test cluster).
        if (_lazyShapesResolved) return;
        _lazyShapesResolved = true;

        // Resolve at the SMALLEST valid spatial size, not the model's native
        // _inputHeight. Weight shapes are channel-based (conv kernels
        // [outC,inC,kH,kW], dense [in,out], attention [embed,embed]) and are
        // INDEPENDENT of spatial H/W — but the forward compute (conv/attention)
        // scales with H×W. On a foundation-scale UNet a native-resolution
        // resolve forward costs minutes purely to allocate weights; resolving at
        // the minimum spatial extent that still survives every downsampling
        // stage (2^stages, doubled so the bottleneck stays >= 2) allocates the
        // identical weight tensors with trivial compute. Cap at _inputHeight so
        // models whose native size is already small aren't enlarged.
        // Shape inference is allocation-free, so it must use the configured extent. Several
        // composite blocks legitimately declare that spatial shape at construction; probing a
        // smaller tensor made the symbolic path add a configured [H,W] residual to a probe-sized
        // [h,w] branch when a fresh clone prepared its destination manifest.
        var dummy = new Tensor<T>(new[] { 1, _inputChannels, _inputHeight, _inputHeight });
        Tensor<T>? dummyCtx = _contextDim > 0
            ? new Tensor<T>(new[] { 1, 1, _contextDim })
            : null;
        _ = PredictNoise(dummy, timestep: 0, conditioning: dummyCtx);
    }

    private bool _shapesResolvedViaForward;

    /// <summary>
    /// Single-source-of-truth shape resolution: runs the real forward topology under
    /// <see cref="LayerBase{T}.RunShapeInference"/> so every lazy layer resolves its TRUE
    /// shape exactly as the forward would — including decoder skip concatenation — WITHOUT
    /// allocating any weights. This makes <c>ParameterCount</c>, <see cref="GetParameters"/>,
    /// <see cref="SetParameters"/>, and the real forward all agree, which a per-construction
    /// shape estimate cannot guarantee (the estimate diverged from the forward's actual
    /// decoder concat). Unlike <see cref="TriggerLazyShapeResolution"/> this materialises
    /// nothing, so it is safe to call from metadata accessors on a foundation-scale model.
    /// Idempotent; the guard is set before the forward so re-entrant accessor calls during
    /// resolution short-circuit instead of recursing.
    /// </summary>
    internal void ResolveShapesViaForward()
    {
        EnsureLayersInitialized();
        if (_shapesResolvedViaForward) return;
        _shapesResolvedViaForward = true;

        int numDownsamples = System.Math.Max(0, _channelMultipliers.Length - 1);
        int safeSpatial = System.Math.Max(2, (1 << numDownsamples) * 2);
        int resolveSpatial = System.Math.Min(_inputHeight, safeSpatial);
        if (resolveSpatial < 1) resolveSpatial = _inputHeight;

        var dummy = new Tensor<T>(new[] { 1, _inputChannels, resolveSpatial, resolveSpatial });
        Tensor<T>? dummyCtx = _contextDim > 0
            ? new Tensor<T>(new[] { 1, 1, _contextDim })
            : null;
        LayerBase<T>.RunShapeInference(() => { _ = PredictNoise(dummy, timestep: 0, conditioning: dummyCtx); });
    }

    #endregion

    #region Layer-Level Backpropagation

    // Skip connections saved during forward for proper gradient splitting
    [Scratch]
    private List<Tensor<T>>? _lastSkips;
    [Scratch]
    private Tensor<T>? _lastTimeEmbed;

    /// <summary>
    /// Stores skip connections and time embedding during forward for backward pass.
    /// Call this from PredictNoiseWithEmbedding during training.
    /// </summary>
    internal void SaveForwardState(List<Tensor<T>> skips, Tensor<T> timeEmbed)
    {
        _lastSkips = skips;
        _lastTimeEmbed = timeEmbed;
    }

    private (Tensor<T> decoder, Tensor<T> skip) SplitChannels(Tensor<T> grad, int decoderChannels, int skipChannels)
    {
        // Split along axis 1 (channel dimension): grad [B, C_dec+C_skip, H, W]
        int batch = grad.Shape[0];
        int totalChannels = grad.Shape[1];
        int height = grad.Shape.Length > 2 ? grad.Shape[2] : 1;
        int width = grad.Shape.Length > 3 ? grad.Shape[3] : 1;
        int spatialSize = height * width;

        var decoderGrad = new Tensor<T>([batch, decoderChannels, height, width]);
        var skipGrad = new Tensor<T>([batch, skipChannels, height, width]);

        // Per batch item the decoder channels and the skip channels are each one contiguous run of the source.
        var source = grad.Contiguous();
        var src = source.AsSpan();
        var decoderDst = decoderGrad.AsWritableSpan();
        var skipDst = skipGrad.AsWritableSpan();
        int decoderRun = decoderChannels * spatialSize;
        int skipRun = skipChannels * spatialSize;
        for (int b = 0; b < batch; b++)
        {
            int batchOffset = b * totalChannels * spatialSize;
            src.Slice(batchOffset, decoderRun).CopyTo(decoderDst.Slice(b * decoderRun, decoderRun));
            src.Slice(batchOffset + decoderRun, skipRun).CopyTo(skipDst.Slice(b * skipRun, skipRun));
        }

        return (decoderGrad, skipGrad);
    }

    private int FindEncoderBlockForSkip(int skipIndex)
    {
        // Skip connections come from non-downsample encoder blocks in order
        int skipCount = 0;
        for (int i = 0; i < _encoderBlocks.Count; i++)
        {
            if (_encoderBlocks[i].Downsample == null)
            {
                if (skipCount == skipIndex)
                    return i;
                skipCount++;
            }
        }
        return -1;
    }

    private Tensor<T>? AccumulateTimeEmbedGradients()
    {
        // Collect time embedding gradients from all DiffusionResBlocks
        Tensor<T>? accumulated = null;
        var numOps = NumOps;

        void AccumulateFromBlock(ILayer<T>? layer)
        {
            if (layer is DiffusionResBlock<T> resBlock)
            {
                var timeGrad = resBlock.GetTimeEmbedGradient();
                if (timeGrad is not null)
                {
                    if (accumulated is null)
                    {
                        accumulated = timeGrad;
                    }
                    else
                    {
                        int n = Math.Min(accumulated.Length, timeGrad.Length);
                        var target = accumulated.AsWritableSpan().Slice(0, n);
                        numOps.Add(target, timeGrad.AsSpan().Slice(0, n), target);
                    }
                }
            }
        }

        foreach (var block in _encoderBlocks) AccumulateFromBlock(block.ResBlock);
        foreach (var block in _middleBlocks) AccumulateFromBlock(block.ResBlock);
        foreach (var block in _decoderBlocks) AccumulateFromBlock(block.ResBlock);

        return accumulated;
    }

    /// <inheritdoc />
    protected override Vector<T> GetParameterGradients()
    {
        // Collect gradients in the same order as GetParameters
        var layerGrads = new List<Vector<T>>();
        int totalCount = 0;

        CollectLayerGradients(layerGrads, ref totalCount, _inputConv);
        CollectLayerGradients(layerGrads, ref totalCount, _timeEmbedMlp1);
        CollectLayerGradients(layerGrads, ref totalCount, _timeEmbedMlp2);
        CollectLayerGradients(layerGrads, ref totalCount, _addEmbedding1);
        CollectLayerGradients(layerGrads, ref totalCount, _addEmbedding2);

        for (int i = 0; i < _encoderBlocks.Count; i++)
            CollectBlockGradients(layerGrads, ref totalCount, _encoderBlocks[i]);
        for (int i = 0; i < _middleBlocks.Count; i++)
            CollectBlockGradients(layerGrads, ref totalCount, _middleBlocks[i]);
        for (int i = 0; i < _decoderBlocks.Count; i++)
            CollectBlockGradients(layerGrads, ref totalCount, _decoderBlocks[i]);

        CollectLayerGradients(layerGrads, ref totalCount, _outputNorm);
        CollectLayerGradients(layerGrads, ref totalCount, _outputConv);

        var gradients = new Vector<T>(totalCount);
        int idx = 0;
        var gradientSpan = gradients.AsWritableSpan();
        for (int v = 0; v < layerGrads.Count; v++)
        {
            var g = layerGrads[v];
            g.AsSpan().CopyTo(gradientSpan.Slice(idx, g.Length));
            idx += g.Length;
        }

        return gradients;
    }

    private static void CollectLayerGradients(List<Vector<T>> dest, ref int totalCount, ILayer<T>? layer)
    {
        if (layer == null) return;
        var g = layer.GetParameterGradients();
        dest.Add(g);
        totalCount += g.Length;
    }

    private static void CollectBlockGradients(List<Vector<T>> dest, ref int totalCount, UNetBlock block)
    {
        CollectLayerGradients(dest, ref totalCount, block.ResBlock);
        CollectLayerGradients(dest, ref totalCount, block.AttentionBlock);
        CollectLayerGradients(dest, ref totalCount, block.CrossAttentionBlock);
        CollectLayerGradients(dest, ref totalCount, block.Downsample);
        CollectLayerGradients(dest, ref totalCount, block.Upsample);
    }

    #endregion

    /// <summary>
    /// Structure for U-Net blocks containing residual, attention, and sampling layers.
    /// </summary>
    public class UNetBlock
    {
        public ILayer<T>? ResBlock { get; set; }
        public ILayer<T>? AttentionBlock { get; set; }
        public ILayer<T>? CrossAttentionBlock { get; set; }
        public ILayer<T>? Downsample { get; set; }
        public ILayer<T>? Upsample { get; set; }

        /// <summary>
        /// The channel width the attention blocks in this block were BUILT with.
        /// </summary>
        /// <remarks>
        /// Recorded at construction because it is the only place the value is known unconditionally.
        /// Deriving it later from <c>GetOutputShape()</c> is unsound: a freshly built predictor has
        /// lazily-unresolved shapes while one that has run a forward pass (or was cloned from one)
        /// does not, so the same UNet answers differently depending on its history. An adapter that
        /// sizes itself from that shape therefore decorates a different set of blocks in a fresh model
        /// than in its clone, which shifts every subsequent parameter chunk.
        /// </remarks>
        public int AttentionChannels { get; set; }
    }
}
