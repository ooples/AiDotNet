using System.Diagnostics.CodeAnalysis;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Diffusion.VAE;

/// <summary>
/// Standard Variational Autoencoder for latent diffusion models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This implements a standard VAE architecture similar to Stable Diffusion's VAE,
/// with an encoder that compresses images to latent space and a decoder that
/// reconstructs images from latents.
/// </para>
/// <para>
/// <b>For Beginners:</b> The StandardVAE is like a very smart image compressor:
///
/// How it works:
/// 1. Encoder: Takes a 512x512x3 image and compresses it to 64x64x4 latent
///    - That's 48x compression! (786,432 values -> 16,384 values)
///    - Uses multiple layers of convolutions and downsampling
///
/// 2. Decoder: Takes the 64x64x4 latent and reconstructs a 512x512x3 image
///    - Uses upsampling and convolutions to expand back to full size
///    - The reconstruction isn't perfect but preserves important visual features
///
/// Why 4 latent channels?
/// - The VAE learns to pack image information into 4 channels
/// - Each channel captures different aspects (colors, edges, textures, etc.)
/// - More channels = better quality but larger latent space
///
/// Why 8x downsampling?
/// - Each side is reduced by 8 (512 -> 64)
/// - This is the sweet spot between compression and quality
/// - Smaller latents = faster diffusion, but potentially lower quality
/// </para>
/// <para>
/// Architecture details:
/// - Input: [batch, 3, H, W] RGB image normalized to [-1, 1]
/// - Encoder: ResBlocks with GroupNorm, downsampling via strided conv
/// - Latent: [batch, 4, H/8, W/8] with mean and variance for sampling
/// - Decoder: ResBlocks with GroupNorm, upsampling via transpose conv
/// - Output: [batch, 3, H, W] reconstructed image
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var vae = new StandardVAE&lt;float&gt;(inputChannels: 3, latentChannels: 4, baseChannels: 128);
/// var image = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 3, 512, 512 });
/// var latent = vae.Encode(image);
/// var decoded = vae.Decode(latent);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelTask(ModelTask.Compression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Auto-Encoding Variational Bayes", "https://arxiv.org/abs/1312.6114")]
public partial class StandardVAE<T> : VAEModelBase<T>
{
    /// <inheritdoc />
    /// <remarks>Same layers, same order, as the previous GetParameters walked. The two preamble
    /// calls are kept because an unresolved lazy layer contributes nothing, and the
    /// old getter resolved shapes for exactly that reason.</remarks>
    protected override void RegisterComponents()
    {
        if (_klEncoder is not null && _klQuantConv is not null && _klPostQuantConv is not null && _klDecoder is not null)
        {
            // The default network: diffusers' AutoencoderKL, in its state-dict order.
            RegisterParameterComponent(_klEncoder);
            RegisterParameterComponent(_klQuantConv);
            RegisterParameterComponent(_klPostQuantConv);
            RegisterParameterComponent(_klDecoder);
            return;
        }

        EnsureLayersInitialized();
        ResolveShapesViaForward();
        RegisterParameterComponent("encoder/00000000/input", _inputConv);
        RegisterLayerCollection("encoder/00000001/spatial", _encoderLayers);
        RegisterParameterComponent("encoder/00000002/mean", _meanConv);
        RegisterParameterComponent("encoder/00000003/log_variance", _logVarConv);
        RegisterParameterComponent("encoder/00000004/quant", _quantConv);
        RegisterParameterComponent("decoder/00000000/post_quant", _postQuantConv);
        RegisterLayerCollection("decoder/00000001/spatial", _decoderLayers);
        RegisterParameterComponent("decoder/00000002/output", _outputConv);
    }

    private void RegisterLayerCollection(string prefix, IReadOnlyList<ILayer<T>> layers)
    {
        for (int i = 0; i < layers.Count; i++)
        {
            RegisterParameterComponent(
                $"{prefix}/{AiDotNet.Models.Parameters.ParameterStableId.IndexSegment(i)}",
                layers[i]);
        }
    }

    /// <summary>
    /// Standard Stable Diffusion latent scale factor.
    /// </summary>
    private const double SD_LATENT_SCALE = 0.18215;

    /// <summary>
    /// Number of encoder blocks.
    /// </summary>
    private readonly int _numEncoderBlocks;

    /// <summary>
    /// Number of decoder blocks.
    /// </summary>
    private readonly int _numDecoderBlocks;

    /// <summary>
    /// Base channel count.
    /// </summary>
    private readonly int _baseChannels;

    /// <summary>
    /// Channel multipliers for each level.
    /// </summary>
    private readonly int[] _channelMultipliers;

    /// <summary>
    /// Number of residual blocks per level.
    /// </summary>
    private readonly int _numResBlocksPerLevel;

    /// <summary>
    /// Encoder layers.
    /// </summary>
    [Scratch]
    private List<ILayer<T>> _encoderLayers;

    /// <summary>
    /// Decoder layers.
    /// </summary>
    [Scratch]
    private List<ILayer<T>> _decoderLayers;

    /// <summary>
    /// Mean projection layer for latent distribution.
    /// </summary>
    [Scratch]
    private ConvolutionalLayer<T>? _meanConv;

    /// <summary>
    /// Log variance projection layer for latent distribution.
    /// </summary>
    [Scratch]
    private ConvolutionalLayer<T>? _logVarConv;

    /// <summary>
    /// Input convolution to initial embedding.
    /// </summary>
    [Scratch]
    private ConvolutionalLayer<T>? _inputConv;

    /// <summary>
    /// Quant convolution from latent to decoder.
    /// </summary>
    [Scratch]
    private ConvolutionalLayer<T>? _quantConv;

    /// <summary>
    /// Post-quant convolution in decoder.
    /// </summary>
    [Scratch]
    private ConvolutionalLayer<T>? _postQuantConv;

    /// <summary>
    /// Output convolution to RGB.
    /// </summary>
    [Scratch]
    private ConvolutionalLayer<T>? _outputConv;

    /// <summary>
    /// Cached mean from encoding.
    /// </summary>
    // The default network (no custom layers): latent diffusion's KL autoencoder exactly as diffusers' AutoencoderKL
    // builds it. Rebuilt by the constructor from the sizes; the weights travel through the registered components.
    [Scratch]
    private readonly KlEncoder<T>? _klEncoder;

    [Scratch]
    private readonly KlConv2d<T>? _klQuantConv;

    [Scratch]
    private readonly KlConv2d<T>? _klPostQuantConv;

    [Scratch]
    private readonly KlDecoder<T>? _klDecoder;

    // diffusers' DiagonalGaussianDistribution clamps the log-variance to this range.
    private const double MinLogVariance = -30.0;
    private const double MaxLogVariance = 20.0;

    [Scratch]
    private Tensor<T>? _cachedMean;

    /// <summary>
    /// Cached log variance from encoding.
    /// </summary>
    [Scratch]
    private Tensor<T>? _cachedLogVar;

    /// <summary>
    /// True once this VAE has runtime state that a clone must preserve.
    /// Constructor-time lazy/eager placeholders do not force default scaffold
    /// clones to materialize the full paper-scale VAE.
    /// </summary>
    private bool _preserveMaterializedParameters;

    /// <summary>
    /// Input channels (3 for RGB).
    /// </summary>
    private readonly int _inputChannels;

    /// <summary>
    /// Latent channels.
    /// </summary>
    private readonly int _latentChannels;

    /// <summary>
    /// Downsampling factor.
    /// </summary>
    private readonly int _downsampleFactor;

    /// <summary>
    /// Latent scale factor.
    /// </summary>
    private readonly double _latentScaleFactor;

    /// <summary>
    /// The neural network architecture configuration, if provided.
    /// </summary>
    private readonly NeuralNetworkArchitecture<T>? _architecture;

    /// <summary>
    /// Tracks whether the VAE layer graph has been built. Default paper-scale
    /// constructors defer this work until first use to keep construction cheap.
    /// </summary>
    [Scratch]
    private bool _layersInitialized;

    /// <inheritdoc />
    public override int InputChannels => _inputChannels;

    /// <inheritdoc />
    public override int LatentChannels => _latentChannels;

    /// <inheritdoc />
    public override int DownsampleFactor => _downsampleFactor;

    /// <inheritdoc />
    public override double LatentScaleFactor => _latentScaleFactor;

    /// <inheritdoc />
    public override bool SupportsTiling => true;

    /// <inheritdoc />
    public override bool SupportsSlicing => true;

    /// <summary>
    /// Initializes a new instance of the StandardVAE class with full customization support.
    /// </summary>
    /// <param name="architecture">
    /// Optional neural network architecture with custom layers. If the architecture's Layers
    /// list contains layers, those will be used directly for the encoder. If null or empty,
    /// industry-standard layers from the Stable Diffusion paper are created automatically.
    /// </param>
    /// <param name="inputChannels">Number of input image channels (default: 3 for RGB).</param>
    /// <param name="latentChannels">Number of latent channels (default: 4).</param>
    /// <param name="baseChannels">Base channel count (default: 128).</param>
    /// <param name="channelMultipliers">Channel multipliers per level (default: [1, 2, 4, 4]).</param>
    /// <param name="numResBlocksPerLevel">Residual blocks per level (default: 2).</param>
    /// <param name="latentScaleFactor">Scale factor for latents (default: 0.18215).</param>
    /// <param name="encoderLayers">
    /// Optional custom encoder layers. If provided, these layers are used instead of creating
    /// default layers. This allows full customization of the encoder architecture.
    /// </param>
    /// <param name="decoderLayers">
    /// Optional custom decoder layers. If provided, these layers are used instead of creating
    /// default layers. This allows full customization of the decoder architecture.
    /// </param>
    /// <param name="lossFunction">Optional loss function (default: MSE).</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> All parameters are optional with industry-standard defaults
    /// from the original Stable Diffusion paper. You can create a ready-to-use VAE
    /// with no arguments, or customize any component:
    ///
    /// <code>
    /// // Default configuration (recommended for most users)
    /// var vae = new StandardVAE&lt;float&gt;();
    ///
    /// // Custom layers via NeuralNetworkArchitecture
    /// var arch = new NeuralNetworkArchitecture&lt;float&gt;(..., layers: myCustomLayers);
    /// var vae2 = new StandardVAE&lt;float&gt;(architecture: arch);
    ///
    /// // Custom encoder/decoder layers directly
    /// var vae3 = new StandardVAE&lt;float&gt;(
    ///     encoderLayers: myEncoderLayers,
    ///     decoderLayers: myDecoderLayers);
    /// </code>
    /// </para>
    /// </remarks>
    public StandardVAE(
        NeuralNetworkArchitecture<T>? architecture = null,
        int inputChannels = 3,
        int latentChannels = 4,
        int baseChannels = 128,
        int[]? channelMultipliers = null,
        int numResBlocksPerLevel = 2,
        double? latentScaleFactor = null,
        List<ILayer<T>>? encoderLayers = null,
        List<ILayer<T>>? decoderLayers = null,
        ILossFunction<T>? lossFunction = null,
        int? seed = null)
        : base(lossFunction, seed)
    {
        _architecture = architecture;
        _inputChannels = inputChannels;
        _latentChannels = latentChannels;
        _baseChannels = baseChannels;
        // Copied, so a caller that later edits its array cannot change the architecture this VAE reports and serializes.
        _channelMultipliers = channelMultipliers is null ? new[] { 1, 2, 4, 4 } : (int[])channelMultipliers.Clone();
        _numResBlocksPerLevel = numResBlocksPerLevel;
        _latentScaleFactor = latentScaleFactor ?? SD_LATENT_SCALE;

        // Calculate downsampling factor (2^numLevels where numLevels = multipliers.Length)
        _downsampleFactor = (int)Math.Pow(2, _channelMultipliers.Length - 1);
        _numEncoderBlocks = _channelMultipliers.Length * numResBlocksPerLevel;
        _numDecoderBlocks = _channelMultipliers.Length * numResBlocksPerLevel;

        _encoderLayers = new List<ILayer<T>>();
        _decoderLayers = new List<ILayer<T>>();

        bool hasCustomLayers =
            encoderLayers is { Count: > 0 } &&
            decoderLayers is { Count: > 0 };
        bool hasCustomArchitecture = architecture?.Layers is { Count: > 0 };

        if (hasCustomLayers || hasCustomArchitecture)
        {
            InitializeLayers(architecture, encoderLayers, decoderLayers);
            return;
        }

        // Default: diffusers' AutoencoderKL (Rombach et al. 2022) at these sizes. Stable Diffusion's VAE is
        // block_out_channels [128, 256, 512, 512], layers_per_block 2, norm_num_groups 32.
        if (inputChannels <= 0) throw new ArgumentOutOfRangeException(nameof(inputChannels));
        if (latentChannels <= 0) throw new ArgumentOutOfRangeException(nameof(latentChannels));
        if (baseChannels <= 0) throw new ArgumentOutOfRangeException(nameof(baseChannels));
        if (numResBlocksPerLevel <= 0) throw new ArgumentOutOfRangeException(nameof(numResBlocksPerLevel));
        if (_channelMultipliers.Length == 0)
            throw new ArgumentException("At least one level is required.", nameof(channelMultipliers));
        var widths = new int[_channelMultipliers.Length];
        for (int i = 0; i < widths.Length; i++)
        {
            if (_channelMultipliers[i] <= 0)
                throw new ArgumentOutOfRangeException(nameof(channelMultipliers), "Every multiplier must be positive.");
            widths[i] = baseChannels * _channelMultipliers[i];
        }

        int groups = GroupCount(widths);
        _klEncoder = new KlEncoder<T>(inputChannels, latentChannels, widths, numResBlocksPerLevel, groups);
        _klQuantConv = new KlConv2d<T>(2 * latentChannels, 2 * latentChannels, 1);
        _klPostQuantConv = new KlConv2d<T>(latentChannels, latentChannels, 1);
        _klDecoder = new KlDecoder<T>(latentChannels, inputChannels, widths, numResBlocksPerLevel, groups);
    }

    /// <summary>
    /// The GroupNorm group count: diffusers' 32 when every width divides into 32 groups (every Stable Diffusion
    /// configuration), else the largest count below 32 that divides them all, so a reduced test-scale VAE still builds.
    /// </summary>
    /// <summary>
    /// Loads a diffusers <c>AutoencoderKL</c> state dict of this configuration. Stable Diffusion 1.x's file names its attention
    /// projections as older versions did.
    /// </summary>
    /// <exception cref="NotSupportedException">This VAE has layers of the caller's own.</exception>
    internal void LoadDiffusersWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (_klEncoder is null || _klQuantConv is null || _klPostQuantConv is null || _klDecoder is null)
            throw new NotSupportedException("A VAE with custom layers has no published weights to load.");
        KlModule<T>.Load(
            _klEncoder.NamedTensors("encoder")
                .Concat(_klQuantConv.NamedTensors("quant_conv"))
                .Concat(_klPostQuantConv.NamedTensors("post_quant_conv"))
                .Concat(_klDecoder.NamedTensors("decoder")),
            source.WithNames(name => source.Contains(name) ? name : OlderAttentionName(name)));
        InvalidateVAECompiledPlans();
    }

    private static string OlderAttentionName(string name) => name
        .Replace(".to_q.", ".query.").Replace(".to_k.", ".key.").Replace(".to_v.", ".value.").Replace(".to_out.0.", ".proj_attn.");

    /// <summary>The groups of this VAE's normalizations.</summary>
    internal int NormalizationGroups => GroupCount(_channelMultipliers.Select(multiplier => _baseChannels * multiplier).ToArray());

    private static int GroupCount(int[] widths)
    {
        for (int groups = 32; groups > 1; groups--)
        {
            if (widths.All(width => width % groups == 0)) return groups;
        }
        return 1;
    }

    [MemberNotNull(nameof(_encoderLayers), nameof(_decoderLayers))]
    private void EnsureLayersInitialized()
    {
        if (!_layersInitialized)
        {
            InitializeLayers(_architecture, null, null);
        }

        if (_encoderLayers is null || _decoderLayers is null)
        {
            throw new InvalidOperationException("VAE layer initialization completed without encoder and decoder layers.");
        }
    }

    /// <summary>
    /// Initializes encoder and decoder layers, using custom layers from the user
    /// if provided or creating industry-standard layers from the Stable Diffusion paper.
    /// </summary>
    /// <param name="architecture">Optional architecture with custom layers.</param>
    /// <param name="customEncoderLayers">Optional custom encoder layers.</param>
    /// <param name="customDecoderLayers">Optional custom decoder layers.</param>
    /// <remarks>
    /// <para>
    /// Layer resolution order:
    /// 1. If custom encoder/decoder layers are provided directly, use those
    /// 2. If a NeuralNetworkArchitecture with layers is provided, use those for the encoder
    /// 3. Otherwise, create industry-standard layers from the Stable Diffusion VAE paper
    ///
    /// When default layers are created, the architecture follows:
    /// - Encoder: InputConv -> [ResBlock + Downsample] per level -> MeanConv + LogVarConv -> QuantConv
    /// - Decoder: PostQuantConv -> [ResBlock + Upsample] per level -> OutputConv
    ///
    /// The default configuration matches the Stable Diffusion 1.5 VAE:
    /// - Base channels: 128, multipliers [1, 2, 4, 4]
    /// - 2 ResBlocks per level with GroupNorm and SiLU activation
    /// - Strided convolution for downsampling, transposed convolution for upsampling
    /// </para>
    /// </remarks>
    private void InitializeLayers(
        NeuralNetworkArchitecture<T>? architecture,
        List<ILayer<T>>? customEncoderLayers,
        List<ILayer<T>>? customDecoderLayers)
    {
        if (_layersInitialized)
        {
            return;
        }

        // Priority 1: Use custom encoder/decoder layers passed directly
        if (customEncoderLayers != null && customEncoderLayers.Count > 0 &&
            customDecoderLayers != null && customDecoderLayers.Count > 0)
        {
            _encoderLayers = new List<ILayer<T>>(customEncoderLayers);
            _decoderLayers = new List<ILayer<T>>(customDecoderLayers);
            _layersInitialized = true;
            return;
        }

        // Priority 2: Use layers from NeuralNetworkArchitecture
        if (architecture?.Layers != null && architecture.Layers.Count > 0)
        {
            // Architecture layers are used as encoder; decoder is auto-created
            _encoderLayers = new List<ILayer<T>>(architecture.Layers);
            _decoderLayers = new List<ILayer<T>>();
            AssignDecoderLayers();
            _layersInitialized = true;
            return;
        }

        // Priority 3: Create industry-standard layers via LayerHelper
        _encoderLayers = new List<ILayer<T>>();
        _decoderLayers = new List<ILayer<T>>();
        AssignEncoderLayers();
        AssignDecoderLayers();
        _layersInitialized = true;
    }

    /// <summary>
    /// Assigns encoder layers from LayerHelper, extracting special layers by position.
    /// </summary>
    private void AssignEncoderLayers()
    {
        var allEncoderLayers = LayerHelper<T>.CreateStandardVAEEncoderLayers(
            _inputChannels, _latentChannels, _baseChannels,
            _channelMultipliers, _numResBlocksPerLevel).ToList();

        // First layer is the input convolution
        _inputConv = (ConvolutionalLayer<T>)allEncoderLayers[0];

        // Last 3 layers are latent projections: MeanConv, LogVarConv, QuantConv
        _quantConv = (ConvolutionalLayer<T>)allEncoderLayers[^1];
        _logVarConv = (ConvolutionalLayer<T>)allEncoderLayers[^2];
        _meanConv = (ConvolutionalLayer<T>)allEncoderLayers[^3];

        // Middle layers are the encoder ResBlocks and downsamples
        _encoderLayers = allEncoderLayers.GetRange(1, allEncoderLayers.Count - 4);
    }

    /// <summary>
    /// Assigns decoder layers from LayerHelper, extracting special layers by position.
    /// </summary>
    private void AssignDecoderLayers()
    {
        var allDecoderLayers = LayerHelper<T>.CreateStandardVAEDecoderLayers(
            _inputChannels, _latentChannels, _baseChannels,
            _channelMultipliers, _numResBlocksPerLevel).ToList();

        // First layer is the post-quant convolution
        _postQuantConv = (ConvolutionalLayer<T>)allDecoderLayers[0];

        // Last layer is the output convolution
        _outputConv = (ConvolutionalLayer<T>)allDecoderLayers[^1];

        // Middle layers are the decoder ResBlocks and upsamples
        _decoderLayers = allDecoderLayers.GetRange(1, allDecoderLayers.Count - 2);
    }

    /// <inheritdoc />
    public override Tensor<T> Encode(Tensor<T> image, bool sampleMode = true)
    {
        if (_klEncoder is not null)
        {
            var (klMean, klLogVar) = EncodeWithDistribution(image);
            return sampleMode ? Sample(klMean, klLogVar) : klMean;
        }

        EnsureLayersInitialized();
        if (!LayerBase<T>.IsInferringShapes) _preserveMaterializedParameters = true;
        var (mean, logVar) = EncodeWithDistribution(image);

        if (sampleMode)
        {
            return Sample(mean, logVar);
        }

        return mean;
    }

    /// <inheritdoc />
    public override (Tensor<T> Mean, Tensor<T> LogVariance) EncodeWithDistribution(Tensor<T> image)
    {
        if (_klEncoder is not null && _klQuantConv is not null)
        {
            if (image is null) throw new ArgumentNullException(nameof(image));
            if (image.Rank != 4 || image.Shape[1] != _inputChannels)
                throw new ArgumentException(
                    $"Expected [batch, {_inputChannels}, height, width]; got [{string.Join(", ", image.Shape)}].", nameof(image));
            // The encoder's conv_out gives the posterior's mean and log-variance stacked on the channels, then quant_conv.
            // The moments are one tensor, so repeated same-shape encodes replay the compiled plan (#1272); splitting
            // and caching the posterior stay outside it. Under a gradient tape EncodeCompiled runs eagerly.
            var encoder = _klEncoder;
            var quantConv = _klQuantConv;
            var moments = EncodeCompiled(image, input => quantConv.Forward(encoder.Forward(input)));
            var shape = moments.Shape;
            var klMean = Engine.TensorSlice(moments, new[] { 0, 0, 0, 0 }, new[] { shape[0], _latentChannels, shape[2], shape[3] });
            var klLogVar = Engine.TensorClamp(
                Engine.TensorSlice(moments, new[] { 0, _latentChannels, 0, 0 }, new[] { shape[0], _latentChannels, shape[2], shape[3] }),
                NumOps.FromDouble(MinLogVariance), NumOps.FromDouble(MaxLogVariance));
            _cachedMean = klMean;
            _cachedLogVar = klLogVar;
            return (klMean, klLogVar);
        }

        EnsureLayersInitialized();
        if (_inputConv == null || _meanConv == null || _logVarConv == null || _quantConv == null)
        {
            throw new InvalidOperationException("Encoder layers not initialized.");
        }

        // The encode path produces TWO outputs (mean + logVar) but the compile
        // host's single-output Predict surface fits only one tensor. Route the
        // shared backbone (input conv + encoder blocks) through the compile
        // cache and run the divergent (mean, logVar, quant) tail eagerly. The
        // backbone is what dominates the encode forward — multi-second on
        // 512×512 input — so caching just the backbone captures the bulk of
        // the speedup. (#1272 W1.)
        var x = EncodeCompiled(image, input =>
        {
            var y = _inputConv.Forward(input);
            foreach (var layer in _encoderLayers)
                y = layer.Forward(y);
            return y;
        });

        // Project to mean and log variance (divergent tail, runs eagerly)
        var mean = _meanConv.Forward(x);
        var logVar = _logVarConv.Forward(x);

        // Cache for potential backward pass
        _cachedMean = mean;
        _cachedLogVar = logVar;

        // Apply quant conv and return
        mean = _quantConv.Forward(mean);

        return (mean, logVar);
    }

    /// <inheritdoc />
    public override Tensor<T> Decode(Tensor<T> latent)
    {
        if (latent is null) throw new ArgumentNullException(nameof(latent));
        if (_klDecoder is not null && _klPostQuantConv is not null)
        {
            if (latent.Rank != 4 || latent.Shape[1] != _latentChannels)
                throw new ArgumentException(
                    $"Expected [batch, {_latentChannels}, height, width]; got [{string.Join(", ", latent.Shape)}].", nameof(latent));
            var decoder = _klDecoder;
            var postQuantConv = _klPostQuantConv;
            // Every denoising step decodes at the same latent shape, so later calls replay a compiled plan (#1272).
            return DecodeCompiled(latent, z => decoder.Forward(postQuantConv.Forward(z)));
        }

        // The post-quant convolution reads LatentChannels channels. It is lazy, so without this check a latent of
        // another width would silently size it to that width: the decode would not be of anything this VAE was
        // built for, and the parameter count would change under the model (breaking Serialize/Deserialize).
        if (latent.Rank == 4 && latent.Shape[1] != _latentChannels)
            throw new ArgumentException(
                $"This VAE decodes {_latentChannels}-channel latents; got {latent.Shape[1]} channels "
                + $"(shape [{string.Join(", ", latent.Shape.ToArray())}]).", nameof(latent));
        EnsureLayersInitialized();
        if (!LayerBase<T>.IsInferringShapes) _preserveMaterializedParameters = true;
        if (_postQuantConv == null || _outputConv == null)
        {
            throw new InvalidOperationException("Decoder layers not initialized.");
        }

        // Route the decoder body through the inherited compile host so the
        // second + Nth call at the same latent shape (every step of an SDXL
        // generation that decodes once at the end at the same
        // [B, latentChannels, H/8, W/8]) replays a cached compiled plan
        // instead of re-tracing the entire ResBlock + Conv stack. (#1272 W1.)
        return DecodeCompiled(latent, z =>
        {
            // Post-quant convolution
            var x = _postQuantConv.Forward(z);

            // Apply decoder blocks
            foreach (var layer in _decoderLayers)
            {
                x = layer.Forward(x);
            }

            // Output convolution
            x = _outputConv.Forward(x);

            return x;
        });
    }

    /// <summary>
    /// Encodes an image and applies latent scaling for use in diffusion.
    /// </summary>
    /// <param name="image">The input image tensor.</param>
    /// <param name="sampleMode">Whether to sample from the distribution.</param>
    /// <returns>Scaled latent representation.</returns>
    public Tensor<T> EncodeForDiffusion(Tensor<T> image, bool sampleMode = true)
    {
        var latent = Encode(image, sampleMode);
        return ScaleLatent(latent);
    }

    /// <summary>
    /// Decodes a diffusion latent back to image space.
    /// </summary>
    /// <param name="latent">The latent from diffusion (already scaled).</param>
    /// <returns>The decoded image.</returns>
    public Tensor<T> DecodeFromDiffusion(Tensor<T> latent)
    {
        var unscaled = UnscaleLatent(latent);
        return Decode(unscaled);
    }

    /// <summary>
    /// Computes the VAE loss (reconstruction + KL divergence).
    /// </summary>
    /// <param name="image">Original input image.</param>
    /// <param name="reconstruction">Reconstructed image.</param>
    /// <param name="klWeight">Weight for KL divergence term (default: 1e-6).</param>
    /// <returns>Combined loss value.</returns>
    public T ComputeVAELoss(Tensor<T> image, Tensor<T> reconstruction, double klWeight = 1e-6)
    {
        // Reconstruction loss
        var reconLoss = LossFunction.CalculateLoss(reconstruction.ToVector(), image.ToVector());

        // KL divergence loss (if we have cached distribution)
        if (_cachedMean != null && _cachedLogVar != null)
        {
            var klLoss = ComputeKLDivergence(_cachedMean, _cachedLogVar);
            var weightedKL = NumOps.Multiply(klLoss, NumOps.FromDouble(klWeight));
            return NumOps.Add(reconLoss, weightedKL);
        }

        return reconLoss;
    }

    #region Layer Factory Methods
    // Layer creation has been moved to LayerHelper<T>.CreateStandardVAEEncoderLayers()
    // and LayerHelper<T>.CreateStandardVAEDecoderLayers() following the golden pattern.
    #endregion

    #region Parameter Management


    private static void AddLayerCount(ref long count, ILayer<T>? layer)
    {
        if (layer != null) count += (int)layer.ParameterCount;
    }

    private IEnumerable<ILayer<T>?> EnumerateAllLayers()
    {
        yield return _inputConv;

        foreach (var layer in _encoderLayers)
            yield return layer;

        yield return _meanConv;
        yield return _logVarConv;
        yield return _quantConv;
        yield return _postQuantConv;

        foreach (var layer in _decoderLayers)
            yield return layer;

        yield return _outputConv;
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
        int copyCount = Math.Max(0, Math.Min(layerParams.Length, parameters.Length - index));
        parameters.AsSpan().Slice(index, copyCount).CopyTo(newParams.AsWritableSpan());
        index += copyCount;
        layer.SetParameters(newParams);
    }

    #endregion

    #region ICloneable Implementation

    private long GetMaterializedParameterCount()
    {
        long count = 0;
        foreach (var parameter in EnumerateMaterializedModelParameters())
            count = checked(count + parameter.Length);
        return count;
    }

    private void CopyMaterializedParametersTo(StandardVAE<T> clone)
    {
        using var source = EnumerateMaterializedModelParameters().GetEnumerator();
        using var target = clone.EnumerateMaterializedModelParameters().GetEnumerator();

        while (source.MoveNext())
        {
            if (!target.MoveNext())
            {
                throw new InvalidOperationException(
                    "Clone has fewer materialized tensors than the source VAE. " +
                    "Architectures may differ or a lazy tensor was materialized without " +
                    "marking runtime state.");
            }

            CopyTensorData(source.Current, target.Current);
        }

        if (target.MoveNext())
        {
            throw new InvalidOperationException(
                "Clone has more materialized tensors than the source VAE. " +
                "Architectures may differ.");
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
    /// Runs one dummy Encode + Decode pass through the network at a
    /// small spatial size so every lazy layer resolves its weight
    /// shapes. Used by <see cref="Clone"/> to make the clone's layer
    /// parameter counts match the original's before
    /// <see cref="SetParameters"/> copies weights across.
    /// </summary>
    /// <remarks>
    /// Dummy spatial size = <c>2 ^ (channelMultipliers.Length - 1)</c>
    /// — just enough for every downsampling level to produce a ≥ 1×1
    /// feature map without aliasing. Spatial dim only affects activation
    /// shapes, not weight shapes (Conv kernels are translation-
    /// invariant), so any size works as long as the conv stack doesn't
    /// underflow.
    /// </remarks>
    [Scratch]
    private bool _lazyShapesResolved;

    [Scratch]
    private bool _shapesResolvedViaForward;

    /// <summary>
    /// Resolves every lazy encoder and decoder shape through the real VAE topology without allocating
    /// parameter storage. Parameter manifests call this path; explicit value reads continue to use
    /// <see cref="TriggerLazyShapeResolution"/> and therefore materialize the same resolved shapes.
    /// </summary>
    private void ResolveShapesViaForward()
    {
        // The KL blocks declare their shapes at construction.
        if (_klEncoder is not null) return;
        EnsureLayersInitialized();
        if (_shapesResolvedViaForward) return;
        _shapesResolvedViaForward = true;

        int downsamples = _channelMultipliers.Length - 1;
        int dummySpatial = 1 << Math.Max(downsamples, 1);
        var dummyImage = new Tensor<T>(new[] { 1, _inputChannels, dummySpatial, dummySpatial });
        LayerBase<T>.RunShapeInference(() =>
        {
            var dummyLatent = Encode(dummyImage, sampleMode: false);
            _ = Decode(dummyLatent);
        });
    }

    internal void TriggerLazyShapeResolution()
    {
        if (_klEncoder is not null) return;
        EnsureLayersInitialized();
        // Idempotent: one tiny encode+decode resolves every lazy layer's weight
        // shapes (channel-based, so a minimal spatial extent suffices); shapes
        // never change afterwards. Guard set before the forward to block
        // re-entrant parameter access during resolution. Without this, the VAE's
        // GetParameters / SetParameters / ParameterCount disagreed pre-forward
        // (lazy layers reported architectural ParameterCount but an empty
        // GetParameters() vector), which propagated to every latent diffusion
        // model's ParameterCount == GetParameters().Length contract (SD1.5, SDXL,
        // TripoSR, …) since those sum _unet + _vae.
        if (_lazyShapesResolved) return;
        _lazyShapesResolved = true;
        int downsamples = _channelMultipliers.Length - 1;
        int dummySpatial = 1 << Math.Max(downsamples, 1);
        var dummyImage = new Tensor<T>(new[] { 1, _inputChannels, dummySpatial, dummySpatial });
        var dummyLatent = Encode(dummyImage, sampleMode: false);
        _ = Decode(dummyLatent);
    }

    #endregion

    #region Layer-Level Backpropagation

    /// <inheritdoc />
    protected override Vector<T> GetParameterGradients()
    {
        if (_klEncoder is not null)
            throw new NotSupportedException($"{GetType().Name} computes its gradients on the tape; it keeps no per-layer gradients.");

        var gradients = new List<T>();

        AddLayerGradients(gradients, _inputConv);
        foreach (var layer in _encoderLayers)
            AddLayerGradients(gradients, layer);
        AddLayerGradients(gradients, _meanConv);
        AddLayerGradients(gradients, _logVarConv);
        AddLayerGradients(gradients, _quantConv);
        AddLayerGradients(gradients, _postQuantConv);
        foreach (var layer in _decoderLayers)
            AddLayerGradients(gradients, layer);
        AddLayerGradients(gradients, _outputConv);

        return new Vector<T>(gradients.ToArray());
    }

    private static void AddLayerGradients(List<T> gradients, ILayer<T>? layer)
    {
        if (layer == null) return;
        var g = layer.GetParameterGradients();
        gradients.AddRange(g);
    }

    #endregion
    /// <inheritdoc />
    /// <remarks>
    /// This concrete VAE does not implement layer-level backprop yet, so the
    /// exact-gradient path is unsupported. The base class catches this and falls
    /// through to SPSA in ComputeGradients.
    /// </remarks>
    protected override void BackpropagateLossGradient(Tensor<T> lossGradient)
    {
        throw new NotSupportedException(
            $"{GetType().Name}: layer-level BackpropagateLossGradient is not " +
            "implemented. ComputeGradients will fall through to SPSA.");
    }

}
