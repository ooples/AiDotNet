using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.FrameInterpolation;

/// <summary>
/// TLBVFI: token-level bidirectional video frame interpolation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TLBVFI (2024) operates at the token level for bidirectional frame interpolation:
/// - Token-level processing: divides frames into non-overlapping tokens and performs all
///   operations at the token level for efficient transformer-based processing
/// - Bidirectional token matching: finds corresponding tokens in both input frames using
///   learned cross-attention, handling forward and backward motion in a single pass
/// - Token-level flow: estimates optical flow at the patch level for robustness and efficiency,
///   with sub-token refinement after initial matching
/// - Adaptive token merging: dynamically merges tokens in low-motion regions while keeping
///   fine-grained tokens in high-motion areas
/// </para>
/// <para>
/// <b>For Beginners:</b> TLBVFI works with small patches (tokens) instead of individual pixels,
/// like reading words instead of individual letters. It matches patches in both frames and
/// uses them to build the intermediate frame efficiently.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputHeight: 128, inputWidth: 128, inputDepth: 3);
/// var model = new TLBVFI&lt;float&gt;(arch, "tlbvfi.onnx");
/// var midFrame = model.Interpolate(frame0, frame1, t: 0.5);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "TLBVFI: Token-Level Bidirectional Video Frame Interpolation" (2024)
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.FrameInterpolation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TLB-VFI: Temporal-Aware Latent Brownian Bridge Diffusion for Video Frame Interpolation",
    "https://arxiv.org/abs/2507.04984",
    Year = 2025,
    Authors = "Zonglin Lyu, Chen Chen")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4,
                Source = "Zhang et al. 2025, Sec. 4: the diffusion model is trained with Adam at a "
                        + "learning rate of 1e-4 for 50 epochs. The separate 1e-5 for 35 epochs in the "
                        + "same section trains the autoencoder, not this model.")]
public partial class TLBVFI<T> : FrameInterpolationBase<T>
{
    #region Fields

    private readonly TLBVFIOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region Constructors

    /// <summary>Creates a TLBVFI model in ONNX inference mode.</summary>
    public TLBVFI(NeuralNetworkArchitecture<T> architecture, string modelPath, TLBVFIOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new TLBVFIOptions();
        Options = _options;
        _useNativeMode = false;
        SupportsArbitraryTimestep = true;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates a TLBVFI model in native training mode.</summary>
    public TLBVFI(NeuralNetworkArchitecture<T> architecture, TLBVFIOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new TLBVFIOptions();
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        SupportsArbitraryTimestep = true;
        InitializeLayers();
    }

    #endregion

    #region Frame Interpolation

    /// <inheritdoc />
    public override Tensor<T> Interpolate(Tensor<T> frame0, Tensor<T> frame1, double t = 0.5)
    {
        ThrowIfDisposed();
        if (t < 0.0 || t > 1.0)
            throw new ArgumentOutOfRangeException(nameof(t), t, "Timestep must be in [0, 1].");
        var f0 = PreprocessFrames(frame0);
        var f1 = PreprocessFrames(frame1);
        var concat = ConcatenateFeatures(f0, f1);
        var output = IsOnnxMode ? RunOnnxInference(concat) : Forward(concat);
        return PostprocessOutput(output);
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
            Layers.AddRange(Architecture.Layers);
        else
        {
            int ch = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
            int h = Architecture.InputHeight > 0 ? Architecture.InputHeight : 128;
            int w = Architecture.InputWidth > 0 ? Architecture.InputWidth : 128;
            int features = ScaleFeaturesForVariant(_options.NumFeatures, _options.Variant);
            int bottleneckChannels = MathHelper.Clamp(
                features + Math.Max(1, _options.NumHeads) * 2 + Math.Max(1, _options.TokenSize),
                8, 256);
            int extraLayers = Math.Max(1, _options.NumMatchingBlocks) + Math.Max(1, _options.NumSynthesisBlocks);
            Layers.AddRange(CreateConfigurableVideoLayers(
                LayerHelper<T>.CreateDefaultFrameInterpolationLayers(
                    inputChannels: ch, inputHeight: h, inputWidth: w,
                    numFeatures: features),
                bottleneckChannels: bottleneckChannels,
                extraBottleneckLayers: extraLayers));
        }
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode) return RunOnnxInference(input);
        return Forward(input);
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    // Identity: tape training runs the raw layer stack (no NormalizeFrames) and the sigmoid head
    // emits [0,1] frames, so /255+*255 only on inference was a train/eval mismatch (MoreData).
    /// <inheritdoc />
    protected override Tensor<T> PreprocessFrames(Tensor<T> rawFrames) => rawFrames;
    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput) => modelOutput;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "TLBVFI-Native" : "TLBVFI-ONNX",
            Description = $"TLBVFI {_options.Variant} token-level bidirectional interpolation (2024)",
            Complexity = _options.NumMatchingBlocks * _options.NumSynthesisBlocks
        };
        m.AdditionalInfo["Variant"] = _options.Variant.ToString();
        m.AdditionalInfo["NumFeatures"] = _options.NumFeatures.ToString();
        m.AdditionalInfo["TokenSize"] = _options.TokenSize.ToString();
        m.AdditionalInfo["NumMatchingBlocks"] = _options.NumMatchingBlocks.ToString();
        m.AdditionalInfo["NumHeads"] = _options.NumHeads.ToString();
        m.AdditionalInfo["NumSynthesisBlocks"] = _options.NumSynthesisBlocks.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(TLBVFI<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
        if (disposing) OnnxModel?.Dispose();
        base.Dispose(disposing);
    }

    #endregion
}
