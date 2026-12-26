using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Enhancement;

/// <summary>
/// VideoGigaGAN: towards detail-rich video super-resolution with large-scale GAN.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// VideoGigaGAN (Xu et al., CVPR 2025) is the first large-scale GAN for video SR:
/// - GigaGAN backbone: upscaled StyleGAN architecture with 1B+ parameters, generating
///   exceptional spatial detail in a single forward pass (faster than diffusion models)
/// - Feature propagation with anti-aliasing: temporal feature propagation uses anti-aliased
///   flow warping to prevent temporal aliasing artifacts that cause flickering
/// - High-frequency shuttle: a dedicated parallel pathway that extracts and preserves
///   genuine high-frequency details (edges, textures, text) from the input, preventing the
///   generator from hallucinating false details while maintaining real ones
/// - Temporal discriminator: a 3D discriminator evaluates both per-frame quality and
///   temporal consistency, penalizing flickering and motion artifacts
/// - Supports up to 8x upscaling with rich perceptual details
///
/// Native mode implements the paper's generator: a style-conditioned spatial backbone with
/// temporal inflation, anti-aliased flow-guided recurrent propagation, and the high-frequency
/// shuttle. ONNX mode remains available for importing published generator checkpoints.
/// </para>
/// <para>
/// <b>For Beginners:</b> VideoGigaGAN is like a very talented speed-painter. While
/// diffusion models gradually "develop" a high-res image from noise (slow but versatile),
/// VideoGigaGAN directly "paints" detail in one stroke -- much faster. A special "detail
/// shuttle" ensures real details are preserved and fake ones aren't invented, while
/// anti-aliasing prevents the annoying flickering between frames.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputHeight: 64, inputWidth: 64, inputDepth: 3);
/// var model = new VideoGigaGAN&lt;float&gt;(arch, "videogigagan.onnx");
/// var hrFrames = model.Upscale(lrFrames);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "VideoGigaGAN: Towards Detail-rich Video Super-Resolution"
/// (Xu et al., CVPR 2025)
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("VideoGigaGAN: Towards Detail-rich Video Super-Resolution",
    "https://arxiv.org/abs/2404.12388",
    Year = 2024,
    Authors = "Yiran Xu, Taesung Park, Richard Zhang, Yang Zhou, Eli Shechtman, Feng Liu, Jia-Bin Huang, Difan Liu")]
public partial class VideoGigaGAN<T> : VideoSuperResolutionBase<T>, ITrainingObjectiveProvider<T>
{
    #region Fields

    private readonly VideoGigaGANOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _discriminatorOptimizer;
    private VideoGigaGanLosses<T>? _losses;
    private LpipsHolder<T>? _lpipsNetwork;
    private Tensor<T>? _lastFake;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region Constructors

    /// <summary>Creates a VideoGigaGAN model in ONNX inference mode.</summary>
    public VideoGigaGAN(NeuralNetworkArchitecture<T> architecture, string modelPath, VideoGigaGANOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options = options ?? new VideoGigaGANOptions();
        Options = _options;
        _useNativeMode = false;
        ScaleFactor = _options.ScaleFactor;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates a VideoGigaGAN model in native training mode.</summary>
    public VideoGigaGAN(NeuralNetworkArchitecture<T> architecture, VideoGigaGANOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new VideoGigaGANOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer ?? PaperOptimizer();
        ScaleFactor = _options.ScaleFactor;
        InitializeLayers();
    }

    #endregion

    #region Losses and training

    private int FrameChannels => Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;

    // Sec. 4.1: "a fixed learning rate of 5e-5 for both generator and discriminator". The paper doesn't name the optimizer.
    private AdamWOptimizer<T, Tensor<T>, Tensor<T>> PaperOptimizer()
        => new(this, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            UseAdaptiveLearningRate = false
        });

    /// <summary>The paper's losses, with the discriminator they need.</summary>
    internal VideoGigaGanLosses<T> Losses => _losses ??= new VideoGigaGanLosses<T>(FrameChannels);

    private bool _reportedMissingLpips;

    /// <summary>
    /// Loads the network LPIPS compares with: torchvision's VGG16 ("features.N") and the linear weights of
    /// richzhang/PerceptualSimilarity, lpips/weights/v0.1/vgg.pth ("linK.model.1.weight"). Training adds the paper's LPIPS
    /// term from then on.
    /// </summary>
    internal void LoadLpips(AiDotNet.ModelLoading.TorchTensorSource weights)
    {
        if (FrameChannels != 3) throw new NotSupportedException("LPIPS compares RGB frames.");
        var lpips = new LpipsVgg16<T>();
        lpips.Load(weights);
        _lpipsNetwork = new LpipsHolder<T>(lpips);
    }

    // On an untrained network the term would pull the frames towards features that mean nothing, at half the weight of the
    // Charbonnier loss, so it is left out until the released weights are loaded.
    private LpipsVgg16<T>? Lpips(bool report)
    {
        if (_options.PerceptualWeight <= 0) return null;
        if (_lpipsNetwork is { } loaded) return loaded.Network;
        if (report && !_reportedMissingLpips)
        {
            _reportedMissingLpips = true;
            System.Diagnostics.Trace.TraceWarning("[AiDotNet] VideoGigaGAN trains without the LPIPS term of its paper (weight "
                + $"{_options.PerceptualWeight}): LPIPS needs the released VGG16 and linear weights, and none are loaded.");
        }
        return null;
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // Files from before the discriminator existed lack this entry; they load and it starts fresh.
        state.Declare(nameof(VideoGigaGAN<T>) + ".Discriminator", () => _losses?.State, saved =>
        {
            if (saved is not null) Losses.State = saved;
        });
        state.Declare(nameof(VideoGigaGAN<T>) + ".Lpips", () => _lpipsNetwork?.Network.GetParameters(), saved =>
        {
            if (saved is null) return;
            var lpips = new LpipsVgg16<T>();
            lpips.SetParameters(saved);
            _lpipsNetwork = new LpipsHolder<T>(lpips);
        });
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Eq. 2 of the paper: the generator on the Charbonnier, LPIPS and GAN losses, then the discriminator on the GAN loss and
    /// R1. The paper doesn't give the order of the two steps.
    /// </remarks>
    protected override IReadOnlyList<TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (!_useNativeMode) return null;
        var losses = Losses;
        losses.Prepare();
        _discriminatorOptimizer ??= PaperOptimizer();
        var target = PreprocessFrames(expectedOutput);
        var lpips = Lpips(report: true);
        T generatorLoss = NumOps.Zero;
        _lastFake = null;
        return
        [
            new TrainingObjective<T>([input, target], data =>
            {
                var output = ForwardForTraining(data[0]);
                _lastFake = Engine.StopGradient(output);
                return Engine.TensorAdd(
                    losses.Reconstruction(output, data[1], lpips, _options.PerceptualWeight),
                    Engine.TensorMultiplyScalar(losses.Adversarial(output), NumOps.FromDouble(_options.GANWeight)));
            })
            {
                Optimizer = _optimizer,
                Parameters = () => TapeTrainingStep<T>.CollectParameters(Layers),
                EagerReason = "the discriminator it reads is trained by another step",
                OnLoss = loss => generatorLoss = loss,
            },
            new TrainingObjective<T>(
                () => [target, _lastFake ?? throw new InvalidOperationException("The generator step did not run.")],
                data => losses.Discriminator(data[0], data[1]))
            {
                Optimizer = _discriminatorOptimizer,
                Parameters = () => losses.DiscriminatorParameters,
                EagerReason = "R1 regularization differentiates a nested tape (createGraph: true)",
                // The model's loss is the generator's, though the discriminator steps last.
                OnLoss = _ => LastLoss = generatorLoss,
                AfterStep = () => _lastFake = null,
            },
        ];
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc/>
    /// <remarks>The reconstruction terms, without the GAN's, whose value depends on the discriminator of the moment.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var noGrad = new NoGradScope<T>();
        if (!_useNativeMode) return LossFunction.ComputeTapeLoss(Predict(input), target)[0];
        return Losses.Reconstruction(ForwardForTraining(input), PreprocessFrames(target), Lpips(report: false), _options.PerceptualWeight)[0];
    }

    #endregion

    #region Video Super-Resolution

    /// <inheritdoc />
    public override Tensor<T> Upscale(Tensor<T> lowResFrames)
    {
        ThrowIfDisposed();
        var preprocessed = PreprocessFrames(lowResFrames);
        var output = IsOnnxMode ? RunOnnxInference(preprocessed) : Forward(preprocessed);
        return PostprocessOutput(output);
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            int ch = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
            int h = Architecture.InputHeight > 0 ? Architecture.InputHeight : 64;
            int w = Architecture.InputWidth > 0 ? Architecture.InputWidth : 64;
            Layers.AddRange(LayerHelper<T>.CreateVideoGigaGANLayers(
                inputChannels: ch, inputHeight: h, inputWidth: w,
                numFeatures: _options.NumFeatures,
                numResBlocks: _options.NumResBlocks,
                numStyleLayers: _options.NumStyleLayers,
                scaleFactor: _options.ScaleFactor,
                flowPyramidLevels: _options.FlowPyramidLevels,
                hfShuttleWeight: _options.HFShuttleWeight));
        }
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Upscale(input);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => base.ForwardForTraining(PreprocessFrames(input));

    /// <inheritdoc />
    private protected override Tensor<T> PrepareTrainingTarget(Tensor<T> target) => PreprocessFrames(target);

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <summary>Frames are pixels on the 0-255 scale; the network divides them by 255.</summary>
    public override AiDotNet.NeuralNetworks.Layers.LayerInputDomain GetInputDomain(int[]? inputShape) => VideoPixelInputDomain.Value;

    /// <summary>The output frames come back on the same 0-255 scale.</summary>
    public override AiDotNet.NeuralNetworks.Layers.LayerInputDomain GetOutputDomain(int[]? outputShape) => VideoPixelInputDomain.Value;

    /// <inheritdoc />
    protected override Tensor<T> PreprocessFrames(Tensor<T> rawFrames) => NormalizeFrames(rawFrames);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput) => DenormalizeFrames(modelOutput);

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "VideoGigaGAN-Native" : "VideoGigaGAN-ONNX",
            Description = $"VideoGigaGAN {_options.Variant} large-scale GAN VSR (Xu et al., CVPR 2025)",
            Complexity = _options.NumResBlocks
        };
        m.AdditionalInfo["Variant"] = _options.Variant.ToString();
        m.AdditionalInfo["NumFeatures"] = _options.NumFeatures.ToString();
        m.AdditionalInfo["NumResBlocks"] = _options.NumResBlocks.ToString();
        m.AdditionalInfo["NumStyleLayers"] = _options.NumStyleLayers.ToString();
        m.AdditionalInfo["PerceptualWeight"] = _options.PerceptualWeight.ToString();
        m.AdditionalInfo["GANWeight"] = _options.GANWeight.ToString();
        m.AdditionalInfo["HFShuttleWeight"] = _options.HFShuttleWeight.ToString();
        m.AdditionalInfo["FlowPyramidLevels"] = _options.FlowPyramidLevels.ToString();
        m.AdditionalInfo["ScaleFactor"] = _options.ScaleFactor.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(VideoGigaGAN<T>));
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
