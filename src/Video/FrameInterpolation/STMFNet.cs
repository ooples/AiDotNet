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
/// STMFNet: spatio-temporal multi-flow network for video frame interpolation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// STMFNet (2022) uses multiple optical flows in spatio-temporal space:
/// - Multi-flow estimation: estimates multiple (typically 4) optical flow fields, each capturing
///   different motion hypotheses for ambiguous regions
/// - Spatio-temporal feature volume: constructs a 4D feature volume from input frames and all
///   estimated flow fields, capturing the full motion context
/// - Flow selection network: selects the best flow hypothesis for each pixel by comparing
///   warped features from each flow field
/// - Residual refinement: after flow-based warping, corrects remaining artifacts using the
///   multi-flow feature volume as context
/// </para>
/// <para>
/// <b>For Beginners:</b> STMFNet makes multiple motion guesses (flows) and picks the best one
/// for each part of the image. This handles tricky areas like object boundaries much better
/// than methods that make only one motion guess.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputHeight: 128, inputWidth: 128, inputDepth: 3);
/// var model = new STMFNet&lt;float&gt;(arch, "stmfnet.onnx");
/// var midFrame = model.Interpolate(frame0, frame1, t: 0.5);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "STMFNet: Spatio-Temporal Multi-Flow Network for Video Frame Interpolation" (2022)
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.FrameInterpolation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("STMFNet: Spatio-Temporal Multi-Flow Network for Video Frame Interpolation",
    "https://arxiv.org/abs/2111.15483",
    Year = 2022,
    Authors = "Duolikun Danier, Fan Zhang, David Bull")]
[PaperOptimizer(OptimizerKind.Adamax, LearningRate = 0.001, Beta1 = 0.9, Beta2 = 0.999,
                DecayRate = 0.5, StepSize = 5,
                Schedule = LearningRateSchedulerType.ReduceOnPlateau,
                Source = "Danier et al. 2022, Sec. 4: the AdaMax optimizer with beta1 0.9 and beta2 "
                        + "0.999, a learning rate of 0.001 reduced by a factor of 0.5 whenever "
                        + "validation performance stops improving for 5 epochs: the plateau schedule's patience. "
                        + "Training does not stop early; it runs 60 epochs, then 10 more with the flow estimator unfrozen.")]
public partial class STMFNet<T> : FrameInterpolationBase<T>
{
    #region Fields

    private readonly STMFNetOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region Constructors

    /// <summary>Creates an STMFNet model in ONNX inference mode.</summary>
    public STMFNet(NeuralNetworkArchitecture<T> architecture, string modelPath, STMFNetOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        _options = options ?? new STMFNetOptions();
        Options = _options;
        _useNativeMode = false;
        SupportsArbitraryTimestep = false;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates an STMFNet model in native training mode.</summary>
    public STMFNet(NeuralNetworkArchitecture<T> architecture, STMFNetOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new STMFNetOptions();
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
        SupportsArbitraryTimestep = false;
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
        if (!SupportsArbitraryTimestep && Math.Abs(t - 0.5) > 1e-6)
            throw new NotSupportedException("STMFNet only supports midpoint interpolation (t=0.5).");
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
                features + Math.Max(1, _options.NumPyramidLevels) * 4 + Math.Max(1, _options.NumFlowHypotheses) * 2,
                8, 256);
            int extraLayers = Math.Max(1, _options.NumFusionBlocks) + Math.Max(1, _options.NumRefineBlocks);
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
            Name = _useNativeMode ? "STMFNet-Native" : "STMFNet-ONNX",
            Description = $"STMFNet {_options.Variant} spatio-temporal multi-flow interpolation (2022)",
            Complexity = _options.NumFlowHypotheses * _options.NumFusionBlocks
        };
        m.AdditionalInfo["Variant"] = _options.Variant.ToString();
        m.AdditionalInfo["NumFeatures"] = _options.NumFeatures.ToString();
        m.AdditionalInfo["NumFlowHypotheses"] = _options.NumFlowHypotheses.ToString();
        m.AdditionalInfo["NumFusionBlocks"] = _options.NumFusionBlocks.ToString();
        m.AdditionalInfo["NumRefineBlocks"] = _options.NumRefineBlocks.ToString();
        m.AdditionalInfo["NumPyramidLevels"] = _options.NumPyramidLevels.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(STMFNet<T>));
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
