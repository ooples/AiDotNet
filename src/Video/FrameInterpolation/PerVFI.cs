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
/// PerVFI: perception-oriented video frame interpolation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// PerVFI (2024) uses perceptual quality optimization for frame interpolation:
/// - Perceptual loss hierarchy: uses a multi-scale perceptual loss computed from VGG/LPIPS
///   features, prioritizing visual quality over pixel-exact reconstruction
/// - Asymmetric distortion: applies different loss weights to different frequency bands,
///   penalizing structural errors more heavily than texture errors
/// - Perception-guided refinement: iteratively improves visual quality in regions where the
///   perceptual loss is highest using a refinement network with perceptual error maps
/// - Motion-aware perceptual attention: uses estimated motion magnitude to weight the perceptual
///   loss, applying stronger constraints in high-motion regions
/// </para>
/// <para>
/// <b>For Beginners:</b> PerVFI optimizes for what "looks good" rather than what's
/// mathematically closest, producing results that appear sharper and more natural.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputHeight: 128, inputWidth: 128, inputDepth: 3);
/// var model = new PerVFI&lt;float&gt;(arch, "pervfi.onnx");
/// var midFrame = model.Interpolate(frame0, frame1, t: 0.5);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "PerVFI: Perception-Oriented Video Frame Interpolation" (2024)
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.FrameInterpolation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("PerVFI: Perception-Oriented Video Frame Interpolation via Asymmetric Blending",
    "https://arxiv.org/abs/2404.06692",
    Year = 2024,
    Authors = "Guangyang Wu, Xin Tao, Changlin Li, Wenyi Wang, Xiaohong Liu, Qingqing Zheng")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 5e-4,
                Source = "Wu et al. 2024, Sec. 4: the ADAM optimizer with the default hyperparameter "
                        + "settings of Kingma and Ba and an initial learning rate of 5e-4.")]
public partial class PerVFI<T> : FrameInterpolationBase<T>
{
    #region Fields

    private readonly PerVFIOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region Constructors

    /// <summary>Creates a PerVFI model in ONNX inference mode.</summary>
    public PerVFI(NeuralNetworkArchitecture<T> architecture, string modelPath, PerVFIOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new PerVFIOptions();
        Options = _options;
        _useNativeMode = false;
        SupportsArbitraryTimestep = true;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates a PerVFI model in native training mode.</summary>
    public PerVFI(NeuralNetworkArchitecture<T> architecture, PerVFIOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new PerVFIOptions();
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
            int bottleneckChannels = MathHelper.Clamp(features + Math.Max(1, _options.NumFlowScales) * 4, 8, 256);
            Layers.AddRange(CreateConfigurableVideoLayers(
                LayerHelper<T>.CreateDefaultFrameInterpolationLayers(
                    inputChannels: ch, inputHeight: h, inputWidth: w,
                    numFeatures: features),
                bottleneckChannels: bottleneckChannels,
                extraBottleneckLayers: Math.Max(1, _options.NumResBlocks) + Math.Max(0, _options.NumRefinementIters - 1)));
        }
    }

    /// <inheritdoc />
    private protected override Tensor<T> PostProcessForward(Tensor<T> input, Tensor<T> output)
    {
        if (_options.PerceptualWeight <= 0.0 || output.Length == 0) return output;
        double alpha = Math.Min(0.25, 0.05 * _options.PerceptualWeight);
        var mean = Engine.ReduceMean(output, Enumerable.Range(0, output.Rank).ToArray(), keepDims: true);
        var detail = Engine.TensorSubtract(output, Engine.TensorBroadcastTo(mean, output._shape));
        return Engine.TensorAdd(output, Engine.TensorMultiplyScalar(detail, NumOps.FromDouble(alpha)));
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
            Name = _useNativeMode ? "PerVFI-Native" : "PerVFI-ONNX",
            Description = $"PerVFI {_options.Variant} perception-oriented interpolation (2024)",
            Complexity = _options.NumRefinementIters * _options.NumResBlocks
        };
        m.AdditionalInfo["Variant"] = _options.Variant.ToString();
        m.AdditionalInfo["NumFeatures"] = _options.NumFeatures.ToString();
        m.AdditionalInfo["NumRefinementIters"] = _options.NumRefinementIters.ToString();
        m.AdditionalInfo["NumFlowScales"] = _options.NumFlowScales.ToString();
        m.AdditionalInfo["NumResBlocks"] = _options.NumResBlocks.ToString();
        m.AdditionalInfo["PerceptualWeight"] = _options.PerceptualWeight.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(PerVFI<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
        base.Dispose(disposing);
    }

    #endregion
}
