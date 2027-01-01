using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.FrameInterpolation;

/// <summary>
/// VFIMamba state-space model for video frame interpolation with linear-complexity attention.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "VFIMamba: Video Frame Interpolation with State Space Models" (Zhang et al., NeurIPS 2024)</item>
/// </list></para>
/// <para>
/// VFIMamba is the first to apply Mamba (selective state space models) to frame interpolation:
/// - Selective state space: uses Mamba's selective scan mechanism instead of attention, achieving
///   linear complexity O(N) for processing frame features while maintaining global context,
///   enabling efficient processing of high-resolution frames
/// - Bidirectional scanning: scans frame features in both forward (left-to-right, top-to-bottom)
///   and backward directions, ensuring each pixel has full global context from all directions
/// - Cross-frame state propagation: the SSM state from one frame is propagated to condition
///   the processing of the other frame, enabling implicit motion correspondence without
///   explicit flow estimation
/// - Multi-scale Mamba blocks: hierarchical Mamba blocks at different spatial scales, capturing
///   both fine-grained texture details and coarse motion patterns
/// </para>
/// <para>
/// <b>For Beginners:</b> VFIMamba uses a new type of AI architecture called "Mamba" that can
/// process long sequences efficiently (unlike transformers which get slow with long inputs).
/// This means it can handle high-resolution frames without running out of memory, while still
/// understanding how every pixel relates to every other pixel.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a VFIMamba model for state-space based frame interpolation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3);
/// var options = new VFIMambaOptions();
/// var vfiMamba = new VFIMamba&lt;double&gt;(architecture, options);
///
/// // Or load a pre-trained ONNX model for inference
/// var vfiMambaOnnx = new VFIMamba&lt;double&gt;(architecture, "vfimamba_model.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.FrameInterpolation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("VFIMamba: Video Frame Interpolation with State Space Models",
    "https://arxiv.org/abs/2407.02315",
    Year = 2024,
    Authors = "Guozhen Zhang, Chunxu Liu, Yuhan Zhu, Limin Wang")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-4, Beta1 = 0.9, Beta2 = 0.999,
                WeightDecay = 1e-4, WarmupSteps = 2000, MinLearningRate = 2e-5,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Zhang et al. 2024, Sec. 4.1: AdamW with beta1 0.9, beta2 0.999 and a weight "
                        + "decay of 1e-4, warming up over 2,000 steps to 2e-4 and then cosine annealing "
                        + "over 300 epochs down to 2e-5.")]
public partial class VFIMamba<T> : FrameInterpolationBase<T>
{
    private readonly VFIMambaOptions _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    /// <summary>
    /// Creates a VFIMamba model for ONNX inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="modelPath">Path to the ONNX model file.</param>
    /// <param name="options">Optional configuration options.</param>
    public VFIMamba(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        VFIMambaOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new VFIMambaOptions();
        Options = _options;
        _useNativeMode = false;
        SupportsArbitraryTimestep = true;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a VFIMamba model for native training and inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Optional configuration options.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    public VFIMamba(
        NeuralNetworkArchitecture<T> architecture,
        VFIMambaOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new VFIMambaOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    WeightDecay = 1e-4,
                }));
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        SupportsArbitraryTimestep = true;
        InitializeLayers();
    }

    /// <inheritdoc/>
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

    /// <inheritdoc/>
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
            int h = Architecture.InputHeight > 0 ? Architecture.InputHeight : 128;
            int w = Architecture.InputWidth > 0 ? Architecture.InputWidth : 128;
            int features = ScaleFeaturesForVariant(_options.NumFeatures, _options.Variant);
            int bottleneckChannels = MathHelper.Clamp(
                (int)Math.Round(features * Math.Max(1.0, (double)_options.ExpansionFactor)) + Math.Max(1, _options.StateDim),
                8, 256);
            int extraLayers = Math.Max(1, _options.NumStages) + Math.Max(1, _options.NumMambaBlocks);
            Layers.AddRange(CreateConfigurableVideoLayers(
                LayerHelper<T>.CreateDefaultFrameInterpolationLayers(
                    inputChannels: ch, inputHeight: h, inputWidth: w,
                    numFeatures: features),
                bottleneckChannels: bottleneckChannels,
                extraBottleneckLayers: extraLayers));
        }
    }

    /// <inheritdoc/>
    // Identity pre/post-processing: the network trains on the raw layer stack (the tape path
    // does not call NormalizeFrames), and its sigmoid synthesis head already emits [0,1] frames.
    // Applying /255 + *255 only on the inference path was a train/eval scale mismatch that left
    // the evaluation loss huge and non-monotonic (MoreData_ShouldNotDegrade). Keep both identity.
    protected override Tensor<T> PreprocessFrames(Tensor<T> rawFrames) => rawFrames;

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput) => modelOutput;

    // UpdateParameters restated the base verbatim; ModelBase routes it to SetParameters.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "VFIMamba" },
                { "Variant", _options.Variant.ToString() },
                { "NumFeatures", _options.NumFeatures },
                { "NumMambaBlocks", _options.NumMambaBlocks },
                { "StateDim", _options.StateDim },
                { "ExpansionFactor", _options.ExpansionFactor },
                { "NumStages", _options.NumStages },
                { "Complexity", _options.NumMambaBlocks * _options.NumStages }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(VFIMamba<T>));
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
        if (disposing)
        {
            OnnxModel?.Dispose();
        }
        base.Dispose(disposing);
    }
}
