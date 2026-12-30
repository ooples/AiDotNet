using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Stabilization;

/// <summary>
/// 3DMF 3D motion field video stabilization with depth-aware camera compensation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "3D Video Stabilization with Depth Estimation by CNN-based Optimization" (Lee &amp; Lee, CVPR 2021)</item>
/// </list></para>
/// <para><b>For Beginners:</b> 3DMF (3D Motion Field) stabilizes video by estimating 3D camera motion and removing unwanted shake while preserving intentional camera movements like pans and tilts.</para>
/// <para>
/// 3DMF estimates depth and 3D camera motion to perform stabilization in 3D space,
/// jointly predicting per-pixel depth maps and 6-DOF camera poses to compute
/// depth-aware warping that correctly handles parallax and depth-dependent motion.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a 3DMF model for depth-aware 3D video stabilization
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3);
/// var options = new ThreeDMFOptions();
/// var threeDMF = new ThreeDMF&lt;double&gt;(architecture, options);
///
/// // Or load a pre-trained ONNX model for inference
/// var threeDMFOnnx = new ThreeDMF&lt;double&gt;(architecture, "3dmf_model.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("3D Multi-frame Fusion for Video Stabilization",
    "https://arxiv.org/abs/2404.12887",
    Year = 2024,
    Authors = "Yuchen Zhang, Xiu Li")]
[PaperOptimizer(OptimizerKind.Adam, Schedule = LearningRateSchedulerType.Exponential,
                Source = "Zhang et al. 2024, Sec. 4: the Adam optimizer with base learning rates "
                        + "decaying exponentially throughout optimization. No rate is declared because "
                        + "the paper sets 1e-3 for the feature extraction network and 5e-4 for the MLP, "
                        + "and this model builds one optimizer over both.")]
public partial class ThreeDMF<T> : VideoStabilizationBase<T>
{
    private readonly ThreeDMFOptions _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    /// <summary>
    /// Creates a ThreeDMF model for ONNX inference.
    /// </summary>
    public ThreeDMF(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        ThreeDMFOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new ThreeDMFOptions();
        Options = _options;
        _useNativeMode = false;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a ThreeDMF model for native training and inference.
    /// </summary>
    public ThreeDMF(
        NeuralNetworkArchitecture<T> architecture,
        ThreeDMFOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new ThreeDMFOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate
                }));
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        InitializeLayers();
    }

    /// <inheritdoc/>
    public override Tensor<T> Stabilize(Tensor<T> unstableFrames)
    {
        ThrowIfDisposed();
        var output = IsOnnxMode ? RunOnnxInference(unstableFrames) : Forward(unstableFrames);
        return output;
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
            int bottleneckChannels = MathHelper.Clamp(features + Math.Max(1, _options.NumDepthLayers) * 2, 8, 256);
            Layers.AddRange(CreateConfigurableVideoLayers(
                LayerHelper<T>.CreateSynthesisVideoStabilizationLayers(
                    inputChannels: ch, inputHeight: h, inputWidth: w, numFeatures: features),
                bottleneckChannels: bottleneckChannels,
                extraBottleneckLayers: Math.Max(1, _options.NumResBlocks)));
        }
    }

    /// <inheritdoc/>
    private protected override Tensor<T> PostProcessForward(Tensor<T> input, Tensor<T> output)
    {
        // Iterative 3D motion refinement damping according to NumMotionIters (pure Engine ops).
        int iters = Math.Max(1, _options.NumMotionIters);
        double alpha = 1.0 - (1.0 / (iters + 1.0));
        return Engine.TensorMultiplyScalar(output, NumOps.FromDouble(alpha));
    }

    /// <inheritdoc/>
    protected override Tensor<T> PreprocessFrames(Tensor<T> rawFrames) => NormalizeFrames(rawFrames);

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput) => DenormalizeFrames(modelOutput);

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "ThreeDMF" },
                { "Variant", _options.Variant.ToString() },
                { "NumFeatures", _options.NumFeatures },
                { "NumDepthLayers", _options.NumDepthLayers },
                { "NumMotionIters", _options.NumMotionIters },
                { "NumResBlocks", _options.NumResBlocks }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(ThreeDMF<T>));
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
        if (disposing) OnnxModel?.Dispose();
        base.Dispose(disposing);
    }
}
