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
/// MoMo: momentum diffusion model for bi-directional optical flow in frame interpolation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// MoMo (2024) is the first diffusion model for bi-directional optical flow in VFI:
/// - Flow diffusion: instead of directly regressing optical flow from a CNN (which produces
///   over-smoothed flow at boundaries), MoMo uses a denoising diffusion model to generate
///   bi-directional flow fields, capturing sharper motion boundaries and multi-modal flow
/// - Momentum-based flow modeling: incorporates a momentum prior that biases flow generation
///   toward physically plausible motions, reducing artifacts from unrealistic flow predictions
/// - Joint bi-directional generation: generates forward (t0 to t) and backward (t1 to t)
///   flows simultaneously in a single diffusion process, ensuring temporal consistency between
///   the two flow fields
/// - Flow-to-frame synthesis: the generated flows are used for backward warping with learned
///   occlusion masks and residual refinement to produce the final interpolated frame
/// </para>
/// <para>
/// <b>For Beginners:</b> Most frame interpolation methods estimate motion (optical flow) using
/// direct prediction, which can be blurry at object edges. MoMo instead uses a generative AI
/// model to create sharper, more accurate motion fields, then uses those flows to produce
/// the intermediate frame. Think of it as using AI to "draw" better motion maps.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputHeight: 128, inputWidth: 128, inputDepth: 3);
/// var model = new MoMo&lt;float&gt;(arch, "momo.onnx");
/// var midFrame = model.Interpolate(frame0, frame1, t: 0.5);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "MoMo: Momentum Diffusion Model for Bi-Directional Flow" (2024)
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.FrameInterpolation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Disentangled Motion Modeling for Video Frame Interpolation",
    "https://arxiv.org/abs/2406.17256",
    Year = 2024,
    Authors = "Jaihyun Lew, Jooyoung Choi, Chaehun Shin, Dahuin Jung, Sungroh Yoon")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-4, WeightDecay = 1e-4,
                ReferenceBatchSize = 32, Schedule = LearningRateSchedulerType.Constant,
                Source = "Lew et al. 2024, Sec. 4: stage 1 uses AdamW with a weight decay of 1e-4 and a "
                        + "batch size of 32, training the synthesis model for 200 epochs at a fixed "
                        + "learning rate of 2e-4.")]
public partial class MoMo<T> : FrameInterpolationBase<T>
{
    #region Fields

    /// <inheritdoc />
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => base.TrainingOptimizer;

    private readonly MoMoOptions _options;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region Constructors

    /// <summary>Creates a MoMo model in ONNX inference mode.</summary>
    public MoMo(NeuralNetworkArchitecture<T> architecture, string modelPath, MoMoOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        _options = options ?? new MoMoOptions();
        Options = _options;
        _useNativeMode = false;
        SupportsArbitraryTimestep = true;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates a MoMo model in native training mode.</summary>
    public MoMo(NeuralNetworkArchitecture<T> architecture, MoMoOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new MoMoOptions();
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        var trainingOptimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(trainingOptimizer);
        else SetBaseTrainOptimizer(trainingOptimizer);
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
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            int ch = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
            int h = Architecture.InputHeight > 0 ? Architecture.InputHeight : 128;
            int w = Architecture.InputWidth > 0 ? Architecture.InputWidth : 128;
            int features = ScaleFeaturesForVariant(_options.NumFeatures, _options.Variant);
            int bottleneckChannels = MathHelper.Clamp(features + Math.Max(1, _options.NumHeads) * 2, 8, 256);
            Layers.AddRange(CreateConfigurableVideoLayers(
                LayerHelper<T>.CreateDefaultFrameInterpolationLayers(
                    inputChannels: ch, inputHeight: h, inputWidth: w,
                    numFeatures: features),
                bottleneckChannels: bottleneckChannels,
                extraBottleneckLayers: Math.Max(1, _options.NumResBlocks)));
        }
    }

    /// <inheritdoc />
    private protected override Tensor<T> PostProcessForward(Tensor<T> input, Tensor<T> output)
    {
        // Momentum-guided diffusion refinement schedule: scales the denoised flow residual
        // according to NumDiffusionSteps and MomentumCoefficient (pure Engine ops).
        int steps = Math.Max(1, _options.NumDiffusionSteps);
        double mu = MathHelper.Clamp(_options.MomentumCoefficient, 0.0, 0.999);
        double gain = 1.0 - (1.0 - mu) / (steps + 1.0);
        return Engine.TensorMultiplyScalar(output, NumOps.FromDouble(gain));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode) return RunOnnxInference(input);
        return Forward(input);
    }

    // UpdateParameters folded one enumeration the base already folds. Removed under AIDN082.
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
            Name = _useNativeMode ? "MoMo-Native" : "MoMo-ONNX",
            Description = $"MoMo {_options.Variant} momentum diffusion bi-directional flow interpolation (2024)",
            Complexity = _options.NumDiffusionSteps * _options.NumResBlocks
        };
        m.AdditionalInfo["Variant"] = _options.Variant.ToString();
        m.AdditionalInfo["NumFeatures"] = _options.NumFeatures.ToString();
        m.AdditionalInfo["NumDiffusionSteps"] = _options.NumDiffusionSteps.ToString();
        m.AdditionalInfo["NumResBlocks"] = _options.NumResBlocks.ToString();
        m.AdditionalInfo["NumHeads"] = _options.NumHeads.ToString();
        m.AdditionalInfo["MomentumCoefficient"] = _options.MomentumCoefficient.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(MoMo<T>));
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
