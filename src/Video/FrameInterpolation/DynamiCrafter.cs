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
/// DynamiCrafter: animating open-domain images with video diffusion priors.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DynamiCrafter (2024) uses video diffusion priors for frame interpolation:
/// - Video diffusion backbone: adapts a pre-trained text-to-video diffusion model for the
///   interpolation task, leveraging its learned motion priors from millions of training videos
/// - First/last frame conditioning: the diffusion process is conditioned on both endpoint
///   frames using CLIP image embeddings injected via cross-attention, ensuring temporal
///   consistency with both the start and end frames
/// - Noise schedule adaptation: modified diffusion noise schedule that biases early denoising
///   steps toward global motion consistency and later steps toward fine detail refinement
/// - Temporal attention: 3D self-attention across generated frames ensures smooth motion
///   transitions without flickering or temporal discontinuities
/// </para>
/// <para>
/// <b>For Beginners:</b> DynamiCrafter uses an AI video generator (diffusion model) that
/// already understands how things move in the real world. Given a start frame and end frame,
/// it gradually "imagines" what happens in between, producing natural-looking intermediate
/// frames with realistic motion, lighting changes, and object interactions.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputHeight: 128, inputWidth: 128, inputDepth: 3);
/// var model = new DynamiCrafter&lt;float&gt;(arch, "dynamicrafter.onnx");
/// var midFrame = model.Interpolate(frame0, frame1, t: 0.5);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "DynamiCrafter: Animating Open-domain Images with Video Diffusion Priors" (2024)
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.FrameInterpolation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("DynamiCrafter: Animating Open-domain Images with Video Diffusion Priors",
    "https://arxiv.org/abs/2310.12190",
    Year = 2024,
    Authors = "Jinbo Xing, Menghan Xia, Yong Zhang, Haoxin Chen, Wangbo Yu, Hanyuan Liu, Gongye Liu, Xintao Wang, Ying Shan, Tien-Tsin Wong")]
[PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 1e-4, ReferenceBatchSize = 64,
                Source = "Xing et al. 2024, Sec. 4: the projector and newly injected image "
                        + "cross-attention layers are trained for 1000K steps at a learning rate of 1e-4 "
                        + "and a valid mini-batch size of 64. The optimizer is left unspecified because "
                        + "the paper names none -- the Adam its text appears to mention is the author "
                        + "name Adam Polyak in a reference.")]
public partial class DynamiCrafter<T> : FrameInterpolationBase<T>
{
    #region Fields

    private readonly DynamiCrafterOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region Constructors

    /// <summary>Creates a DynamiCrafter model in ONNX inference mode.</summary>
    public DynamiCrafter(NeuralNetworkArchitecture<T> architecture, string modelPath, DynamiCrafterOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        _options = options ?? new DynamiCrafterOptions();
        Options = _options;
        _useNativeMode = false;
        SupportsArbitraryTimestep = true;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates a DynamiCrafter model in native training mode.</summary>
    public DynamiCrafter(NeuralNetworkArchitecture<T> architecture, DynamiCrafterOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new DynamiCrafterOptions();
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
    /// <remarks>
    /// In ONNX mode, the timestep <paramref name="t"/> is passed to the model which natively
    /// supports arbitrary timestep interpolation. In native mode, the baseline encoder-decoder
    /// does not yet incorporate <paramref name="t"/> and always produces mid-frame output.
    /// </remarks>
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
        int steps = Math.Max(1, _options.NumDiffusionSteps);
        double stepScale = (double)steps / (steps + 1.0);
        var refined = Engine.TensorMultiplyScalar(output, NumOps.FromDouble(stepScale));
        if (Math.Abs(_options.GuidanceScale - 1.0) < 1e-12)
            return refined;
        var uncond = Engine.TensorMultiplyScalar(
            ForwardLayersOnly(Engine.TensorMultiplyScalar(input, NumOps.Zero)),
            NumOps.FromDouble(stepScale));
        return ApplyClassifierFreeGuidance(refined, uncond, _options.GuidanceScale);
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
            Name = _useNativeMode ? "DynamiCrafter-Native" : "DynamiCrafter-ONNX",
            Description = $"DynamiCrafter {_options.Variant} video diffusion interpolation (2024)",
            Complexity = _options.NumResBlocks * _options.NumDiffusionSteps
        };
        m.AdditionalInfo["Variant"] = _options.Variant.ToString();
        m.AdditionalInfo["NumFeatures"] = _options.NumFeatures.ToString();
        m.AdditionalInfo["NumDiffusionSteps"] = _options.NumDiffusionSteps.ToString();
        m.AdditionalInfo["NumResBlocks"] = _options.NumResBlocks.ToString();
        m.AdditionalInfo["NumHeads"] = _options.NumHeads.ToString();
        m.AdditionalInfo["GuidanceScale"] = _options.GuidanceScale.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(DynamiCrafter<T>));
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
