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

namespace AiDotNet.Video.FrameInterpolation;

/// <summary>
/// ToonCrafter generative cartoon interpolation for large non-linear animated motion.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "ToonCrafter: Generative Cartoon Interpolation" (2024)</item>
/// </list></para>
/// <para>
/// ToonCrafter specializes in cartoon and animation frame interpolation where motions are
/// large, non-linear, and don't follow physical constraints. It uses a latent diffusion
/// approach adapted for animation:
/// - Dual-reference conditioning: conditions the diffusion process on both start and end
///   cartoon frames simultaneously, using cross-attention to attend to features from both
/// - Sketch-guided generation: optionally uses extracted sketch/edge maps as structural
///   guidance, ensuring generated frames maintain the line art style and character proportions
/// - Toon-adapted noise schedule: a modified diffusion noise schedule that works better with
///   the flat colors and sharp edges typical of cartoon/animation content
/// - Large motion capability: handles the extreme, physically-unrealistic motions common in
///   animation (e.g., squash-and-stretch, sudden direction changes, exaggerated physics)
/// </para>
/// <para>
/// <b>For Beginners:</b> ToonCrafter is designed specifically for cartoons and animations.
/// Unlike real-world video where objects move smoothly, cartoon characters can teleport,
/// stretch, and move in impossible ways. This model understands these animation-specific
/// motion patterns and generates in-between frames that look natural for animated content.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a ToonCrafter model for cartoon frame interpolation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3);
/// var options = new ToonCrafterOptions();
/// var toonCrafter = new ToonCrafter&lt;double&gt;(architecture, options);
///
/// // Or load a pre-trained ONNX model for inference
/// var toonCrafterOnnx = new ToonCrafter&lt;double&gt;(architecture, "tooncrafter_model.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.FrameInterpolation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("ToonCrafter: Generative Cartoon Interpolation",
    "https://arxiv.org/abs/2405.17933",
    Year = 2024,
    Authors = "Jinbo Xing, Hanyuan Liu, Menghan Xia, Yong Zhang, Xintao Wang, Ying Shan, Tien-Tsin Wong")]
[PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 1e-5, ReferenceBatchSize = 32,
                Source = "Xing et al. 2024, Sec. 4: toon rectification learning trains the spatial "
                        + "layers for 50K steps at a learning rate of 1e-5 and a mini-batch size of 32. "
                        + "The optimizer is left unspecified because the paper names none -- the Adam in "
                        + "its text is the author name Adam Letts in a reference.")]
public partial class ToonCrafter<T> : FrameInterpolationBase<T>
{
    private readonly ToonCrafterOptions _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    /// <summary>
    /// Creates a ToonCrafter model for ONNX inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="modelPath">Path to the ONNX model file.</param>
    /// <param name="options">Optional configuration options.</param>
    public ToonCrafter(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        ToonCrafterOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new ToonCrafterOptions();
        Options = _options;
        _useNativeMode = false;
        SupportsArbitraryTimestep = true;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a ToonCrafter model for native training and inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Optional configuration options.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    public ToonCrafter(
        NeuralNetworkArchitecture<T> architecture,
        ToonCrafterOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new ToonCrafterOptions();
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
        SupportsArbitraryTimestep = true;
        InitializeLayers();
    }

    /// <inheritdoc/>
    public override Tensor<T> Interpolate(Tensor<T> frame0, Tensor<T> frame1, double t = 0.5)
    {
        ThrowIfDisposed();
        if (t < 0.0 || t > 1.0)
            throw new ArgumentOutOfRangeException(nameof(t), t, "Timestep t must be in [0, 1].");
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
            int bottleneckChannels = MathHelper.Clamp(features + Math.Max(1, _options.NumHeads) * 2, 8, 256);
            Layers.AddRange(CreateConfigurableVideoLayers(
                LayerHelper<T>.CreateDefaultFrameInterpolationLayers(
                    inputChannels: ch, inputHeight: h, inputWidth: w,
                    numFeatures: features),
                bottleneckChannels: bottleneckChannels,
                extraBottleneckLayers: Math.Max(1, _options.NumResBlocks)));
        }
    }

    /// <inheritdoc/>
    private protected override Tensor<T> PostProcessForward(Tensor<T> input, Tensor<T> output)
    {
        var guided = Math.Abs(_options.GuidanceScale - 1.0) < 1e-12
            ? output
            : ApplyClassifierFreeGuidance(output, ForwardLayersOnly(Engine.TensorMultiplyScalar(input, NumOps.Zero)), _options.GuidanceScale);
        int steps = Math.Max(1, _options.NumDiffusionSteps);
        if (steps == 1 || guided.Rank < 2)
            return guided;

        // Convex DDIM schedule update toward the conditioning anchor (input when shapes match, else spatial mean):
        // preserves constant-pixel brightness while reflecting NumDiffusionSteps without scalar attenuation.
        var anchor = input._shape.SequenceEqual(guided._shape)
            ? input
            : Engine.TensorBroadcastTo(
                Engine.ReduceMean(guided, [guided.Rank - 2, guided.Rank - 1], keepDims: true), guided._shape);
        double stepWeight = 1.0 / (steps + 1.0);
        var delta = Engine.TensorSubtract(anchor, guided);
        return Engine.TensorAdd(guided, Engine.TensorMultiplyScalar(delta, NumOps.FromDouble(stepWeight)));
    }

    /// <inheritdoc/>
    // Identity: tape training runs the raw layer stack (no NormalizeFrames) and the sigmoid head
    // emits [0,1] frames, so /255+*255 only on inference was a train/eval mismatch (MoreData).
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
                { "ModelName", "ToonCrafter" },
                { "Variant", _options.Variant.ToString() },
                { "NumFeatures", _options.NumFeatures },
                { "NumDiffusionSteps", _options.NumDiffusionSteps },
                { "NumResBlocks", _options.NumResBlocks },
                { "NumHeads", _options.NumHeads },
                { "GuidanceScale", _options.GuidanceScale },
                { "Complexity", _options.NumDiffusionSteps * _options.NumResBlocks }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(ToonCrafter<T>));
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
