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
/// PWStableNet pixel-wise warping video stabilization with per-pixel flow fields.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "PWStableNet: Learning Pixel-Wise Warping Maps for Video Stabilization" (Zhao et al., IEEE TIP 2020)</item>
/// </list></para>
/// <para><b>For Beginners:</b> PWStableNet (Pixel-Wise Stable Network) stabilizes video with pixel-level precision, handling parallax and dynamic scenes better than methods that assume a single global motion.</para>
/// <para>
/// PWStableNet predicts per-pixel warping maps instead of global homographies, enabling
/// more flexible stabilization that can handle parallax, rolling shutter distortion, and
/// depth-dependent motion, with coarse-to-fine refinement of the warp field.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a PWStableNet model for pixel-wise video stabilization
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3);
/// var options = new PWStableNetOptions();
/// var pwStable = new PWStableNet&lt;double&gt;(architecture, options);
///
/// // Or load a pre-trained ONNX model for inference
/// var pwStableOnnx = new PWStableNet&lt;double&gt;(architecture, "pwstablenet_model.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("PWStableNet: Learning Pixel-Wise Warping Maps for Video Stabilization",
    "https://arxiv.org/abs/2009.10721",
    Year = 2021,
    Authors = "Minda Zhao, Qiang Ling")]
public partial class PWStableNet<T> : VideoStabilizationBase<T>
{
    private readonly PWStableNetOptions _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    /// <summary>
    /// Creates a PWStableNet model for ONNX inference.
    /// </summary>
    public PWStableNet(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        PWStableNetOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new PWStableNetOptions();
        Options = _options;
        _useNativeMode = false;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a PWStableNet model for native training and inference.
    /// </summary>
    public PWStableNet(
        NeuralNetworkArchitecture<T> architecture,
        PWStableNetOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new PWStableNetOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate
            });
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
            int bottleneckChannels = MathHelper.Clamp(features + Math.Max(1, _options.GridSize), 8, 256);
            Layers.AddRange(CreateConfigurableVideoLayers(
                LayerHelper<T>.CreateSynthesisVideoStabilizationLayers(
                    inputChannels: ch, inputHeight: h, inputWidth: w, numFeatures: features),
                bottleneckChannels: bottleneckChannels,
                extraBottleneckLayers: Math.Max(1, _options.NumResBlocks)));
        }
    }

    /// <inheritdoc/>
    private protected override Tensor<T> PostProcessForward(Tensor<T> input, Tensor<T> output)
        => ApplyIterativeRefinement(output, _options.NumRefinementIters);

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
                { "ModelName", "PWStableNet" },
                { "Variant", _options.Variant.ToString() },
                { "NumFeatures", _options.NumFeatures },
                { "NumRefinementIters", _options.NumRefinementIters },
                { "GridSize", _options.GridSize },
                { "NumResBlocks", _options.NumResBlocks }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(PWStableNet<T>));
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
