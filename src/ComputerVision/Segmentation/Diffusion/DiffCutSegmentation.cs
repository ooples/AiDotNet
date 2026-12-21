using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.ComputerVision.Segmentation.Diffusion;

/// <summary>
/// DiffCut: Diffusion-based zero-shot segmentation via graph cuts.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Zero-shot segmentation from diffusion features. Unsupervised image segmentation.
///
/// Common use cases:
/// - Zero-shot segmentation from diffusion features
/// - Unsupervised image segmentation
/// - Open-world object discovery
/// - Training-free segmentation
/// </para>
/// <para>
/// <b>Architecture</b> (PaulCouairon/DiffCut with <c>segmind/SSD-1B</c>): the image, resized to 1024, is encoded by
/// the SDXL VAE, noised to step 50 and run through the SSD-1B U-Net's encoder with the empty prompt; the output of the
/// last self-attention of its last down block (32x32x1280) is cut by the recursive normalized cut (affinity exponent
/// 10, threshold 0.5) and every pixel of a 128x128 grid is scored against each segment's mean feature (see
/// <see cref="DiffCutNetwork{T}"/>). The output's channel k scores segment k (largest first) at the input resolution;
/// channels past the segments found hold -2, below any score. The empty prompt's text embeddings are constants of
/// SDXL's two text encoders, kept as model state; the U-Net's middle and up blocks do not affect the tapped features
/// and are not built.
/// </para>
/// <para>
/// <b>Reference:</b> Couairon et al., "DiffCut: Catalyzing Zero-Shot Semantic Segmentation with Diffusion Features and Recursive Normalized Cut", arXiv 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a DiffCut model for zero-shot diffusion-based segmentation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.BinaryClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 64);
/// var model = new DiffCutSegmentation&lt;double&gt;(architecture);
/// // Every tunable is now set through the options object; these are the defaults:
/// var custom = new DiffCutSegmentation&lt;double&gt;(architecture,
///     options: new DiffCutSegmentationOptions { NumClasses = 64, Tau = 0.5, Alpha = 10 });
///
/// // Or load a pre-trained ONNX model
/// var onnxModel = new DiffCutSegmentation&lt;double&gt;(architecture, "diffcut_model.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("DiffCut: Catalyzing Zero-Shot Semantic Segmentation with Diffusion Features and Recursive Normalized Cut", "https://arxiv.org/abs/2406.02842", Year = 2024, Authors = "Couairon et al.")]
public partial class DiffCutSegmentation<T> : Common.SemanticSegmentationBase<T>
{
    private readonly DiffCutSegmentationOptions _options;

    #region Fields
    // Only DiffCut's OWN configuration lives here. _height, _width, _channels, _numClasses,
    // _useNativeMode, _onnxModelPath, _onnxSession, _optimizer, _disposed and _encoderLayerEnd all
    // come from SemanticSegmentationBase -> SegmentationModelBase.
    private DiffCutNetwork<T>? _network;
    #endregion

    #region Properties
    /// <summary>
    /// Gets whether using the native inference pipeline or an ONNX model.
    /// </summary>
    internal bool UseNativeMode => _useNativeMode;

    /// <summary>The VAE, the U-Net encoder and the cut.</summary>
    internal DiffCutNetwork<T> Network => _network ?? throw new InvalidOperationException("DiffCut has no native network in ONNX mode.");

    /// <summary>
    /// Gets whether supervised parameter training is supported.
    /// </summary>
    /// <remarks>
    /// DiffCut is a zero-shot, training-free method over frozen diffusion features.
    /// Exposing the native graph as trainable would describe a different model than the
    /// cited paper, so both native and ONNX modes are inference-only.
    /// </remarks>
    public override bool SupportsTraining => false;
    #endregion

    #region Constructors
    /// <summary>
    /// Initializes DiffCutSegmentation with the native inference pipeline.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="optimizer">Retained for source compatibility; DiffCut does not train parameters.</param>
    /// <param name="lossFunction">Retained for source compatibility; DiffCut does not use a supervised objective.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates the training-free DiffCut inference pipeline.
    /// </para>
    /// </remarks>
    public DiffCutSegmentation(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        DiffCutSegmentationOptions? options = null)
        : base(architecture, optimizer, lossFunction, (options ??= new DiffCutSegmentationOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        _options.Validate();
        InitializeLayers();
    }

    /// <summary>
    /// Initializes DiffCutSegmentation in ONNX (inference-only) mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture defining input dimensions.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">Optional model options.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads a pre-trained DiffCutSegmentation from ONNX for inference.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown if the ONNX model path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the ONNX runtime fails to load the model.</exception>
    public DiffCutSegmentation(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        DiffCutSegmentationOptions? options = null)
        : base(architecture, onnxModelPath, (options ??= new DiffCutSegmentationOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        _options.Validate();
        InitializeLayers();
    }
    #endregion

    /// <inheritdoc />
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
        => Optimizer ?? base.GetOrCreateBaseOptimizer();

    #region Public Methods
    /// <inheritdoc/>
    protected override string? TrainingUnavailableReason =>
        "DiffCut is a zero-shot, training-free segmentation method over frozen diffusion features.";

    #endregion

    #region Private Methods
    /// <inheritdoc />
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch)
            input = AddBatchDimension(input);
        var network = Network;
        int b = input.Shape[0], h = input.Shape[2], w = input.Shape[3], k = _numClasses;
        var features = network.Features(input).Cast<double>();
        int c = features.Shape[1], g = features.Shape[2], m = network.Configuration.MaskSize;
        var values = new double[b * k * h * w];
        var data = features.ToArray();
        for (int image = 0; image < b; image++)
        {
            var map = new double[c, g * g];
            for (int ch = 0; ch < c; ch++)
                for (int j = 0; j < g * g; j++) map[ch, j] = data[(image * c + ch) * g * g + j];
            var (scores, segments) = network.Segment(map, g);
            for (int s = 0; s < k; s++)
            {
                int offset = (image * k + s) * h * w;
                for (int y = 0; y < h; y++)
                {
                    // The label grid is read at the image's resolution with nearest sampling.
                    int sy = Math.Min(m - 1, y * m / h);
                    for (int x = 0; x < w; x++)
                        values[offset + y * w + x] = s < segments ? scores[s][sy, Math.Min(m - 1, x * m / w)] : -2.0;
                }
            }
        }
        var logits = new Tensor<double>(values, new[] { b, k, h, w }).Cast<T>();
        return hasBatch ? logits : RemoveBatchDimension(logits);
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    /// <inheritdoc />
    /// <remarks>Adds the empty prompt's text embeddings, which are constants of the text encoders, not parameters.</remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareDoubleVector("DiffCutNetwork.NullPrompt",
            () => _network is null ? null : new Vector<double>(_network.NullPrompt.Cast<double>().ToArray()),
            value =>
            {
                if (value is null) return;
                (_network ?? throw new InvalidOperationException("The saved model has a native DiffCut network but this instance has none."))
                    .SetNullPrompt(value);
            });
    }

    /// <summary>The network sizes the options describe.</summary>
    internal static DiffCutConfiguration Configuration(DiffCutSegmentationOptions o) => new()
    {
        ImageSize = o.ImageSize,
        VaeBase = o.VaeBaseChannels,
        BlockChannels = (int[])o.BlockChannels.Clone(),
        TransformerDepths = (int[])o.TransformerDepths.Clone(),
        HeadDim = o.AttentionHeadDimension,
        ContextDim = o.ContextDimension,
        PooledDim = o.PooledTextDimension,
        AddTimeDim = o.AddTimeDimension,
        Timestep = o.Timestep,
        Alpha = o.Alpha,
        Tau = o.Tau,
        MaskSize = o.MaskSize,
        NoiseSeed = o.Seed ?? 42,
    };

    /// <inheritdoc />
    protected override Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        bool hasBatch = input.Rank == 4;
        if (!hasBatch)
            input = AddBatchDimension(input);

        var onnxInput = CvTensorOps<T>.ToOnnxFloat(input);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "images";
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) };
        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        var result = CvTensorOps<T>.FromOnnxFloat(outputTensor);
        if (!hasBatch)
            result = RemoveBatchDimension(result);

        return result;
    }

    /// <summary>Adds a leading batch axis through a RECORDED reshape, so it stays on the autodiff tape.</summary>
    /// <remarks>
    /// <para>
    /// These deliberately SHADOW <c>SegmentationModelBase</c>'s versions. The base allocates a new
    /// tensor and copies raw spans into it, which DETACHES the result from the tape;
    /// <c>Engine.Reshape</c> records the operation instead. This model trains - <see cref="Train"/>
    /// calls <c>TrainWithTape</c> - and <see cref="Forward"/> routes any unbatched (rank-3) input
    /// through both helpers, so inheriting the copying versions would break the gradient chain and
    /// train nothing at all. VideoLISA, EfficientTAM, OneFormer and ViTCoMer carry the
    /// same shadowing for the same measured reason (zero-gradient failures in
    /// GradientFlow_ShouldBeNonZeroAndFinite).
    /// </para>
    /// </remarks>
    private new Tensor<T> AddBatchDimension(Tensor<T> tensor)
        => Engine.Reshape(tensor, [1, tensor.Shape[0], tensor.Shape[1], tensor.Shape[2]]);

    /// <summary>Drops the leading batch axis through a RECORDED reshape. See <see cref="AddBatchDimension"/>.</summary>
    private new Tensor<T> RemoveBatchDimension(Tensor<T> tensor)
    {
        int[] s = new int[tensor.Shape.Length - 1];
        for (int i = 0; i < s.Length; i++)
            s[i] = tensor.Shape[i + 1];
        return Engine.Reshape(tensor, s);
    }

    #endregion

    #region Abstract Implementation
    /// <summary>
    /// Initializes the encoder and decoder layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In native mode, builds the neural network layers.
    /// In ONNX mode, no layers are created.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        // The base constructor calls this before the options exist; the constructors call it again.
        if (_options is null || _network is not null) return;
        if (!_useNativeMode)
        {
            ClearLayers();
            return;
        }
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("DiffCut builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new DiffCutNetwork<T>(Engine, layers, Configuration(_options));
        _network.Initialize(AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        Layers.AddRange(layers);
        _encoderLayerEnd = Layers.Count;
    }

    /// <inheritdoc />
    protected override void ResolveLazyLayerShapes()
    {
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Collects metadata describing this model's configuration.
    /// </summary>
    /// <returns>Model metadata.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns a summary for saving or display.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "DiffCutSegmentation" },
            { "InputHeight", _height },
            { "InputWidth", _width },
            { "NumClasses", _numClasses },
            { "UseNativeMode", _useNativeMode },
            { "NumLayers", Layers.Count }
        },
        ModelDataProvider = () => SerializeForMetadata()
    };

    // Dispose of the ONNX session and the _disposed latch are handled by SegmentationModelBase.
    // NumClasses / InputHeight / InputWidth / IsOnnxMode / Segment / GetClassMap / GetProbabilityMap
    // all arrive from SemanticSegmentationBase with identical bodies.
    #endregion
}
