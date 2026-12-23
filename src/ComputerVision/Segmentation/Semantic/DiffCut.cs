using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.Semantic;

/// <summary>
/// DiffCut: Catalyzing Zero-Shot Semantic Segmentation with Diffusion Features and Recursive Normalized Cut.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> DiffCut is a unique semantic segmentation model that requires no training
/// labels at all. It extracts features from a diffusion model's internal UNet representations and
/// applies a graph-based algorithm called Normalized Cut to partition the image into semantically
/// meaningful regions. This "zero-shot" approach means you can segment images without ever training
/// on segmentation labels.
///
/// Common use cases:
/// - Zero-shot segmentation when no labeled data is available
/// - Exploring and annotating new datasets
/// - Domain adaptation where labeled data doesn't exist
/// - Research into unsupervised visual understanding
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Extracts intermediate features from a pre-trained Stable Diffusion UNet
/// - Builds an affinity graph from diffusion feature similarities
/// - Applies recursive Normalized Cut (NCut) for hierarchical segmentation
/// - Achieves +7.3 mIoU over prior SOTA on unsupervised segmentation benchmarks
/// - Training-free: no fine-tuning required
/// </para>
/// <para>
/// <b>Reference:</b> Couairon et al., "DiffCut: Catalyzing Zero-Shot Semantic Segmentation
/// with Diffusion Features and Recursive Normalized Cut", NeurIPS 2024.
/// </para>
/// <para>
/// <b>Architecture:</b> this class is a thin model over <see cref="AiDotNet.ComputerVision.Segmentation.Diffusion.DiffCutNetwork{T}"/>,
/// the reference pipeline (github.com/PaulCouairon/DiffCut): the SDXL VAE encoder and the <c>segmind/SSD-1B</c> U-Net
/// encoder at 1024x1024, the last down block's last self-attention output at step 50 as the features, then the
/// recursive normalized cut (alpha 10, tau 0.5) and the concept assignment on a 128x128 grid. It holds no decoder.
/// Segments are placed on the class axis largest first; channels past the last segment read -2. The empty prompt's
/// text embeddings are model state (zeros until a checkpoint provides them). DiffCut is training-free, so
/// <c>Train</c> throws <see cref="NotSupportedException"/>.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 1024, inputWidth: 1024, inputDepth: 3, outputSize: 64);
/// var model = new DiffCut&lt;double&gt;(architecture, options: new DiffCutOptions { NumClasses = 64 });
///
/// // Or load an exported ONNX model.
/// var onnxModel = new DiffCut&lt;double&gt;(architecture, "diffcut.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("DiffCut: Catalyzing Zero-Shot Semantic Segmentation with Diffusion Features and Recursive Normalized Cut", "https://arxiv.org/abs/2406.02842", Year = 2024, Authors = "Couairon et al.")]
public partial class DiffCut<T> : Common.SemanticSegmentationBase<T>
{
    private readonly DiffCutOptions _options;

    #region Fields

    // _height, _width, _channels, _numClasses, _useNativeMode, _onnxSession and _encoderLayerEnd come from
    // SemanticSegmentationBase -> SegmentationModelBase.
    private DiffCutNetwork<T>? _network;

    #endregion

    #region Properties

    internal bool UseNativeMode => _useNativeMode;

    internal DiffCutNetwork<T> Network => _network ?? throw new InvalidOperationException("DiffCut has no native network in ONNX mode.");

    /// <inheritdoc />
    public override bool SupportsTraining => false;

    #endregion

    #region Constructors

    /// <summary>Builds the DiffCut pipeline (SDXL VAE, SSD-1B U-Net encoder, recursive normalized cut).</summary>
    /// <param name="architecture">The input shape; custom layers are not supported.</param>
    /// <param name="optimizer">Unused: DiffCut is training-free.</param>
    /// <param name="lossFunction">Unused: DiffCut is training-free.</param>
    /// <param name="options">The pipeline's sizes and cut settings; null uses the paper's.</param>
    public DiffCut(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        DiffCutOptions? options = null)
        : base(architecture, optimizer, lossFunction, Validated(options ??= new DiffCutOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        InitializeLayers();
    }

    /// <summary>Loads an exported DiffCut ONNX model.</summary>
    /// <param name="architecture">The input shape.</param>
    /// <param name="onnxModelPath">The ONNX file.</param>
    /// <param name="options">The options; only <see cref="SegmentationModelOptions.NumClasses"/> applies.</param>
    public DiffCut(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        DiffCutOptions? options = null)
        : base(architecture, onnxModelPath, Validated(options ??= new DiffCutOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options fail before anything is built.
    private static DiffCutOptions Validated(DiffCutOptions options)
    {
        options.Validate();
        return options;
    }

    #endregion

    #region Private Methods

    /// <inheritdoc />
    protected override string? TrainingUnavailableReason =>
        "DiffCut is a zero-shot, training-free segmentation method over frozen diffusion features.";

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input) => !_useNativeMode ? PredictOnnx(input) : Forward(input);

    /// <summary>Per-class scores <c>[B, NumClasses, H, W]</c>: segment k's concept score on channel k.</summary>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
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
                    // The concept grid is read at the image's resolution with nearest sampling.
                    int sy = Math.Min(m - 1, y * m / h);
                    for (int x = 0; x < w; x++)
                        values[offset + y * w + x] = s < segments
                            ? scores[s][sy, Math.Min(m - 1, x * m / w)]
                            : ParameterFreeSegmentation.UnusedChannelLogit;
                }
            }
        }
        var logits = new Tensor<double>(values, new[] { b, k, h, w }).Cast<T>();
        return hasBatch ? logits : RemoveBatchDimension(logits);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    /// <inheritdoc />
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

    /// <inheritdoc />
    /// <remarks>
    /// Deserialization and cloning restore the saved options onto this instance after its constructor built the network
    /// from its own; the native configuration (and what derives from it) is refreshed from the restored options, so the
    /// loaded model runs the saved settings. The layers, their restored weights and the layer bindings are kept.
    /// </remarks>
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        if (_network is null || _options is null) return;
        _options.Validate();
        _network.Reconfigure(Configuration(_options));
    }

    /// <summary>The network configuration the options describe.</summary>
    internal static DiffCutConfiguration Configuration(DiffCutOptions o) => new()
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
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var inputData = new float[input.Length];
        NumOps.ToFloatSpan(input.Data.Span.Slice(0, input.Length), inputData);
        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        string inputName = _onnxSession.InputMetadata.Keys.FirstOrDefault() ?? "pixel_values";
        using var results = _onnxSession.Run(new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) });
        var outputTensor = results.First().AsTensor<float>();
        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span, outputData);
        var result = new Tensor<T>(outputTensor.Dimensions.ToArray(), new Vector<T>(outputData));
        if (!hasBatch) result = RemoveBatchDimension(result);
        return result;
    }

    #endregion

    #region Abstract Implementation

    /// <inheritdoc />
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
    /// <remarks>The network's layers size themselves on their first forward.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "DiffCut" }, { "Description", "DiffCut Zero-Shot Semantic Segmentation" },
            { "InputHeight", _height }, { "InputWidth", _width }, { "InputChannels", _channels },
            { "NumClasses", _numClasses }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count }
        },
        ModelDataProvider = () => SerializeForMetadata()
    };

    #endregion
}
