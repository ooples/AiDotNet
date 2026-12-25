using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.Semantic;

/// <summary>
/// DiffSeg: Unsupervised Semantic Segmentation from Diffusion Model Self-Attention Maps.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> DiffSeg produces segmentation maps without any training labels by
/// leveraging the self-attention maps inside a diffusion model. The idea is that diffusion
/// models learn to "attend" to semantically similar regions when generating images, and
/// DiffSeg repurposes those attention patterns to group pixels into coherent segments.
///
/// Common use cases:
/// - Unsupervised image segmentation (no labels needed at all)
/// - Automatic annotation/pre-labeling for new datasets
/// - Understanding what a diffusion model has learned about image structure
/// - Research into emergent visual representations in generative models
/// </para>
/// <para>
/// <b>Architecture</b> (google/diffseg, the reference): the Stable Diffusion v1.4 VAE encoder and U-Net at 512x512. The
/// image's latent (the VAE mean times 0.18215) goes through the U-Net once at timestep 300 with the empty prompt's
/// context; every transformer's self-attention probabilities are averaged over heads and over the transformers of
/// each resolution (64, 32, 16 and 8 for a 512 image). The resolutions are aggregated onto the 64x64 grid with weights
/// proportional to their side, merged iteratively from a 16x16 anchor grid by symmetric KL divergence (thresholds 0.9,
/// 0.9, 0.9), refined by k-means, upsampled to the input resolution and read by non-maximum suppression. There is no
/// decoder: the only weights are the VAE's and the U-Net's (SD v1.4: 34,163,664 + 859,520,964).
/// </para>
/// <para>
/// <b>Pretrained weights:</b> native mode starts from random VAE and U-Net weights and a zero empty-prompt context, so
/// its masks mean nothing until a saved DiffSeg state is loaded. It does not import the released Stable Diffusion v1.4
/// files. For pretrained masks without a saved state, export the pipeline to ONNX and use the ONNX constructor.
/// </para>
/// <para>
/// Channel k holds the log of merged map k,
/// so the argmax over channels is DiffSeg's segmentation; channels past the last map read below every map. The empty
/// prompt's CLIP embedding is model state (zeros until a checkpoint provides it), and the reference's optional
/// BLIP/CLIP semantic labelling of the masks is not part of this class. DiffSeg is training-free, so <c>Train</c>
/// throws <see cref="NotSupportedException"/>.
/// </para>
/// <para>
/// <b>Reference:</b> Tian et al., "Diffuse, Attend, and Segment: Unsupervised Zero-Shot
/// Segmentation using Stable Diffusion", CVPR 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 512, inputWidth: 512, inputDepth: 3, outputSize: 64);
/// var model = new DiffSeg&lt;double&gt;(architecture, options: new DiffSegOptions { NumClasses = 64 });
///
/// // Or load an exported ONNX model.
/// var onnxModel = new DiffSeg&lt;double&gt;(architecture, "diffseg.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// Citation URL corrected: the arXiv id for this title is 2308.12469, not 2305.02015.
[ResearchPaper("Diffuse, Attend, and Segment: Unsupervised Zero-Shot Segmentation using Stable Diffusion", "https://arxiv.org/abs/2308.12469", Year = 2023, Authors = "Junjiao Tian, Lavisha Aggarwal, Andrea Colber, Zunzhi You, Eldhose Iype, Haiyang Sheng")]
public partial class DiffSeg<T> : Common.SemanticSegmentationBase<T>
{
    private readonly DiffSegOptions _options;

    #region Fields

    // _height, _width, _channels, _numClasses, _useNativeMode, _onnxSession and _encoderLayerEnd come from
    // SemanticSegmentationBase -> SegmentationModelBase.
    private DiffSegNetwork<T>? _network;

    #endregion

    #region Properties

    internal bool UseNativeMode => _useNativeMode;

    internal DiffSegNetwork<T> Network => _network ?? throw new InvalidOperationException("DiffSeg has no native network in ONNX mode.");

    /// <inheritdoc />
    public override bool SupportsTraining => false;

    #endregion

    #region Constructors

    /// <summary>Builds the DiffSeg pipeline (SD v1.4 VAE and U-Net, attention aggregation, merging and NMS) with
    /// randomly initialized weights; load a saved state before reading its masks.</summary>
    /// <param name="architecture">The input shape; custom layers are not supported.</param>
    /// <param name="optimizer">Unused: DiffSeg is training-free.</param>
    /// <param name="lossFunction">Unused: DiffSeg is training-free.</param>
    /// <param name="options">The pipeline's sizes and merging settings; null uses the paper's.</param>
    public DiffSeg(NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        DiffSegOptions? options = null)
        : base(architecture, optimizer, lossFunction, Validated(options ??= new DiffSegOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        InitializeLayers();
    }

    /// <summary>Loads an exported DiffSeg ONNX model.</summary>
    /// <param name="architecture">The input shape.</param>
    /// <param name="onnxModelPath">The ONNX file.</param>
    /// <param name="options">The options; only <see cref="SegmentationModelOptions.NumClasses"/> applies.</param>
    public DiffSeg(NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        DiffSegOptions? options = null)
        : base(architecture, onnxModelPath, Validated(options ??= new DiffSegOptions()).NumClasses)
    {
        _options = options;
        Options = _options;
        InitializeLayers();
    }

    // Validates the options while the base initializer runs, so invalid options fail before anything is built.
    private static DiffSegOptions Validated(DiffSegOptions options)
    {
        options.Validate();
        return options;
    }

    #endregion

    #region Private Methods

    /// <inheritdoc />
    protected override string? TrainingUnavailableReason =>
        "DiffSeg is an unsupervised, training-free segmentation method over a frozen diffusion model's self-attention.";

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input) => !_useNativeMode ? PredictOnnx(input) : Forward(input);

    /// <summary>The log merged maps <c>[B, NumClasses, H, W]</c>; their argmax is DiffSeg's segmentation.</summary>
    protected override Tensor<T> Forward(Tensor<T> input)
    {
        bool hasBatch = input.Rank == 4;
        if (!hasBatch) input = AddBatchDimension(input);
        var network = Network;
        var c = network.Configuration;
        var maps = DiffSegAttentionMerging.Forward(Engine, network.AttentionMaps(input), _numClasses, input.Shape[2], input.Shape[3],
            c.KlThresholds, c.AnchorsPerSide, c.Refine);
        return hasBatch ? maps : RemoveBatchDimension(maps);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // The saved options carry single values, not lists. Files of earlier releases keep the thresholds of the instance.
        state.DeclareDoubleVector("DiffSeg.KlThresholds",
            () => _options is null ? null : new Vector<double>(_options.KlThresholds),
            value => { if (value is not null && _options is not null) _options.KlThresholds = value.ToArray(); });
        state.ResetWhenAbsent("DiffSeg.KlThresholds", () => { });
        state.DeclareDoubleVector("DiffSegNetwork.NullPrompt",
            () => _network is null ? null : new Vector<double>(_network.NullPrompt.Cast<double>().ToArray()),
            value =>
            {
                if (value is null) return;
                (_network ?? throw new InvalidOperationException("The saved model has a native DiffSeg network but this instance has none."))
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
    internal static DiffSegConfiguration Configuration(DiffSegOptions o) => new()
    {
        ImageSize = o.ImageSize,
        VaeBase = o.VaeBaseChannels,
        BaseChannels = o.BaseChannels,
        ChannelMultipliers = (int[])o.ChannelMultipliers.Clone(),
        HeadCount = o.AttentionHeadCount,
        ContextDim = o.ContextDimension,
        Timestep = o.Timestep,
        KlThresholds = (double[])o.KlThresholds.Clone(),
        AnchorsPerSide = o.AnchorsPerSide,
        Refine = o.Refine,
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
            throw new NotSupportedException("DiffSeg builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new DiffSegNetwork<T>(Engine, layers, Configuration(_options));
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
            { "ModelName", "DiffSeg" }, { "Description", "DiffSeg Unsupervised Semantic Segmentation" },
            { "InputHeight", _height }, { "InputWidth", _width }, { "InputChannels", _channels },
            { "NumClasses", _numClasses }, { "UseNativeMode", _useNativeMode }, { "NumLayers", Layers.Count }
        },
        ModelDataProvider = () => SerializeForMetadata()
    };

    #endregion
}
