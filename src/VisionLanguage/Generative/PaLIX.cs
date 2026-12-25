using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Generative;

/// <summary>
/// PaLI-X: scaled PaLI to 55B with improved component fine-tuning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// PaLI-X (Chen et al., 2023) scales PaLI to 55B parameters by using a ViT-22B vision encoder
/// and a 32B UL2 language model. It introduces component-wise fine-tuning for improved performance
/// on vision-language benchmarks.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "PaLI-X: On Scaling up a Multilingual Vision and Language Model" (Chen et al., 2023)</item></list></para>
/// <para><b>For Beginners:</b> PaLI-X scales the PaLI architecture to 55 billion parameters
/// by pairing the ViT-22B (the largest dense Vision Transformer) with a 32B UL2 language model.
/// It introduces component-wise fine-tuning that allows separately optimizing the vision and
/// language components for improved benchmark performance across captioning, VQA, and
/// document understanding tasks. Default values follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <para>Encode one RGB image as an embedding with a small, randomly initialized native PaLIX model.</para>
/// <code>
/// var options = new PaLIXOptions
/// {
///     ImageSize = 28, VisionDim = 16, DecoderDim = 16,
///     NumVisionLayers = 1, NumDecoderLayers = 2, NumHeads = 2
/// };
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Embedding,
///     inputHeight: options.ImageSize, inputWidth: options.ImageSize, inputDepth: 3, outputSize: options.DecoderDim);
/// using var model = new PaLIX&lt;double&gt;(architecture, options);
/// model.SetTrainingMode(false);
/// var image = Tensor&lt;double&gt;.CreateRandom(1, 3, options.ImageSize, options.ImageSize);
/// Tensor&lt;double&gt; embedding = model.EncodeImage(image);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "PaLI-X: On Scaling up a Multilingual Vision and Language Model",
    "https://arxiv.org/abs/2305.18565",
    Year = 2023,
    Authors = "Chen et al."
)]
[PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 1e-4, MinLearningRate = 0,
                DecayRate = 1.0, Schedule = LearningRateSchedulerType.Polynomial,
                Phase = TrainingPhase.FineTuning,
                Provenance = RecipeProvenance.PerDataset,
                Source = "Chen et al. 2023, Table 20: fine-tuning decays the learning rate linearly "
                        + "from 1e-4 to zero, over a number of steps that differs per benchmark -- 10k "
                        + "for COCO, 20k for VQAv2 and the multitask settings, 5k for the rest -- which "
                        + "is what the per-dataset provenance records. The optimizer is left unspecified "
                        + "because this table names none.")]
public partial class PaLIX<T> : VisionLanguageModelBase<T>, IGenerativeVisionLanguageModel<T>
{
    private readonly PaLIXOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public PaLIX(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        PaLIXOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new PaLIXOptions();
        Options = _options;
        _useNativeMode = false;
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        PromptVocabularySize = _options.VocabSize;
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    public PaLIX(
        NeuralNetworkArchitecture<T> architecture,
        PaLIXOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new PaLIXOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this));
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        PromptVocabularySize = _options.VocabSize;
        InitializeLayers();
    }

    /// <inheritdoc />
    public int EmbeddingDimension => _options.DecoderDim;
    int IVisualEncoder<T>.ImageSize => _options.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;
    /// <inheritdoc />
    public int MaxGenerationLength => _options.MaxGenerationLength;
    /// <inheritdoc />
    public int DecoderEmbeddingDim => _options.DecoderDim;

    /// <inheritdoc />
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return L2Normalize(OnnxModel.Run(p));
        var c = p;
        for (int i = 0; i < _encoderLayerEnd; i++)
            c = Layers[i].Forward(c);
        return L2Normalize(c);
    }

    /// <summary>
    /// Generates text using PaLI-X's scaled ViT-22B + UL2 architecture.
    /// PaLI-X (Chen et al., 2023) scales PaLI to 55B parameters with:
    /// (1) ViT-22B vision encoder (largest dense ViT) for rich visual features,
    /// (2) Linear projection maps ViT-22B features to UL2 embedding dimension,
    /// (3) Visual tokens prepended to text input for UL2 encoder processing,
    /// (4) UL2 decoder with mixture-of-denoisers training: R-denoiser (regular
    ///     span corruption), S-denoiser (sequential prefix LM), X-denoiser
    ///     (extreme span corruption) for robust multi-task generation,
    /// (5) Component-wise fine-tuning: ViT-22B and UL2 can be unfrozen/frozen
    ///     independently per task for optimal downstream transfer.
    /// </summary>
    /// <exception cref="NotSupportedException">Always in native mode, until the model is rebuilt after its paper.</exception>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(p);

        throw TextUnavailable();
    }

    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
            return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            _encoderLayerEnd = Layers.Count / 2;
        }
        else
        {
            Layers.AddRange(
                LayerHelper<T>.CreateDefaultEncoderDecoderVLMLayers(
                    _options.VisionDim,
                    _options.DecoderDim,
                    _options.NumVisionLayers,
                    _options.NumDecoderLayers,
                    _options.NumHeads,
                    _options.DropoutRate
                )
            );
            ComputeEncoderDecoderBoundary();
        }
    }

    private void ComputeEncoderDecoderBoundary()
    {
        int lpb = _options.DropoutRate > 0 ? 6 : 5;
        _encoderLayerEnd =
            1
            + _options.NumVisionLayers * lpb
            + (_options.VisionDim != _options.DecoderDim ? 1 : 0);
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        var c = input;
        foreach (var l in Layers)
            c = l.Forward(c);
        return c;
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessImage(Tensor<T> image) =>
        NormalizeImage(image, _options.ImageMean, _options.ImageStd);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "PaLI-X-Native" : "PaLI-X-ONNX",
            Description =
                "PaLI-X: On Scaling up a Multilingual Vision and Language Model (Chen et al., 2023)",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "PaLI-X";
        m.AdditionalInfo["GenerativeType"] = nameof(AiDotNet.VisionLanguage.Encoders.GenerativeArchitectureType.EncoderDecoder);
        return m;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(PaLIX<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        base.Dispose(disposing);
    }
}
