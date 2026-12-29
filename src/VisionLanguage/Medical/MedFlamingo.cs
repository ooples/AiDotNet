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

namespace AiDotNet.VisionLanguage.Medical;

/// <summary>
/// Med-Flamingo: few-shot medical visual question answering via Flamingo architecture.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Med-Flamingo (2023) adapts the OpenFlamingo architecture for few-shot medical visual question
/// answering. It uses gated cross-attention layers to interleave medical image features with
/// text tokens and a perceiver resampler to compress visual information, enabling the model
/// to learn from just a few medical image-text examples without extensive fine-tuning.
/// </para>
/// <para>
/// The published language model is not implemented yet: training, <c>Predict</c> and <c>EncodeImage</c> run a generic
/// vision-language layer stack, and the methods that would give this model's answer throw <see cref="NotSupportedException"/>.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Med-Flamingo: A Multimodal Medical Few-shot Learner (Various, 2023)"</item></list></para>
/// <para><b>For Beginners:</b> Med-Flamingo is a vision-language model for few-shot medical
/// visual question answering using the Flamingo architecture. Default values follow the
/// original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Med-Flamingo model for few-shot medical visual question answering
/// // with gated cross-attention and perceiver resampler from OpenFlamingo
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new MedFlamingo&lt;double&gt;(architecture, new MedFlamingoOptions());
/// var scan = Tensor&lt;double&gt;.CreateRandom(3, 224, 224);   // [3, H, W] RGB, the architecture's input size
/// Tensor&lt;double&gt; features = model.EncodeImage(scan);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Med-Flamingo: A Multimodal Medical Few-shot Learner",
    "https://arxiv.org/abs/2307.15189",
    Year = 2023,
    Authors = "Moor et al."
)]
[PaperOptimizer(OptimizerKind.Adam8Bit, GradientAccumulationSteps = 50,
                Source = "Moor et al. 2023, Sec. 3: the 8-bit AdamW optimizer with 50 gradient "
                        + "accumulation steps, pre-training for 2700 steps from the OpenFlamingo "
                        + "checkpoint. The paper states no learning rate, and its batch figures are "
                        + "per-device, so neither is declared.")]
public partial class MedFlamingo<T> : VisionLanguageModelBase<T>, IMedicalVLM<T>
{
    private readonly MedFlamingoOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    public MedFlamingo(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        MedFlamingoOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new MedFlamingoOptions();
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

    public MedFlamingo(
        NeuralNetworkArchitecture<T> architecture,
        MedFlamingoOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new MedFlamingoOptions();
        Options = _options;
        _useNativeMode = true;
        // Declared, not routed. The paper's "8-bit AdamW" is a memory-reduction form of AdamW --
        // the same algorithm with quantized moment state -- adopted to fit the model on the
        // authors' hardware, and it states no learning rate at all. Building it here would swap
        // this model's AdamW for block-quantized Adam8Bit at the library's default rate, which is
        // a numerical change with nothing in the paper behind it: it drove the memorization probe
        // to NaN by step 100 and made every training step 2.5x slower. Verifying instead keeps the
        // citation as an assertion over the optimizer this model actually builds, which is what
        // DeepSeek-VL2 and MiniGPT-4 in this same family already do.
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
    public string LanguageModelName => _options.LanguageModelName;
    /// <inheritdoc />
    public string MedicalDomain => _options.MedicalDomain;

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

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">In native mode, because this model's published language model is not
    /// implemented; in ONNX mode when a prompt is given, because the graph receives only the image.</exception>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        return RunAnswerGraph(image, prompt);
    }

    /// <inheritdoc />
    public Tensor<T> AnswerMedicalQuestion(Tensor<T> image, string question)
    {
        ThrowIfDisposed();
        return RunAnswerGraph(image, question);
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
                LayerHelper<T>.CreateDefaultPerceiverResamplerLayers(
                    _options.VisionDim,
                    _options.VisionDim,
                    _options.DecoderDim,
                    _options.NumVisionLayers,
                    6,
                    _options.NumDecoderLayers,
                    64,
                    _options.NumHeads,
                    16,
                    _options.DropoutRate
                )
            );
            ComputeEncoderDecoderBoundary();
        }
    }

    private void ComputeEncoderDecoderBoundary()
    {
        // The vision input projection and blocks, the six perceiver blocks (cross-attention, LayerNorm, self-attention,
        // LayerNorm, Dense, Dense, LayerNorm, optional Dropout), then the decoder-width projection when it differs.
        int lpb = _options.DropoutRate > 0 ? 6 : 5;
        int perceiverBlock = _options.DropoutRate > 0 ? 8 : 7;
        _encoderLayerEnd = 1 + _options.NumVisionLayers * lpb + 6 * perceiverBlock
            + (_options.VisionDim != _options.DecoderDim ? 1 : 0);
    }


    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        var c = NormalizePredictInput(input, _options.ImageMean, _options.ImageStd);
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
            Name = _useNativeMode ? "Med-Flamingo-Native" : "Med-Flamingo-ONNX",
            Description =
                "Med-Flamingo: few-shot medical visual question answering via Flamingo architecture.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Med-Flamingo";
        m.AdditionalInfo["MedicalDomain"] = _options.MedicalDomain;
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(MedFlamingo<T>));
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
