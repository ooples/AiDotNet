using AiDotNet.Attributes;
using AiDotNet.Document.Interfaces;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.Document.PixelToSequence;

/// <summary>
/// Pix2Struct (Lee et al. 2023): reads a screenshot, page or chart as patches of its own shape and writes text about it, without a
/// separate text recognizer.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The network was pretrained to write the HTML behind masked screenshots of web pages. Google publishes checkpoints for document,
/// chart and book cover questions, for captions and for user interfaces (Apache 2.0).
/// </para>
/// <para><b>For Beginners:</b> Download a checkpoint such as <c>google/pix2struct-docvqa-base</c>, then ask it about a page:
/// <code>
/// var options = new Pix2StructOptions
/// {
///     PretrainedModelPath = "checkpoints/pix2struct-docvqa-base",
///     HiddenDim = 768, FeedForwardDim = 2048, NumHeads = 12, NumEncoderLayers = 12, NumDecoderLayers = 12,
/// };
/// var model = new Pix2Struct&lt;float&gt;(architecture, options);
/// var answer = model.AnswerQuestion(page, "What is the invoice total?");
/// </code>
/// </para>
/// <para><b>Reference:</b> "Pix2Struct: Screenshot Parsing as Pretraining for Visual Language Understanding" (ICML 2023),
/// https://arxiv.org/abs/2210.03347</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.TextGeneration)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Pix2Struct: Screenshot Parsing as Pretraining for Visual Language Understanding", "https://doi.org/10.48550/arXiv.2210.03347", Year = 2023, Authors = "Kenton Lee, Mandar Joshi, Iulia Turc, Hexiang Hu, Fangyu Liu, Julian Eisenschlos, Urvashi Khandelwal, Peter Shaw, Ming-Wei Chang, Kristina Toutanova")]
public partial class Pix2Struct<T> : Pix2StructModelBase<T>
{
    private readonly Pix2StructOptions _options;
    private readonly bool _useNativeMode;
    private readonly string? _onnxModelPath;
    private readonly ITokenizer? _tokenizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    private protected override Pix2StructFamilyOptions Settings => _options;

    private protected override bool RunsLayers => _useNativeMode;

    private protected override ITokenizer? TextTokenizer => _tokenizer;

    /// <summary>Runs an exported Pix2Struct model.</summary>
    /// <param name="architecture">The architecture; its layers are not used.</param>
    /// <param name="onnxModelPath">An ONNX graph that takes <c>flattened_patches</c>, <c>attention_mask</c> and
    /// <c>decoder_input_ids</c>, or a folder with Optimum's <c>encoder_model.onnx</c> and <c>decoder_model.onnx</c>.</param>
    /// <param name="tokenizer">Tokenizer of the exported model; without one the text methods do not work.</param>
    /// <param name="options">Sizes of the exported model.</param>
    /// <exception cref="FileNotFoundException">There is no graph at the path.</exception>
    public Pix2Struct(NeuralNetworkArchitecture<T> architecture, string onnxModelPath, ITokenizer? tokenizer = null, Pix2StructOptions? options = null)
        : base(architecture, null, 0)
    {
        _options = options ?? new Pix2StructOptions();
        Options = _options;
        _useNativeMode = false;
        _onnxModelPath = onnxModelPath;
        StartOnnx(onnxModelPath);
        _options.Validate();
        _tokenizer = ResolveTokenizer(tokenizer);
    }

    /// <summary>Creates a Pix2Struct model that can be trained.</summary>
    /// <param name="architecture">The architecture. Layers given in it replace the network of the paper.</param>
    /// <param name="options">Sizes, checkpoint folder and training settings; null uses Pix2Struct-Large.</param>
    /// <param name="tokenizer">Tokenizer for questions and answers; null uses the one in
    /// <see cref="Pix2StructFamilyOptions.PretrainedModelPath"/>. Without one the text methods do not work.</param>
    /// <param name="optimizer">Optimizer; null uses the authors' Adafactor.</param>
    /// <param name="lossFunction">Loss over the scores <c>[word pieces, vocabulary]</c> and the ids, where -100 does not count; null
    /// uses the cross-entropy with <see cref="Pix2StructFamilyOptions.ZLoss"/>.</param>
    public Pix2Struct(
        NeuralNetworkArchitecture<T> architecture,
        Pix2StructOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction, (options ?? new Pix2StructOptions()).MaxGradNorm)
    {
        _options = options ?? new Pix2StructOptions();
        _options.Validate();
        Options = _options;
        _useNativeMode = true;
        _tokenizer = ResolveTokenizer(tokenizer);
        _optimizer = optimizer ?? CreateDefaultOptimizer();
        StartNative();
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => Describe("Pix2Struct", "Pix2Struct, screenshot parsing and visual question answering (ICML 2023)");
}
