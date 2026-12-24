using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.VisionLanguage.Document;

/// <summary>
/// UReader combines a page overview and position-aware local crops with the mPLUG-Owl language decoder.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Native prediction and supervised training produce the next-token scores for each page.
/// Generation reads the whole prefix, including all regions of each page. Text answers require the
/// matching tokenizer. A single-input ONNX graph receives the image only.</para>
/// <para>Reference: <see href="https://arxiv.org/abs/2310.05126">Ye et al., UReader (2023)</see>.</para>
/// </remarks>
/// <example>
/// <code>
/// // The directory contains a safetensors conversion of UReader v1, the original config
/// // and its LLaMA tokenizer. Explicit selection requires both learned position tables.
/// var reader = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(AiDotNet.ModelLoading.Pretrained.PretrainedSource.Safetensors(directory)
///         .WithArchitecture("UReader"))
///     .BuildForInference();
/// string title = reader.AnswerQuestion(page, "What is the title?");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "UReader: Universal OCR-free Visually-situated Language Understanding",
    "https://arxiv.org/abs/2310.05126",
    Year = 2023,
    Authors = "Ye et al."
)]
[PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 1e-4,
                ReferenceBatchSize = 1024, WarmupSteps = 36, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Ye et al. 2023, Sec. 4.1: a linear warmup of 36 steps to a learning rate of "
                        + "1e-4, followed by cosine decay to 0, at a batch size of 1024. The optimizer "
                        + "is left unspecified because the paper never names one -- declaring a kind "
                        + "here would attribute a choice the authors did not state.")]
public partial class UReader<T> : MPLUGDocOwl<T>
{
    // The clone plan binds the constructor by declared option type. Keep a typed alias
    // to the base snapshot so clones do not fall back to the 7B defaults.
    private readonly UReaderOptions _options;

    /// <summary>Uses an ONNX graph. Generation requires [batch, tokens, vocabulary] logits.</summary>
    public UReader(NeuralNetworkArchitecture<T> architecture, string modelPath, UReaderOptions? options = null)
        : base(architecture, modelPath, options ?? new UReaderOptions()) => _options = (UReaderOptions)Options;

    /// <summary>Uses the native decoder or explicitly supplied feature layers.</summary>
    public UReader(NeuralNetworkArchitecture<T> architecture, UReaderOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, options ?? new UReaderOptions(), optimizer) => _options = (UReaderOptions)Options;

    internal UReader(NeuralNetworkArchitecture<T> architecture, UReaderOptions options, TorchTensorSource weights)
        : base(architecture, options, optimizer: null, weights: weights) => _options = (UReaderOptions)Options;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.Name = IsOnnxMode ? "UReader-ONNX" : "UReader-Native";
        metadata.Description = "UReader: shape-adaptive document understanding with mPLUG-Owl.";
        metadata.AdditionalInfo["Architecture"] = "UReader";
        metadata.AdditionalInfo["ShapeAdaptiveCropping"] = _options.EnableShapeAdaptiveCropping.ToString();
        return metadata;
    }
}
