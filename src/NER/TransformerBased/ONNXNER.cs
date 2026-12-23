using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NER.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NER.TransformerBased;

/// <summary>
/// Finds named entities with a token classifier that another framework trained and exported to ONNX.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The graph gets the inputs it declares: <c>input_ids</c>, <c>attention_mask</c> (0 on padding) and <c>token_type_ids</c>.
/// Its output <c>logits</c> holds one score per token and label, and <c>Predict</c> returns the best label of each token.
/// This is how Hugging Face's Optimum exports BERT, RoBERTa, DistilBERT and other token classifiers.
/// </para>
/// <para>
/// The label names, vocabulary size and padding id come from the <c>config.json</c> beside the graph, or one folder up. A
/// value you set in the options goes first. Without that file, set <c>NumLabels</c>, <c>LabelNames</c>, <c>VocabularySize</c>
/// and <c>PaddingTokenId</c> yourself; they are BERT's and CoNLL-2003's otherwise.
/// </para>
/// <para>
/// A graph is only for prediction. To train, use the class of the encoder, such as <see cref="BERTNER{T}"/>, with
/// <c>PretrainedModelPath</c>.
/// </para>
/// <para>
/// <b>For Beginners:</b> ONNX is a file format that many frameworks can write. If you have such a file of a model that finds
/// names in text, this class runs it, without PyTorch or TensorFlow.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 512, numClasses: 9);
/// var model = new ONNXNER&lt;float&gt;(architecture, "bert-base-NER/model.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// Citation corrected. arXiv 1901.05350 is "TensorFlow.js: Machine Learning for the Web and Beyond" —
// an unrelated paper. ONNX is not a research paper at all: it is an open specification and toolchain
// with no accompanying publication, so the reference points at the canonical project instead of an
// invented preprint. The year reflects the project's public release rather than a publication date.
[ResearchPaper("ONNX: Open Neural Network Exchange (specification, not a publication)",
    "https://github.com/onnx/onnx",
    Year = 2017,
    Authors = "ONNX Community")]
public class ONNXNER<T> : TransformerNERBase<T>
{
    private readonly string _modelPath;

    /// <summary>
    /// Loads an exported token classifier.
    /// </summary>
    /// <param name="architecture">The network architecture configuration.</param>
    /// <param name="modelPath">Path to the ONNX file.</param>
    /// <param name="options">Optional configuration; what it leaves unset comes from the graph's <c>config.json</c>.</param>
    public ONNXNER(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        TransformerNEROptions? options = null)
        : base(architecture, modelPath, options ?? new TransformerNEROptions(),
            "ONNX-NER", "ONNX Runtime", PublishedEncoder.OfGraph(modelPath))
    {
        _modelPath = modelPath;
    }
}
