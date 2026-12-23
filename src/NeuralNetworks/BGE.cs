using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// BGE: a general text embedding model (Xiao et al. 2023, C-Pack).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// The embedding is the normalized state of the <c>[CLS]</c> token. Training takes groups <c>[batch, texts, length]</c>: a query, a
/// passage that answers it, and hard negatives; the passage must score highest among all passages of the batch.
/// </para>
/// <para>
/// <b>For Beginners:</b> BGE is made for search. Embed your documents with <c>Embed</c> and a search question with
/// <see cref="EmbedQuery"/>; the documents whose embeddings are most similar to the question's are the best answers.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.EmbeddingModel)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.Ranking)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(// Title corrected to the published form; the arXiv id was already right.
"C-Pack: Packed Resources For General Chinese Embeddings", "https://arxiv.org/abs/2309.07597", Year = 2023, Authors = "Shitao Xiao, Zheng Liu, Peitian Zhang, Niklas Muennighoff")]
public partial class BGE<T> : TransformerEmbeddingNetwork<T>
{
    private readonly BGEOptions _options;

    /// <summary>
    /// Creates the model with its default options.
    /// </summary>
    public BGE()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 768,
            outputSize: 768))
    {
    }

    /// <summary>
    /// Creates the model.
    /// </summary>
    /// <param name="architecture">The architecture; layers it holds replace the encoder.</param>
    /// <param name="options">The model's options; null uses the defaults.</param>
    /// <param name="tokenizer">Turns text into token ids; null uses the published model's.</param>
    /// <param name="optimizer">The optimizer; null uses Adam with the published learning rate.</param>
    /// <param name="lossFunction">Compares embeddings with target embeddings when training on single texts; null uses the
    /// mean squared error.</param>
    public BGE(
        NeuralNetworkArchitecture<T> architecture,
        BGEOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, options ?? new BGEOptions(), tokenizer, optimizer, lossFunction)
    {
        _options = (BGEOptions)Options;
    }

    /// <inheritdoc/>
    private protected override double PublishedLearningRate(TransformerEmbeddingOptions options) => 1e-5;

    /// <inheritdoc/>
    private protected override List<int> EncodeText(string text, bool isQuery)
        => base.EncodeText(isQuery ? ((BGEOptions)Options).QueryInstruction + text : text, isQuery);

    /// <summary>
    /// Embeds a search query: the text after <see cref="BGEOptions.QueryInstruction"/>.
    /// </summary>
    /// <param name="query">The query.</param>
    /// <returns>The embedding, to be compared with those of passages from <c>Embed</c>.</returns>
    public Vector<T> EmbedQuery(string query) => EmbedRows(new[] { EncodeText(query, isQuery: true) }).GetRow(0);

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.Name = "BGE";
        metadata.Description = "BGE (BAAI General Embedding) retrieval model";
        metadata.AdditionalInfo["QueryInstruction"] = _options.QueryInstruction;
        return metadata;
    }
}
