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
/// A sentence embedding model whose embeddings can be cut short (Kusupati et al. 2022, Matryoshka Representation Learning).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Training takes groups <c>[batch, texts, length]</c> and adds up the contrastive loss of the first
/// <see cref="MatryoshkaEmbeddingOptions.NestedDimensions"/> values, each normalized on its own.
/// </para>
/// <para>
/// <b>For Beginners:</b> Like nesting dolls, a large embedding holds smaller ones: its first 96 numbers are an embedding too.
/// Search quickly with short ones, then compare the best results with the full ones.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.EmbeddingModel)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Matryoshka Representation Learning", "https://arxiv.org/abs/2205.13147", Year = 2022, Authors = "Aditya Kusupati, Gantavya Bhatt, Aniket Rege, Matthew Wallingford, Aditya Sinha, Vivek Ramanujan, William Howard-Snyder, Kaifeng Chen, Sham Kakade, Prateek Jain, Ali Farhadi")]
public partial class MatryoshkaEmbedding<T> : TransformerEmbeddingNetwork<T>
{
    private readonly MatryoshkaEmbeddingOptions _options;

    /// <summary>
    /// Creates the model with its default options.
    /// </summary>
    public MatryoshkaEmbedding()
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
    public MatryoshkaEmbedding(
        NeuralNetworkArchitecture<T> architecture,
        MatryoshkaEmbeddingOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, options ?? new MatryoshkaEmbeddingOptions(), tokenizer, optimizer, lossFunction)
    {
        _options = (MatryoshkaEmbeddingOptions)Options;
    }

    /// <summary>
    /// Embeds a text and keeps the first <paramref name="dimension"/> values, normalized.
    /// </summary>
    /// <param name="text">The text.</param>
    /// <param name="dimension">How many values to keep, best one of <see cref="MatryoshkaEmbeddingOptions.NestedDimensions"/>.</param>
    /// <returns>The shorter embedding.</returns>
    public Vector<T> EmbedResized(string text, int dimension)
    {
        if (dimension < 1 || dimension > EmbeddingDimension)
            throw new ArgumentOutOfRangeException(nameof(dimension), dimension, $"The dimension must lie in [1, {EmbeddingDimension}].");
        return Embed(text).GetSubVector(0, dimension).SafeNormalize();
    }

    /// <inheritdoc/>
    private protected override Tensor<T> ContrastiveLoss(Tensor<T> groups)
    {
        Tensor<T>? total = null;
        T[]? importance = _options.RelativeImportance is { } weights ? ConversionsHelper.FromDoubles<T>(weights) : null;
        for (int i = 0; i < _options.NestedDimensions.Length; i++)
        {
            var loss = InBatchLoss(Normalize(Engine.TensorNarrow(groups, 2, 0, _options.NestedDimensions[i]).Contiguous()), 0);
            if (importance is not null)
                loss = Engine.TensorMultiplyScalar(loss, importance[i]);
            total = total is null ? loss : Engine.TensorAdd(total, loss);
        }

        return total ?? throw new InvalidOperationException("NestedDimensions is empty.");
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.Name = "MatryoshkaEmbedding";
        metadata.Description = "Matryoshka Representation Learning (nested dimension) model";
        metadata.AdditionalInfo["NestedDimensions"] = _options.NestedDimensions;
        return metadata;
    }
}
