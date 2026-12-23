using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.ModelLoading;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// SPLADE: sparse embeddings with one weight per vocabulary word (Formal et al. 2021).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// BERT's masked-language-model head scores every vocabulary word at every token; a word's weight is the sum (or maximum) over the
/// tokens of <c>log(1 + relu(score))</c>. Texts are compared by the dot product of their weights.
/// </para>
/// <para>
/// Training takes groups <c>[batch, texts, length]</c>: a query, a relevant document and hard negatives. The relevant document must
/// score highest among its hard negatives and the other queries' relevant documents, while a penalty keeps the weights sparse.
/// </para>
/// <para>
/// <b>For Beginners:</b> SPLADE describes a text by a list of words with weights, including fitting words the text doesn't
/// contain. Such lists work with ordinary search engines and can be read by people.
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
[ResearchPaper("SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking", "https://arxiv.org/abs/2107.05720", Year = 2021, Authors = "Thibault Formal, Benjamin Piwowarski, Stephane Clinchant")]
public partial class SPLADE<T> : TransformerEmbeddingNetwork<T>
{
    private readonly SPLADEOptions _options;

    /// <summary>
    /// Creates the model with its default options.
    /// </summary>
    public SPLADE()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: new SPLADEOptions().EmbeddingDimension,
            outputSize: new SPLADEOptions().VocabSize))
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
    public SPLADE(
        NeuralNetworkArchitecture<T> architecture,
        SPLADEOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, options ?? new SPLADEOptions(), tokenizer, optimizer, lossFunction)
    {
        _options = (SPLADEOptions)Options;
    }

    private long _objectiveSteps;

    /// <inheritdoc/>
    private protected override int EmbeddingWidth(TransformerEmbeddingOptions options) => options.VocabSize;

    /// <summary>The head's transform, its normalization, and the bias of each vocabulary word.</summary>
    private protected override IReadOnlyList<LayerBase<T>> CreateHeads(TransformerEmbeddingOptions options)
        => new LayerBase<T>[]
        {
            Dense(options.EmbeddingDimension, options.EmbeddingDimension, new ExactGELUActivation<T>()),
            new LayerNormalizationLayer<T>(options.EmbeddingDimension, 1e-12),
            new VocabularyBiasLayer<T>(options.VocabSize),
        };

    /// <inheritdoc/>
    private protected override int HeadCount => 3;

    /// <inheritdoc/>
    private protected override Tensor<T> Represent(Tensor<T> ids)
    {
        var states = Encode(ids);
        int rows = states.Shape[0], length = states.Shape[1], width = states.Shape[2], words = _options.VocabSize;
        var embedding = Layers.OfType<BertEmbeddingLayer<T>>().FirstOrDefault()
            ?? throw new InvalidOperationException("SPLADE scores words with BERT's word embeddings; the encoder needs a BertEmbeddingLayer.");
        var transformed = Head(1).Forward(Head(0).Forward(Engine.Reshape(states, new[] { rows * length, width })));
        var table = embedding.WordEmbedding.GetMaterializedEmbeddingTable();
        var scores = Head(2).Forward(Engine.TensorMatMul(transformed, Engine.TensorTranspose(table)));
        var weights = Engine.Reshape(Engine.TensorLog1p(Engine.ReLU(scores)), new[] { rows, length, words });
        if (PaddingMask(ids) is { } mask)
            weights = Engine.TensorMultiply(weights, Engine.TensorBroadcastTo(Engine.Reshape(mask, new[] { rows, length, 1 }), weights.Shape.ToArray()));
        var pooled = _options.Pooling == SpladePooling.Sum
            ? Engine.ReduceSum(weights, new[] { 1 }, false)
            : Engine.ReduceMax(weights, new[] { 1 }, false);
        return _options.NormalizeEmbeddings ? Normalize(pooled) : pooled;
    }

    /// <inheritdoc/>
    /// <remarks>The third tensor is the share of the sparsity weights this step uses, which grows quadratically.</remarks>
    private protected override IReadOnlyList<Tensor<T>> ObjectiveData(Tensor<T> input, Tensor<T> target)
    {
        double progress = _options.SparsityWarmupSteps == 0 ? 1.0 : Math.Min(1.0, (_objectiveSteps + 1.0) / _options.SparsityWarmupSteps);
        return new[] { input, target, new Tensor<T>(new[] { NumOps.FromDouble(progress * progress) }, new[] { 1 }) };
    }

    /// <inheritdoc/>
    private protected override void OnObjectiveStep() => _objectiveSteps++;

    /// <summary>The ranking loss (Eq. 5) plus the FLOPS regularization of queries and documents (Eqs. 6 and 7).</summary>
    private protected override Tensor<T> GroupLoss(IReadOnlyList<Tensor<T>> data)
    {
        var ids = data[0];
        int batch = ids.Shape[0], size = ids.Shape[1], length = ids.Shape[2], words = _options.VocabSize;
        var groups = Engine.Reshape(Represent(Engine.Reshape(ids, new[] { batch * size, length })), new[] { batch, size, words });
        var queries = Member(groups, 0);
        var scores = Engine.TensorMatMul(queries, Engine.TensorTranspose(Member(groups, 1)));
        if (size > 2)
        {
            // A query is ranked against its own hard negatives only, not those of the other queries.
            var negatives = Engine.TensorNarrow(groups, 1, 2, size - 2).Contiguous();
            var own = Engine.BatchMatMul(negatives, Engine.Reshape(queries, new[] { batch, words, 1 }));
            scores = Engine.TensorConcatenate(new[] { scores, Engine.Reshape(own, new[] { batch, size - 2 }) }, 1);
        }

        var ranking = CrossEntropy(Scale(scores), Engine.TensorArange<T>(0, batch));
        var documents = Engine.Reshape(Engine.TensorNarrow(groups, 1, 1, size - 1).Contiguous(), new[] { batch * (size - 1), words });
        var sparsity = Engine.TensorAdd(
            Engine.TensorMultiplyScalar(Flops(queries), NumOps.FromDouble(_options.QuerySparsityWeight)),
            Engine.TensorMultiplyScalar(Flops(documents), NumOps.FromDouble(_options.DocumentSparsityWeight)));
        var scaled = Engine.TensorMultiply(Engine.Reshape(sparsity, new[] { 1 }), data[2]);
        return Engine.ReduceSum(Engine.TensorAdd(Engine.Reshape(ranking, new[] { 1 }), scaled), new[] { 0 }, false);
    }

    /// <summary>The sum over the words of their squared mean weight in the batch.</summary>
    private Tensor<T> Flops(Tensor<T> weights)
    {
        var mean = Engine.ReduceMean(weights, new[] { 0 }, false);
        return Engine.ReduceSum(Engine.TensorMultiply(mean, mean), new[] { 0 }, false);
    }

    /// <inheritdoc/>
    private protected override void LoadHeads(TorchTensorSource source, TransformerEmbeddingOptions options)
    {
        if (!source.Contains("cls.predictions.transform.dense.weight"))
            throw new InvalidOperationException(
                "The checkpoint has no masked-language-model head (cls.predictions.*), which SPLADE scores words with.");
        int width = options.EmbeddingDimension;
        TextToSpeech.CodecBased.TorchParameters.Linear(Engine, (DenseLayer<T>)Head(0), width, width, source,
            "cls.predictions.transform.dense.weight", "cls.predictions.transform.dense.bias");
        TextToSpeech.CodecBased.TorchParameters.LayerNorm(Engine, (LayerNormalizationLayer<T>)Head(1), source,
            "cls.predictions.transform.LayerNorm.weight", "cls.predictions.transform.LayerNorm.bias");
        var bias = ((VocabularyBiasLayer<T>)Head(2)).Bias;
        source.CopyTo("cls.predictions.bias", new[] { options.VocabSize }, bias);
        Engine.InvalidatePersistentTensor(bias);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.Name = "SPLADE";
        metadata.Description = "SPLADE (Sparse Lexical and Expansion) retrieval model";
        metadata.AdditionalInfo["VocabSize"] = _options.VocabSize;
        return metadata;
    }
}
