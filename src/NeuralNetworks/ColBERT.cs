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
/// ColBERT: search with one small vector per token, compared by late interaction (Khattab and Zaharia 2020).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// BERT's token states pass a linear layer to <see cref="ColBERTOptions.OutputDimension"/> values and are normalized. A query and
/// a document score the sum, over the query's tokens, of the best match among the document's tokens. <c>Predict</c> takes ids
/// <c>[batch, length]</c> and returns <c>[batch, length, OutputDimension]</c>, zero where a token doesn't count (padding, and
/// punctuation of documents).
/// </para>
/// <para>
/// Training takes groups <c>[batch, 2 or more, length]</c> from <see cref="TransformerEmbeddingNetwork{T}.TokenizeGroups"/>: a
/// query, a relevant document and irrelevant ones. The relevant document must score highest within its group.
/// </para>
/// <para>
/// <b>For Beginners:</b> Other models squeeze a whole document into one vector. ColBERT keeps one per word, so each word of your
/// question can look for its best match in the document. That finds more, and needs more storage.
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
[ResearchPaper("ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT", "https://arxiv.org/abs/2004.12832", Year = 2020, Authors = "Omar Khattab, Matei Zaharia")]
public partial class ColBERT<T> : TransformerEmbeddingNetwork<T>
{
    private readonly ColBERTOptions _options;

    /// <summary>
    /// Creates the model with its default options.
    /// </summary>
    public ColBERT()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 768,
            outputSize: new ColBERTOptions().OutputDimension))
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
    public ColBERT(
        NeuralNetworkArchitecture<T> architecture,
        ColBERTOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, options ?? new ColBERTOptions(), tokenizer, optimizer, lossFunction)
    {
        _options = (ColBERTOptions)Options;
    }

    private Tensor<T>? _punctuation;

    /// <inheritdoc/>
    private protected override int EmbeddingWidth(TransformerEmbeddingOptions options) => ((ColBERTOptions)options).OutputDimension;

    /// <inheritdoc/>
    private protected override double PublishedLearningRate(TransformerEmbeddingOptions options) => 3e-6;

    /// <inheritdoc/>
    private protected override IReadOnlyList<LayerBase<T>> CreateHeads(TransformerEmbeddingOptions options)
        => new[] { Dense(options.EmbeddingDimension, ((ColBERTOptions)options).OutputDimension, new IdentityActivation<T>(), BiasMode.Never) };

    /// <inheritdoc/>
    private protected override int HeadCount => 1;

    /// <inheritdoc/>
    /// <remarks>
    /// A query is <c>[CLS] [Q] text [SEP]</c> filled up to <see cref="ColBERTOptions.MaxQueryLength"/> with <c>[MASK]</c>, whose
    /// vectors take part in the score (Sec. 3.2, query augmentation); a document is <c>[CLS] [D] text [SEP]</c>.
    /// </remarks>
    private protected override List<int> EncodeText(string text, bool isQuery)
    {
        int length = isQuery ? _options.MaxQueryLength : _options.MaxDocumentLength;
        var ids = EncodeWithin(text, length - 1);
        if (ids.Count == 0)
            throw new InvalidOperationException("ColBERT needs a BERT-style tokenizer, which starts every text with [CLS].");
        ids.Insert(1, isQuery ? _options.QueryMarkerTokenId : _options.DocumentMarkerTokenId);
        while (isQuery && ids.Count < length)
            ids.Add(_options.MaskTokenId);
        return ids;
    }

    /// <summary>
    /// Embeds a document: one normalized vector per token, punctuation left out.
    /// </summary>
    /// <param name="text">The document.</param>
    /// <returns>One row per kept token.</returns>
    public Matrix<T> EmbedLateInteraction(string text) => EmbedTokens(text, isQuery: false);

    /// <summary>
    /// Embeds a query: <see cref="ColBERTOptions.MaxQueryLength"/> normalized vectors, those of the <c>[MASK]</c> tokens that fill
    /// it up included.
    /// </summary>
    /// <param name="query">The query.</param>
    /// <returns>One row per token.</returns>
    public Matrix<T> EmbedQueryLateInteraction(string query) => EmbedTokens(query, isQuery: true);

    private Matrix<T> EmbedTokens(string text, bool isQuery)
    {
        var ids = PadRows(new[] { EncodeText(text, isQuery) });
        var vectors = Predict(ids);
        double[] kept = ConversionsHelper.ToDoubles<T>(TokenMask(ids).Contiguous().AsSpan());
        int length = ids.Shape[1];
        var rows = Engine.Reshape(vectors, new[] { length, _options.OutputDimension }).ToMatrix();
        var picks = Enumerable.Range(0, length).Where(i => kept[i] != 0).ToList();
        var result = new Matrix<T>(picks.Count, _options.OutputDimension);
        for (int i = 0; i < picks.Count; i++)
            result.SetRow(i, rows.GetRow(picks[i]));
        return result;
    }

    /// <inheritdoc/>
    private protected override Tensor<T> Represent(Tensor<T> ids)
    {
        var states = Encode(ids);
        int rows = states.Shape[0], length = states.Shape[1], width = states.Shape[2];
        var projected = Engine.Reshape(Head(0).Forward(Engine.Reshape(states, new[] { rows * length, width })),
            new[] { rows, length, _options.OutputDimension });
        if (_options.NormalizeEmbeddings) projected = Normalize(projected);
        var kept = Engine.TensorBroadcastTo(Engine.Reshape(TokenMask(ids), new[] { rows, length, 1 }), projected.Shape.ToArray());
        return Engine.TensorMultiply(projected, kept);
    }

    /// <inheritdoc/>
    private protected override Tensor<T>? AttentionMask(Tensor<T> ids)
    {
        var mask = PaddingMask(ids);
        if (_options.AttendToMaskTokens) return mask;
        var notMask = Engine.TensorNotEquals(ids, NumOps.FromDouble(_options.MaskTokenId));
        return KeepFirst(mask is null ? notMask : Engine.TensorMultiply(mask, notMask));
    }

    /// <summary>1 for tokens whose vectors count in the score: not padding, and not a document's punctuation.</summary>
    private Tensor<T> TokenMask(Tensor<T> ids)
    {
        int rows = ids.Shape[0], length = ids.Shape[1];
        var mask = PaddingMask(ids) ?? Tensor<T>.CreateDefault(new[] { rows, length }, NumOps.One);
        if (!_options.MaskPunctuation || length < 2) return mask;
        var marks = _punctuation ??= PunctuationIds();
        if (marks.Length == 0) return mask;
        var each = Engine.TensorEquals(
            Engine.TensorBroadcastTo(Engine.Reshape(ids, new[] { rows, length, 1 }), new[] { rows, length, marks.Length }),
            Engine.TensorBroadcastTo(marks, new[] { rows, length, marks.Length }));
        var isMark = Engine.ReduceMax(each, new[] { 2 }, false);
        var isDocument = Engine.TensorBroadcastTo(
            Engine.TensorEquals(Engine.TensorNarrow(ids, 1, 1, 1).Contiguous(), NumOps.FromDouble(_options.DocumentMarkerTokenId)), new[] { rows, length });
        var dropped = Engine.TensorMultiply(isMark, isDocument);
        return Engine.TensorMultiply(mask, Engine.ScalarMinusTensor(NumOps.One, dropped));
    }

    private Tensor<T> PunctuationIds()
    {
        var ids = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
            .Select(mark => Tokenizer.Encode(mark.ToString(), new Tokenization.Models.EncodingOptions { AddSpecialTokens = false }).TokenIds)
            .Where(tokens => tokens.Count == 1 && tokens[0] < _options.VocabSize)
            .Select(tokens => (double)tokens[0]).Distinct().ToArray();
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(ids), new[] { 1, 1, ids.Length });
    }

    /// <inheritdoc/>
    /// <remarks>ColBERT has no single vector; this is the mean of the document's token vectors, normalized, for uses that need one.</remarks>
    private protected override Tensor<T> SentenceVectors(Tensor<T> prediction)
        => Normalize(Engine.ReduceSum(prediction, new[] { 1 }, false));

    /// <inheritdoc/>
    private protected override void CheckGroups(Tensor<T> input, Tensor<T> target)
    {
        if (input.Shape[1] < 3)
            throw new ArgumentException("ColBERT trains on a query, a relevant document and at least one irrelevant document per group.", nameof(input));
    }

    /// <summary>Softmax cross-entropy over the scores of a query's relevant and irrelevant documents (Sec. 3.3).</summary>
    private protected override Tensor<T> GroupLoss(IReadOnlyList<Tensor<T>> data)
    {
        var ids = data[0];
        int batch = ids.Shape[0], size = ids.Shape[1], length = ids.Shape[2], documents = size - 1, width = _options.OutputDimension;
        var flat = Engine.Reshape(ids, new[] { batch * size, length });
        var vectors = Engine.Reshape(Represent(flat), new[] { batch, size, length, width });
        var kept = Engine.Reshape(TokenMask(flat), new[] { batch, size, length });

        var queries = Member(vectors, 0);
        var texts = Engine.Reshape(Engine.TensorNarrow(vectors, 1, 1, documents).Contiguous(), new[] { batch, documents * length, width });
        var similarity = Engine.BatchMatMul(queries, Engine.TensorPermute(texts, new[] { 0, 2, 1 }).Contiguous());
        var textKept = Engine.TensorBroadcastTo(
            Engine.Reshape(Engine.TensorNarrow(kept, 1, 1, documents).Contiguous(), new[] { batch, 1, documents * length }), similarity.Shape.ToArray());
        similarity = Engine.TensorWhere(textKept, similarity, Tensor<T>.CreateDefault(similarity.Shape.ToArray(), NumOps.FromDouble(-9999)));
        var best = Engine.ReduceMax(Engine.Reshape(similarity, new[] { batch, length, documents, length }), new[] { 3 }, false);
        var queryKept = Engine.TensorBroadcastTo(Engine.Reshape(Member(kept, 0), new[] { batch, length, 1 }), best.Shape.ToArray());
        var scores = Engine.ReduceSum(Engine.TensorMultiply(best, queryKept), new[] { 1 }, false);
        return CrossEntropy(Scale(scores), new Tensor<T>(new[] { batch }));
    }

    /// <inheritdoc/>
    private protected override void LoadHeads(TorchTensorSource source, TransformerEmbeddingOptions options)
    {
        if (source.Contains("linear.weight"))
            TextToSpeech.CodecBased.TorchParameters.Linear(Engine, (DenseLayer<T>)Head(0), options.EmbeddingDimension,
                ((ColBERTOptions)options).OutputDimension, source, "linear.weight", null);
    }

    /// <summary>
    /// Scores a document for a query: for each query vector its largest dot product with a document vector, summed up.
    /// </summary>
    /// <param name="queryEmbeddings">The query's vectors, from <see cref="EmbedQueryLateInteraction"/>.</param>
    /// <param name="docEmbeddings">The document's vectors, from <see cref="EmbedLateInteraction"/>.</param>
    /// <returns>The score; higher is more relevant.</returns>
    public T LateInteractionScore(Matrix<T> queryEmbeddings, Matrix<T> docEmbeddings)
    {
        if (queryEmbeddings.Rows == 0) return NumOps.Zero;
        if (docEmbeddings.Rows > 0 && queryEmbeddings.Columns == 0 && docEmbeddings.Columns == 0)
            return NumOps.Zero;

        // Keep at most 1M token-pair scores live, independent of the full token counts.
        const int MaxScoreElements = 1048576;
        const int QueryBlockSize = 128;
        var queries = Tensor<T>.FromMatrix(queryEmbeddings);
        var documents = Tensor<T>.FromMatrix(docEmbeddings);
        var blockScores = new List<T>();
        for (int queryStart = 0; queryStart < queryEmbeddings.Rows;)
        {
            int queryCount = Math.Min(QueryBlockSize, queryEmbeddings.Rows - queryStart);
            var queryBlock = Engine.TensorSlice(queries, [queryStart, 0], [queryCount, queryEmbeddings.Columns]);
            var best = new Tensor<T>([queryCount]);
            best.Fill(NumOps.MinValue);
            int documentBlockSize = Math.Max(1, MaxScoreElements / queryCount);
            for (int documentStart = 0; documentStart < docEmbeddings.Rows;)
            {
                int documentCount = Math.Min(documentBlockSize, docEmbeddings.Rows - documentStart);
                var documentBlock = Engine.TensorSlice(documents, [documentStart, 0],
                    [documentCount, docEmbeddings.Columns]);
                var scores = Engine.TensorMatMul(queryBlock, Engine.TensorTranspose(documentBlock));
                var floor = new Tensor<T>(scores._shape);
                floor.Fill(NumOps.MinValue);
                scores = Engine.TensorWhere(Engine.TensorIsNan(scores), floor, scores);
                best = Engine.TensorMax(best, Engine.ReduceMax(scores, new[] { 1 }, false));
                documentStart += documentCount;
            }
            blockScores.Add(Engine.TensorSum(best));
            queryStart += queryCount;
        }
        return Engine.TensorSum(new Tensor<T>(blockScores.ToArray(), [blockScores.Count]));
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.Name = "ColBERT";
        metadata.Description = "ColBERT late interaction multi-vector embedding model";
        metadata.AdditionalInfo["OutputDimension"] = _options.OutputDimension;
        return metadata;
    }
}
