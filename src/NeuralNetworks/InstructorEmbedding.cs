using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Instructor: embeddings that follow a written instruction (Su et al. 2022, One Embedder, Any Task).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// An instruction such as "Represent the question for retrieving documents:" goes before the text. The text's token states see it
/// through attention, but only they are averaged; a linear layer without bias and normalization follow.
/// </para>
/// <para>
/// Training takes groups <c>[batch, 3, length]</c> from <see cref="TransformerEmbeddingNetwork{T}.TokenizeGroups"/>: a query, its match
/// and a hard negative. Among token ids, those of an instruction are given plus <c>VocabSize</c>, which tells them from the text's.
/// </para>
/// <para>
/// <b>Not yet verified against the published model.</b> The paper builds on GTR, whose encoder is T5; this class has a BERT
/// encoder and tokenizer. The instruction handling, pooling and loss are the paper's, and the model trains, saves and loads,
/// but its embeddings are not those of the published models. Asking for their weights with
/// <see cref="TransformerEmbeddingOptions.PretrainedModelPath"/> is an error.
/// </para>
/// <para>
/// <b>For Beginners:</b> One sentence can matter for different reasons: its topic, its mood, the question it answers. You tell this
/// model in plain words what you need, and it embeds the text for that purpose.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.EmbeddingModel)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("One Embedder, Any Task: Instruction-Finetuned Text Embeddings", "https://arxiv.org/abs/2212.09741", Year = 2023, Authors = "Hongjin Su, Weijia Shi, Jungo Kasai, Yizhong Wang, Yushi Hu, Mari Ostendorf, Wen-tau Yih, Noah A. Smith, Luke Zettlemoyer, Tao Yu")]
public partial class InstructorEmbedding<T> : TransformerEmbeddingNetwork<T>
{
    private readonly InstructorEmbeddingOptions _options;

    /// <summary>
    /// Creates the model with its default options.
    /// </summary>
    public InstructorEmbedding()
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
    /// <param name="tokenizer">Turns text into token ids; null uses BERT's.</param>
    /// <param name="optimizer">The optimizer; null uses Adam with the published learning rate.</param>
    /// <param name="lossFunction">Compares embeddings with target embeddings when training on single texts; null uses the
    /// mean squared error.</param>
    public InstructorEmbedding(
        NeuralNetworkArchitecture<T> architecture,
        InstructorEmbeddingOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, options ?? new InstructorEmbeddingOptions(), tokenizer, optimizer, lossFunction)
    {
        _options = (InstructorEmbeddingOptions)Options;
    }

    /// <inheritdoc/>
    private protected override IReadOnlyList<LayerBase<T>> CreateHeads(TransformerEmbeddingOptions options)
        => new[] { Dense(options.EmbeddingDimension, options.EmbeddingDimension, new IdentityActivation<T>(), BiasMode.Never) };

    /// <inheritdoc/>
    private protected override int HeadCount => 1;

    /// <summary>Refuses the published weights: they belong to a T5 encoder, which this class doesn't have yet.</summary>
    private protected override void LoadWeights(TorchTensorSource source, TransformerEmbeddingOptions options)
        => throw new NotSupportedException(
            "InstructorEmbedding cannot load pretrained weights yet: the published Instructor models use a T5 encoder and this " +
            "class has a BERT encoder. Leave PretrainedModelPath empty to train it from scratch.");

    /// <inheritdoc/>
    private protected override Tensor<T> Represent(Tensor<T> ids)
    {
        var projected = Head(0).Forward(Pool(ids));
        return _options.NormalizeEmbeddings ? Normalize(projected) : projected;
    }

    /// <inheritdoc/>
    private protected override Tensor<T> Encode(Tensor<T> ids)
        => base.Encode(Engine.TensorSubtract(ids, Engine.TensorMultiplyScalar(IsInstruction(ids), NumOps.FromDouble(_options.VocabSize))));

    /// <summary>1 for the tokens of an instruction and 0 for others.</summary>
    private Tensor<T> IsInstruction(Tensor<T> ids) => Engine.TensorGreaterThan(ids, NumOps.FromDouble(_options.VocabSize - 0.5));

    /// <inheritdoc/>
    private protected override Tensor<T>? PoolingMask(Tensor<T> ids)
    {
        var text = Engine.ScalarMinusTensor(NumOps.One, IsInstruction(ids));
        return PaddingMask(ids) is { } mask ? Engine.TensorMultiply(mask, text) : text;
    }

    /// <summary>
    /// Embeds a text for the purpose an instruction describes.
    /// </summary>
    /// <param name="text">The text.</param>
    /// <param name="instruction">The instruction; null uses <see cref="InstructorEmbeddingOptions.DefaultInstruction"/>.</param>
    /// <returns>The embedding.</returns>
    public Vector<T> EmbedWithInstruction(string text, string? instruction = null)
        => EmbedRows(new[] { EncodeWithInstruction(text, instruction ?? _options.DefaultInstruction) }).GetRow(0);

    /// <inheritdoc/>
    private protected override List<int> EncodeText(string text, bool isQuery) => EncodeWithInstruction(text, _options.DefaultInstruction);

    /// <summary>
    /// The ids of the instruction and the text in one sequence. A sequence too long loses the text's end, as in the official program;
    /// an instruction that leaves no room for the text is refused.
    /// </summary>
    private List<int> EncodeWithInstruction(string text, string instruction)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        // The official program counts the instruction's tokens without the closing special token and leaves those out.
        var closed = EncodeWithin(string.Empty, MaxTokens);
        int count = EncodeContent(instruction).Count + Math.Max(0, closed.Count - 1);
        var ids = EncodeWithin(instruction + text, MaxTokens);
        if (count >= ids.Count)
            throw new ArgumentException($"The instruction takes {count} of {MaxTokens} tokens and leaves none for the text.", nameof(instruction));
        for (int i = 0; i < count; i++)
            ids[i] += _options.VocabSize;
        return ids;
    }

    /// <inheritdoc/>
    private protected override void CheckGroups(Tensor<T> input, Tensor<T> target)
    {
        if (input.Shape[1] != 3)
            throw new ArgumentException("Instructor trains on a query, its match and a hard negative per group.", nameof(input));
    }

    /// <summary>
    /// The query must find its match among all hard negatives of the batch, and the match its query among all queries.
    /// </summary>
    private protected override Tensor<T> ContrastiveLoss(Tensor<T> groups)
    {
        int batch = groups.Shape[0], width = groups.Shape[2];
        var vectors = Engine.Reshape(Normalize(Head(0).Forward(Engine.Reshape(groups, new[] { batch * 3, width }))), groups.Shape.ToArray());
        Tensor<T> queries = Member(vectors, 0), matches = Member(vectors, 1), negatives = Member(vectors, 2);
        var own = Engine.ReduceSum(Engine.TensorMultiply(queries, matches), new[] { 1 }, true);
        var others = Engine.TensorMatMul(queries, Engine.TensorTranspose(negatives));
        var forward = CrossEntropy(Scale(Engine.TensorConcatenate(new[] { own, others }, 1)), new Tensor<T>(new[] { batch }));
        var backward = CrossEntropy(Scale(Engine.TensorMatMul(matches, Engine.TensorTranspose(queries))), Engine.TensorArange<T>(0, batch));
        return Engine.TensorAdd(forward, backward);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.Name = "InstructorEmbedding";
        metadata.Description = "Instruction-tuned embedding model with a BERT encoder (the published models use T5)";
        metadata.AdditionalInfo["DefaultInstruction"] = _options.DefaultInstruction;
        return metadata;
    }
}
