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
/// SimCSE: sentence embeddings learned by telling each sentence from the others of its batch (Gao et al. 2021).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// The embedding is the state of the <c>[CLS]</c> token. In training a dense tanh layer follows it; the supervised model keeps
/// that layer afterwards and the unsupervised one drops it, as the published models do.
/// </para>
/// <para>
/// Unsupervised training takes sentences <c>[batch, length]</c>: each is encoded twice, and the two different dropout masks make
/// the pair to match. Supervised training takes groups <c>[batch, 2 or 3, length]</c>: a sentence, one it entails, and optionally
/// one it contradicts (see <see cref="TransformerEmbeddingNetwork{T}.TokenizeGroups"/>). Neither reads the target.
/// </para>
/// <para>
/// <b>For Beginners:</b> SimCSE learns that a sentence should resemble itself and differ from other sentences. That simple
/// exercise, without any labels, already gives embeddings that compare meanings well.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.EmbeddingModel)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SimCSE: Simple Contrastive Learning of Sentence Embeddings", "https://arxiv.org/abs/2104.08821", Year = 2022, Authors = "Tianyu Gao, Xingcheng Yao, Danqi Chen")]
public partial class SimCSE<T> : TransformerEmbeddingNetwork<T>
{
    private readonly SimCSEOptions _options;

    /// <summary>
    /// Creates the model with its default options.
    /// </summary>
    public SimCSE()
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
    public SimCSE(
        NeuralNetworkArchitecture<T> architecture,
        SimCSEOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, options ?? new SimCSEOptions(), tokenizer, optimizer, lossFunction)
    {
        _options = (SimCSEOptions)Options;
    }

    /// <inheritdoc/>
    private protected override double PublishedLearningRate(TransformerEmbeddingOptions options)
        => options is SimCSEOptions { Type: SimCSEType.Supervised } ? 5e-5 : 3e-5;

    /// <inheritdoc/>
    private protected override IReadOnlyList<LayerBase<T>> CreateHeads(TransformerEmbeddingOptions options)
        => new[] { Dense(options.EmbeddingDimension, options.EmbeddingDimension, new TanhActivation<T>()) };

    /// <inheritdoc/>
    private protected override int HeadCount => 1;

    /// <inheritdoc/>
    private protected override Tensor<T> Represent(Tensor<T> ids)
    {
        var pooled = Pool(ids);
        if (_options.Type == SimCSEType.Supervised)
            pooled = Head(0).Forward(pooled);
        return _options.NormalizeEmbeddings ? Normalize(pooled) : pooled;
    }

    /// <inheritdoc/>
    private protected override bool TrainsOwnObjective(Tensor<T> input)
        => input.Rank == 3 || (_options.Type == SimCSEType.Unsupervised && input.Rank == 2);

    /// <inheritdoc/>
    private protected override void CheckGroups(Tensor<T> input, Tensor<T> target)
    {
        if (_options.Type == SimCSEType.Supervised)
        {
            base.CheckGroups(input, target);
            return;
        }

        if (input.Rank == 3 && input.Shape[1] != 1)
            throw new ArgumentException(
                "Unsupervised SimCSE pairs a sentence with itself and takes [batch, length]; set Type to Supervised to train on " +
                "groups of sentences.", nameof(input));
        if (input.Shape[0] < 2)
            throw new ArgumentException("Unsupervised SimCSE tells each sentence from the others of its batch; the batch needs at least 2.", nameof(input));
    }

    /// <inheritdoc/>
    private protected override Tensor<T> GroupLoss(IReadOnlyList<Tensor<T>> data)
    {
        if (_options.Type == SimCSEType.Supervised) return base.GroupLoss(data);
        int batch = data[0].Shape[0], length = data[0].Shape[data[0].Rank - 1];
        var ids = Engine.Reshape(data[0], new[] { batch, length });
        var pooled = Pool(Engine.TensorConcatenate(new[] { ids, ids }, 0));
        return ContrastiveLoss(Engine.TensorPermute(
            Engine.Reshape(pooled, new[] { 2, batch, pooled.Shape[1] }), new[] { 1, 0, 2 }).Contiguous());
    }

    /// <inheritdoc/>
    private protected override Tensor<T> ContrastiveLoss(Tensor<T> groups)
    {
        int width = groups.Shape[2];
        var projected = Head(0).Forward(Engine.Reshape(groups, new[] { groups.Length / width, width }));
        return InBatchLoss(Normalize(Engine.Reshape(projected, groups.Shape.ToArray())), _options.HardNegativeWeight);
    }

    /// <inheritdoc/>
    private protected override void LoadHeads(TorchTensorSource source, TransformerEmbeddingOptions options)
    {
        string? name = source.Contains("mlp.dense.weight") ? "mlp.dense"
            : source.Contains("pooler.dense.weight") ? "pooler.dense"
            : source.Contains("bert.pooler.dense.weight") ? "bert.pooler.dense" : null;
        if (name is null) return;
        TextToSpeech.CodecBased.TorchParameters.Linear(Engine, (DenseLayer<T>)Head(0), options.EmbeddingDimension,
            options.EmbeddingDimension, source, $"{name}.weight", $"{name}.bias");
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.Name = "SimCSE";
        metadata.Description = "SimCSE contrastive sentence embedding model";
        metadata.AdditionalInfo["SimCSEType"] = _options.Type.ToString();
        metadata.AdditionalInfo["DropoutRate"] = _options.DropoutRate;
        return metadata;
    }
}
