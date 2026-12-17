using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Data.Structures;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of Attentive Neural Process (ANP) (Kim et al., ICLR 2019).
/// Adds cross-attention from targets to context for better predictions on top of NP.
/// </summary>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Attentive Neural Processes",
    "https://arxiv.org/abs/1901.05761",
    Year = 2019,
    Authors = "Hyunjik Kim, Andriy Mnih, Jonathan Schwarz, et al.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class ANPAlgorithm<T, TInput, TOutput> : NeuralProcessBase<T, TInput, TOutput>
{
    private readonly ANPOptions<T, TInput, TOutput> _anpOptions;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.ANP;

    /// <summary>Initializes a new ANP meta-learner.</summary>
    /// <param name="options">The ANP options.</param>
    /// <exception cref="ArgumentOutOfRangeException">A width or the head count is not positive.</exception>
    public ANPAlgorithm(ANPOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.Regression),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
               options.RepresentationDim)
    {
        if (options.RepresentationDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "RepresentationDim must be positive.");
        if (options.LatentDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "LatentDim must be positive.");
        if (options.NumAttentionHeads <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "NumAttentionHeads must be positive.");

        _anpOptions = options;
    }

    /// <summary>
    /// The attentive neural process (Kim et al. 2019): the deterministic path is multi-head cross-attention from each
    /// target's embedding to the context embeddings over the context representations, so every target gets its own
    /// representation, and the latent path is the NP's global latent. Training minimizes the negative ELBO with one
    /// posterior draw per task, as the paper does; prediction averages ten prior draws.
    /// </summary>
    private protected override NeuralProcessSpec ProcessSpec => new NeuralProcessSpec(
        RepresentationDim,
        latent: _anpOptions.LatentDim,
        attentionHeads: _anpOptions.NumAttentionHeads,
        predictiveSamples: 10);

    /// <summary>
    /// Meta-trains the attentive neural process: the negative ELBO of each task's query targets given its support set
    /// trains the attention, the encoders, the decoder and the embedding network.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
        => StandardNPMetaTrain(taskBatch, _anpOptions.OuterLearningRate);

    /// <summary>Conditions the process on the support set; the adapted model attends to it for every prediction.</summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
        => StandardNPAdapt(task);
}
