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

/// <summary>Implementation of Latent Bottlenecked Attentive Neural Processes (Feng et al., ICLR 2023).</summary>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// Title corrected to the published form ("Bottlenecked"). The arXiv id was already correct.
[ResearchPaper("Latent Bottlenecked Attentive Neural Processes",
    "https://arxiv.org/abs/2211.08458",
    Year = 2023,
    Authors = "Leo Feng, Hossein Hajimirsadeghi, Yoshua Bengio, Mohamed Osama Ahmed")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class LBANPAlgorithm<T, TInput, TOutput> : NeuralProcessBase<T, TInput, TOutput>
{
    private readonly LBANPOptions<T, TInput, TOutput> _algoOptions;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.LBANP;

    public LBANPAlgorithm(LBANPOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.Regression),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
               options.RepresentationDim)
    {
        if (options.RepresentationDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "RepresentationDim must be positive.");
        if (options.NumLayers <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "NumLayers must be positive.");
        if (options.NumHeads <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "NumHeads must be positive.");
        if (options.NumLatents <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "NumLatents must be positive.");

        _algoOptions = options;
    }

    /// <summary>
    /// The latent bottleneck (Feng et al. 2023): in every block a few learned latent vectors read the context and attend to
    /// each other, and the targets read the latent vectors of that block.
    /// </summary>
    private protected override NeuralProcessSpec ProcessSpec => new NeuralProcessSpec(
        RepresentationDim,
        attentionHeads: _algoOptions.NumHeads,
        path: NeuralProcessPath.LatentBottleneck,
        layers: _algoOptions.NumLayers,
        bottleneck: _algoOptions.NumLatents);

    /// <inheritdoc/>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
        => StandardNPMetaTrain(taskBatch, _algoOptions.OuterLearningRate);

    /// <inheritdoc/>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
        => StandardNPAdapt(task);
}
