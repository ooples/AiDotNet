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
/// Translation-Equivariant Transformer Neural Process (TE-TNP, 2024).
/// Combines TNP's transformer attention with relative positional encoding so that
/// predictions are equivariant to translations of the input space.
/// </summary>
/// <remarks>
/// <para><b>Key Idea:</b> Standard TNP uses absolute positions in attention. TE-TNP replaces
/// position keys/queries with sinusoidal encodings of the <em>relative</em> displacement between
/// context and target points: PE(x_i - x_j). This makes the mapping equivariant to input translations.</para>
/// <para><b>Algorithm:</b>
/// <list type="number">
/// <item>Encode each context pair (x, y) into a representation r_i via the base encoder.</item>
/// <item>Compute pairwise relative position encodings between all context points.</item>
/// <item>Apply multi-head self-attention using relative positional keys to refine representations.</item>
/// <item>Each target attends to the refined representations; a Gaussian decoder predicts its mean and spread.</item>
/// </list>
/// </para>
/// <para>Positions are the support INPUTS (the mean of each example's input features), so attention depends on
/// x_i - x_j and the refinement is translation equivariant by construction; the paper uses no regularizer for
/// it (<c>EquivarianceRegWeight</c> is an optional extra, 0 by default).</para>
/// <para><b>Reference:</b> Ashman et al., "Translation-Equivariant Transformer Neural Processes", ICML 2024.</para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Translation-Equivariant Transformer Neural Processes",
    "https://arxiv.org/abs/2406.12409",
    Year = 2024,
    Authors = "Matthew Ashman, Cristiana Diaconu, Junhyuck Kim, Lakee Sivaraya, Stratis Markou, James Requeima, " +
              "Wessel P. Bruinsma, Richard E. Turner")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class TETNPAlgorithm<T, TInput, TOutput> : NeuralProcessBase<T, TInput, TOutput>
{
    private readonly TETNPOptions<T, TInput, TOutput> _algoOptions;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.TETNP;

    /// <summary>Initializes a new TE-TNP meta-learner.</summary>
    /// <param name="options">The TE-TNP options.</param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// The band or head count is not positive, or the regularizer weight is negative or not finite.
    /// </exception>
    public TETNPAlgorithm(TETNPOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.Regression),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
               options.RepresentationDim)
    {
        if (options.NumFrequencyBands <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "NumFrequencyBands must be positive.");
        if (options.NumHeads <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "NumHeads must be positive.");
        if (double.IsNaN(options.EquivarianceRegWeight) || double.IsInfinity(options.EquivarianceRegWeight)
            || options.EquivarianceRegWeight < 0)
            throw new ArgumentOutOfRangeException(nameof(options), "EquivarianceRegWeight must be finite and not negative.");

        _algoOptions = options;
    }

    /// <summary>
    /// The translation-equivariant transformer neural process (Ashman et al. 2024): the context representations are
    /// refined by self-attention whose scores add a learned function of the input displacements <c>x_i - x_j</c>
    /// (<see cref="TETNPOptions{T, TInput, TOutput}.NumFrequencyBands"/> sinusoidal bands,
    /// <see cref="TETNPOptions{T, TInput, TOutput}.NumHeads"/> heads), and every target attends to the refined
    /// context. The relative-position weights are part of the head, so meta-training learns them and the adapted
    /// model uses them for every prediction.
    /// </summary>
    private protected override NeuralProcessSpec ProcessSpec => new NeuralProcessSpec(
        RepresentationDim,
        attentionHeads: _algoOptions.NumHeads,
        relativeBands: _algoOptions.NumFrequencyBands,
        relativeHeads: _algoOptions.NumHeads,
        equivarianceWeight: _algoOptions.EquivarianceRegWeight);

    /// <summary>
    /// Meta-trains the process: the query targets' likelihood given the relative-position-refined support set trains
    /// the attention, the relative-position weights, the decoder and the embedding network.
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
        => StandardNPMetaTrain(taskBatch, _algoOptions.OuterLearningRate);

    /// <summary>Conditions the process on the support set and its input positions.</summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
        => StandardNPAdapt(task);

    /// <summary>
    /// A copy of the learned relative-position weights <c>[1 + 2 bands, heads]</c>, row-major; empty before the first
    /// episode sizes the head.
    /// </summary>
    internal Vector<T> RelativePositionParametersForTesting
    {
        get
        {
            if (ProcessHead?.RelativeWeights is not { } range) return new Vector<T>(0);
            return EncoderParams.GetSubVector(range.Offset, range.Length).Clone();
        }
    }
}
