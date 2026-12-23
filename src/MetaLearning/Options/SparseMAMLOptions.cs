using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Validation;

namespace AiDotNet.MetaLearning.Options;

/// <summary>
/// Configuration options for sparse-MAML, von Oswald et al., "Learning where to learn: Gradient
/// sparsity in meta and continual learning" (NeurIPS 2021, arXiv:2110.14402).
/// </summary>
/// <remarks>
/// <para>
/// sparse-MAML meta-learns WHICH weights the inner loop may change, rather than adapting all of
/// them, so that "patterned sparsity emerges" and tasks interfere less.
/// </para>
/// <para>
/// <b>For Beginners:</b> Learning from a handful of examples by changing every weight is a good way
/// to memorize those examples and learn nothing general. These settings control a switch per weight
/// saying whether it may change at all, and how fast those switches are tuned. They all start ON, so
/// whichever ones end up off were turned off because that generalized better.
/// </para>
/// </remarks>
public class SparseMAMLOptions<T, TInput, TOutput> : ModelOptions, IMetaLearnerOptions<T>
{
    /// <summary>The model whose parameters the meta-learner trains to adapt quickly to new tasks.</summary>
    public IFullModel<T, TInput, TOutput> MetaModel { get; set; }
    /// <inheritdoc cref="IMetaLearnerOptions{T}.InnerLearningRate"/>
    /// <value>Defaults to 0.1, the paper's alpha (Sec. 4, ConvNet experiments).</value>
    public double InnerLearningRate { get; set; } = 0.1;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.OuterLearningRate"/>
    public double OuterLearningRate { get; set; } = 0.001;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.AdaptationSteps"/>
    /// <value>Defaults to 25, the paper's K for its ConvNet experiments.</value>
    public int AdaptationSteps { get; set; } = 25;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.MetaBatchSize"/>
    public int MetaBatchSize { get; set; } = 4;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.NumMetaIterations"/>
    public int NumMetaIterations { get; set; } = 1000;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.GradientClipThreshold"/>
    public double? GradientClipThreshold { get; set; } = 10.0;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.RandomSeed"/>
    public int? RandomSeed { get => Seed; set => Seed = value; }
    /// <inheritdoc cref="IMetaLearnerOptions{T}.EvaluationTasks"/>
    public int EvaluationTasks { get; set; } = 100;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.EvaluationFrequency"/>
    public int EvaluationFrequency { get; set; } = 100;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.EnableCheckpointing"/>
    public bool EnableCheckpointing { get; set; } = false;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.CheckpointFrequency"/>
    public int CheckpointFrequency { get; set; } = 500;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.UseFirstOrder"/>
    public bool UseFirstOrder { get; set; } = true;
    /// <summary>
    /// Loss function for the inner and outer loops; null picks it from what the meta-model outputs: categorical
    /// cross-entropy for class probabilities (a softmax output layer, or categorical cross-entropy as the model's
    /// default loss), binary cross-entropy for a single probability or score, and softmax cross-entropy on raw scores
    /// otherwise. Set it when the model outputs probabilities without a softmax layer or a probability default loss.
    /// </summary>
    public ILossFunction<T>? LossFunction { get; set; }
    /// <summary>
    /// Optimizer for the meta-update. When set, it takes the outer step at its own learning rate (so
    /// <see cref="OuterLearningRate"/> no longer applies) and keeps its state across meta-iterations; null uses
    /// plain SGD at <see cref="OuterLearningRate"/>. It must not be the same instance as <see cref="InnerOptimizer"/>.
    /// </summary>
    public IGradientBasedOptimizer<T, TInput, TOutput>? MetaOptimizer { get; set; }
    /// <summary>
    /// Must stay null: this algorithm takes no plain gradient inner step (it adapts without one, or by its own
    /// update rule), so a supplied optimizer is rejected when the learner is built.
    /// </summary>
    public IGradientBasedOptimizer<T, TInput, TOutput>? InnerOptimizer { get; set; }
    /// <summary>Episodic data loader that supplies the meta-training tasks; null when tasks are passed to training directly.</summary>
    public IEpisodicDataLoader<T, TInput, TOutput>? DataLoader { get; set; }

    /// <summary>
    /// Gets or sets the initial value of every gate logit, which sets the starting sparsity.
    /// </summary>
    /// <remarks>
    /// A positive logit starts every weight adaptable, so sparsity has to be DISCOVERED by the
    /// meta-objective rather than imposed. The paper's finding is that "patterned sparsity emerges
    /// from this process" — starting from an already-sparse mask would beg that question.
    /// </remarks>
    /// <value>Defaults to 1.0, i.e. all weights initially adaptable.</value>
    public double InitialGateLogit { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the step size for meta-updating the gate logits.
    /// </summary>
    /// <remarks>gamma_m in Eq. 5 of the paper.</remarks>
    /// <value>Defaults to 0.0075, the paper's gamma_m for sparse-MAML (Table S2).</value>
    public double GateLearningRate { get; set; } = 0.0075;

    /// <summary>
    /// Gets or sets how a gate logit becomes the gate applied to the inner-loop update.
    /// </summary>
    /// <value>Defaults to <see cref="SparseMAMLGateFunction.Step"/>, the paper's binary mask 1[m &gt;= 0].</value>
    public SparseMAMLGateFunction GateFunction { get; set; } = SparseMAMLGateFunction.Step;

    /// <summary>
    /// Gets or sets whether per-parameter learning rates are meta-learned alongside the mask.
    /// </summary>
    /// <remarks>
    /// The paper's "more expressive model where learning rates are meta-learned", in which it finds
    /// that "sparse learning also emerges" even when the model is free not to be sparse. With this
    /// off, the gate is a pure on/off mask over which weights the inner loop touches.
    /// </remarks>
    /// <value>False by default, the paper's sparse-MAML variant.</value>
    public bool MetaLearnPerParameterRates { get; set; } = false;

    /// <summary>
    /// Gets or sets the gate value below which a weight counts as masked OUT when sparsity is
    /// reported.
    /// </summary>
    /// <remarks>
    /// Reporting only; it does not gate the update. For the step gate any threshold in (0, 1) counts
    /// exactly the logits below zero.
    /// </remarks>
    /// <value>Defaults to 0.5.</value>
    public double SparsityThreshold { get; set; } = 0.5;

    /// <summary>Creates options for meta-learning <paramref name="metaModel"/>, with the default settings.</summary>
    /// <param name="metaModel">The model whose parameters are meta-learned.</param>
    public SparseMAMLOptions(IFullModel<T, TInput, TOutput> metaModel)
    { Guard.NotNull(metaModel); MetaModel = metaModel; }

    /// <inheritdoc/>
    public bool IsValid() =>
        MetaModel != null &&
        InnerLearningRate > 0 &&
        OuterLearningRate > 0 &&
        AdaptationSteps > 0 &&
        MetaBatchSize > 0 &&
        GateLearningRate > 0 &&
        SparsityThreshold > 0.0 && SparsityThreshold < 1.0;

    /// <inheritdoc/>
    public IMetaLearnerOptions<T> Clone() => new SparseMAMLOptions<T, TInput, TOutput>(MetaModel)
    {
        LossFunction = LossFunction, MetaOptimizer = MetaOptimizer, InnerOptimizer = InnerOptimizer,
        DataLoader = DataLoader, InnerLearningRate = InnerLearningRate, OuterLearningRate = OuterLearningRate,
        AdaptationSteps = AdaptationSteps,
        InitialGateLogit = InitialGateLogit,
        GateLearningRate = GateLearningRate,
        MetaLearnPerParameterRates = MetaLearnPerParameterRates,
        SparsityThreshold = SparsityThreshold, GateFunction = GateFunction, MetaBatchSize = MetaBatchSize, NumMetaIterations = NumMetaIterations,
        GradientClipThreshold = GradientClipThreshold, RandomSeed = RandomSeed, EvaluationTasks = EvaluationTasks,
        EvaluationFrequency = EvaluationFrequency, EnableCheckpointing = EnableCheckpointing,
        CheckpointFrequency = CheckpointFrequency, UseFirstOrder = UseFirstOrder,
    };
}

/// <summary>
/// The function that maps a sparse-MAML gate logit m to the gate on its parameter's update.
/// </summary>
public enum SparseMAMLGateFunction
{
    /// <summary>
    /// The paper's binary mask 1[m &gt;= 0] (Eq. 4), differentiated with the straight-through estimator.
    /// </summary>
    Step,

    /// <summary>
    /// A smooth relaxation sigmoid(m), differentiated exactly; gates lie in (0, 1).
    /// </summary>
    Sigmoid,
}
