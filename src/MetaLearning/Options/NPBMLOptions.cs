using System;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Validation;

namespace AiDotNet.MetaLearning.Options;

/// <summary>
/// Configuration options for NPBML (Neural Procedural Bias Meta-Learning; Raymond, Chen, Xue and Zhang 2024).
/// </summary>
/// <typeparam name="T">The numeric data type.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// NPBML is a gradient-based (MAML-style) few-shot learner that meta-learns three procedural biases together: a
/// task-adaptive parameter initialization, an optimizer (warp layers that precondition the inner gradients) and a loss
/// function (small FiLM-conditioned networks added to cross-entropy). The defaults are those of the authors'
/// implementation (Decadz/Neural-Procedural-Bias-Meta-Learning): five inner steps of SGD with Nesterov momentum 0.9,
/// weight decay 0.0005 and learning rate 0.01, differentiated to second order, and an outer Adam at 1e-5 with cosine
/// decay to 1e-6 over 60 000 meta-iterations, four tasks per batch.
/// </para>
/// <para><b>For Beginners:</b> Ordinary fine-tuning uses a fixed starting point, a fixed optimizer and a fixed loss.
/// NPBML learns all three from many small tasks, so a few gradient steps on a new task's handful of examples go
/// further. <see cref="MetaModel"/> is a pretrained feature extractor; NPBML keeps it frozen, as the authors do.
/// </para>
/// </remarks>
public class NPBMLOptions<T, TInput, TOutput> : ModelOptions, IMetaLearnerOptions<T>
{
    #region Required Properties
    /// <summary>
    /// Gets or sets the pretrained feature extractor. It maps each example to one embedding row and stays frozen (the
    /// authors freeze the pretrained backbone); NPBML adapts and meta-learns its own blocks on those embeddings.
    /// </summary>
    public IFullModel<T, TInput, TOutput> MetaModel { get; set; }
    #endregion

    #region Standard Meta-Learning Properties
    /// <inheritdoc cref="IMetaLearnerOptions{T}.InnerLearningRate"/>
    public double InnerLearningRate { get; set; } = 0.01;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.OuterLearningRate"/>
    /// <remarks>The authors' Adam learning rate, 1e-5; with no <see cref="MetaOptimizer"/> it decays by a cosine
    /// schedule to a tenth of this value over <see cref="NumMetaIterations"/>.</remarks>
    public double OuterLearningRate { get; set; } = 0.00001;
    /// <summary>Number of inner (base) gradient steps on each task. Default: 5, as in the authors' implementation.</summary>
    public int AdaptationSteps { get; set; } = 5;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.MetaBatchSize"/>
    public int MetaBatchSize { get; set; } = 4;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.NumMetaIterations"/>
    /// <remarks>Default 60 000, the authors' configuration (it also sets the length of the cosine schedule).</remarks>
    public int NumMetaIterations { get; set; } = 60000;
    /// <inheritdoc cref="IMetaLearnerOptions{T}.GradientClipThreshold"/>
    /// <remarks>Default null: the authors do not clip the meta-gradient.</remarks>
    public double? GradientClipThreshold { get; set; }
    /// <summary>Gets or sets the random seed.</summary>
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
    /// <remarks>Default false: the authors differentiate through the inner steps to second order.</remarks>
    public bool UseFirstOrder { get; set; } = false;
    /// <summary>
    /// The outer (query) loss of the adapted model's class logits; null uses softmax cross-entropy, as the authors do.
    /// The inner loop always uses the meta-learned loss.
    /// </summary>
    public ILossFunction<T>? LossFunction { get; set; }
    /// <summary>
    /// Optimizer for the meta-update. When set, it takes the outer step at its own learning rate (so
    /// <see cref="OuterLearningRate"/> no longer applies) and keeps its state across meta-iterations; null uses
    /// the authors' Adam (betas 0.9 and 0.999) at <see cref="OuterLearningRate"/> with cosine decay to a tenth of it. It
    /// must not be the same instance as <see cref="InnerOptimizer"/>.
    /// </summary>
    public IGradientBasedOptimizer<T, TInput, TOutput>? MetaOptimizer { get; set; }
    /// <summary>
    /// Must stay null: the inner loop is NPBML's own differentiable SGD with Nesterov momentum and weight decay
    /// (<see cref="InnerLearningRate"/>, <see cref="InnerMomentum"/>, <see cref="InnerWeightDecay"/>), so a supplied
    /// optimizer is rejected when the learner is built.
    /// </summary>
    public IGradientBasedOptimizer<T, TInput, TOutput>? InnerOptimizer { get; set; }
    /// <summary>Gets or sets the episodic data loader.</summary>
    public IEpisodicDataLoader<T, TInput, TOutput>? DataLoader { get; set; }
    #endregion

    #region NPBML-Specific Properties
    /// <summary>Gets or sets the Nesterov momentum of the inner SGD.</summary>
    /// <value>Default is 0.9, as in the paper and the authors' implementation.</value>
    public double InnerMomentum { get; set; } = 0.9;

    /// <summary>Gets or sets the weight decay of the inner SGD.</summary>
    /// <value>Default is 0.0005, as in the paper and the authors' implementation.</value>
    public double InnerWeightDecay { get; set; } = 0.0005;

    /// <summary>Gets or sets the width of the two hidden layers of each meta-learned loss network.</summary>
    /// <value>Default is 40, as in the paper.</value>
    public int LossNetworkHiddenSize { get; set; } = 40;

    /// <summary>
    /// Gets or sets the pretrained relation network whose query class scores condition the transductive loss term.
    /// </summary>
    /// <value>Default is null.</value>
    /// <remarks>
    /// It receives the stacked support and query inputs and returns one row of class scores per query example (or one
    /// per example, of which the query rows are used). The authors use a separately pretrained relation network. When
    /// null, the scores are the softmax of the negative squared Euclidean distances from each query embedding to the
    /// support class means in <see cref="MetaModel"/>'s embedding space, a parameter-free stand-in.
    /// </remarks>
    public IFullModel<T, TInput, TOutput>? TaskEncoder { get; set; }
    #endregion

    #region Constructors
    /// <summary>Initializes a new instance of NPBMLOptions.</summary>
    public NPBMLOptions(IFullModel<T, TInput, TOutput> metaModel)
    { Guard.NotNull(metaModel); MetaModel = metaModel; }
    #endregion

    #region IMetaLearnerOptions Implementation
    /// <inheritdoc/>
    public bool IsValid()
    {
        try
        {
            Validate();
            return true;
        }
        catch (ArgumentException)
        {
            return false;
        }
    }

    /// <summary>Checks every setting.</summary>
    /// <exception cref="ArgumentException">A setting is out of range.</exception>
    public void Validate()
    {
        if (MetaModel is null) throw new ArgumentException("MetaModel must be set.", nameof(MetaModel));
        if (!(InnerLearningRate > 0) || double.IsInfinity(InnerLearningRate))
            throw new ArgumentException("InnerLearningRate must be positive and finite.", nameof(InnerLearningRate));
        if (!(OuterLearningRate > 0) || double.IsInfinity(OuterLearningRate))
            throw new ArgumentException("OuterLearningRate must be positive and finite.", nameof(OuterLearningRate));
        if (AdaptationSteps < 1) throw new ArgumentException("AdaptationSteps must be at least 1.", nameof(AdaptationSteps));
        if (MetaBatchSize < 1) throw new ArgumentException("MetaBatchSize must be at least 1.", nameof(MetaBatchSize));
        if (NumMetaIterations < 1) throw new ArgumentException("NumMetaIterations must be at least 1.", nameof(NumMetaIterations));
        if (!(InnerMomentum >= 0 && InnerMomentum < 1))
            throw new ArgumentException("InnerMomentum must be in [0, 1).", nameof(InnerMomentum));
        if (!(InnerWeightDecay >= 0) || double.IsInfinity(InnerWeightDecay))
            throw new ArgumentException("InnerWeightDecay must be finite and not negative.", nameof(InnerWeightDecay));
        if (LossNetworkHiddenSize < 1)
            throw new ArgumentException("LossNetworkHiddenSize must be at least 1.", nameof(LossNetworkHiddenSize));
        if (GradientClipThreshold is { } clip && !(clip > 0))
            throw new ArgumentException("GradientClipThreshold must be positive when set.", nameof(GradientClipThreshold));
    }
    /// <inheritdoc/>
    public IMetaLearnerOptions<T> Clone() => new NPBMLOptions<T, TInput, TOutput>(MetaModel)
    {
        LossFunction = LossFunction, MetaOptimizer = MetaOptimizer, InnerOptimizer = InnerOptimizer,
        DataLoader = DataLoader, InnerLearningRate = InnerLearningRate, OuterLearningRate = OuterLearningRate,
        AdaptationSteps = AdaptationSteps, MetaBatchSize = MetaBatchSize, NumMetaIterations = NumMetaIterations,
        GradientClipThreshold = GradientClipThreshold, RandomSeed = RandomSeed, EvaluationTasks = EvaluationTasks,
        EvaluationFrequency = EvaluationFrequency, EnableCheckpointing = EnableCheckpointing,
        CheckpointFrequency = CheckpointFrequency, UseFirstOrder = UseFirstOrder,
        InnerMomentum = InnerMomentum, InnerWeightDecay = InnerWeightDecay,
        LossNetworkHiddenSize = LossNetworkHiddenSize, TaskEncoder = TaskEncoder
    };
    #endregion
}
