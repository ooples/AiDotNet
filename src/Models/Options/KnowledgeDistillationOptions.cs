using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for knowledge distillation training.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> This class configures how knowledge distillation works.
/// Think of it as the "settings" for transferring knowledge from a large teacher model
/// to a smaller student model.</para>
///
/// <para><b>Quick Start Example:</b>
/// <code>
/// var options = new KnowledgeDistillationOptions&lt;double, Vector&lt;double&gt;, Vector&lt;double&gt;&gt;
/// {
///     Teacher = teacher,  // the trained model to learn from
///     Strategy = null,    // null =&gt; response-based (standard Hinton) default
///     Temperature = 3.0,  // Soft predictions
///     Alpha = 0.3,        // 30% hard labels, 70% teacher
///     Epochs = 20,
///     BatchSize = 32
/// };
/// </code>
/// </para>
/// <para>To save checkpoints while distilling, use the builder's <c>ConfigureCheckpointManager</c> and
/// <c>ConfigureAutoCheckpointing</c>.</para>
/// </remarks>
public class KnowledgeDistillationOptions<T, TInput, TOutput> : ModelOptions
{
    /// <summary>
    /// Gets or sets the teacher model instance (if using pre-instantiated teacher).
    /// </summary>
    /// <remarks>
    /// <para><b>For Advanced Users:</b> Provide a custom teacher model instance.</para>
    /// </remarks>
    public ITeacherModel<TInput, TOutput>? Teacher { get; set; }

    /// <summary>
    /// Gets or sets multiple teacher models (for ensemble distillation).
    /// </summary>
    /// <remarks>
    /// <para>
    /// The student learns from the <see cref="EnsembleWeights"/>-weighted average of the teachers' logits. Its softmax is
    /// the normalized weighted geometric mean of the teachers' predictions, one of the two combinations Hinton et al.
    /// (2015) use: "an arithmetic or geometric mean of their individual predictive distributions as the soft targets".
    /// Cannot be combined with another teacher source.
    /// </para>
    /// <para><b>For Ensemble Distillation:</b> Provide multiple teacher models.
    /// They will be automatically combined into an ensemble.</para>
    /// </remarks>
    public Vector<ITeacherModel<TInput, TOutput>>? Teachers { get; set; }

    /// <summary>
    /// Gets or sets the teacher IFullModel (recommended approach).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners (Recommended):</b> Pass your trained IFullModel directly.
    /// This is the standard way to provide a teacher model in the AiDotNet architecture.</para>
    /// <para>Example:
    /// <code>
    /// // After training
    /// var trainedModel = await builder.ConfigureModel(model).BuildAsync();
    ///
    /// // Use as teacher
    /// TeacherModel = trainedModel.Model
    /// </code>
    /// </para>
    /// </remarks>
    public IFullModel<T, TInput, TOutput>? TeacherModel { get; set; }

    /// <summary>
    /// Gets or sets the teacher model forward function (alternative approach).
    /// </summary>
    /// <remarks>
    /// <para><b>For Advanced Users:</b> If you have a trained model with a forward function,
    /// provide it and it will be automatically wrapped as a teacher.</para>
    /// <para>Example:
    /// <code>
    /// TeacherForward = input => myTrainedModel.Predict(input)
    /// </code>
    /// </para>
    /// </remarks>
    public Func<TInput, TOutput>? TeacherForward { get; set; }

    /// <summary>
    /// Gets or sets a teacher that supplies sparse top-K targets directly, instead of full-width logits.
    /// </summary>
    /// <remarks>
    /// <para><b>For Advanced Users:</b> Use this when the teacher's targets already exist in sparse form, for example a
    /// cache of a large teacher's top-K probabilities written offline. Training then uses them as they are: no
    /// full-width <c>[rows, classes]</c> output is built and nothing is extracted again.</para>
    /// <para>The function receives one training batch of <c>rows</c> samples (at most <see cref="BatchSize"/>) and
    /// returns two <c>[rows, K]</c> tensors: the teacher's probabilities at <see cref="Temperature"/>
    /// (<c>softmax(logits / Temperature)</c> over all classes, so a row may sum to less than 1) and their class ids
    /// in <c>[0, classes)</c>. The mass not covered (<c>1 - sum</c> of a row) is the tail bucket of the sparse top-K
    /// strategy. <c>K</c> must be between 1 and the student's class count. The trainer does not dispose the returned
    /// tensors.</para>
    /// <para>Requires a neural-network student with a gradient-based optimizer and the sparse top-K tail-bucket
    /// strategy (chosen automatically when the student has at least <see cref="SparseTopKMinimumClasses"/> classes).
    /// It cannot be combined with any other teacher (<see cref="TeacherForward"/>, <see cref="TeacherModel"/>,
    /// <see cref="Teacher"/>, or <see cref="Teachers"/>).</para>
    /// <para>Example:
    /// <code>
    /// SparseTeacherForward = batch => (cache.Probabilities(batch), cache.ClassIds(batch))
    /// </code>
    /// </para>
    /// </remarks>
    public Func<TInput, (Tensor<T> TopProbabilities, Tensor<int> TopIndices)>? SparseTeacherForward { get; set; }

    /// <summary>
    /// Gets or sets ensemble weights (if using multiple teachers).
    /// </summary>
    /// <remarks>
    /// <para>Optional weights for each of the <see cref="Teachers"/>, between 0 and 1. Must sum to 1.0.
    /// If null, uniform weights are used.</para>
    /// </remarks>
    public Vector<double>? EnsembleWeights { get; set; }

    /// <summary>
    /// Gets or sets the distillation strategy. The strategy IS the parameter that selects the
    /// distillation method.
    /// </summary>
    /// <remarks>
    /// <para><b>What to pass:</b> a strategy instance from
    /// <see cref="AiDotNet.KnowledgeDistillation.DistillationStrategyFactory{T}"/> (e.g.
    /// <c>CreateResponseBasedStrategy()</c>, <c>CreateAttentionBasedStrategy()</c>,
    /// <c>CreateHybridStrategy()</c>) or your own <see cref="IDistillationStrategy{T}"/>.</para>
    /// <para><b>Default:</b> when null, the strategy follows the teacher's output width. Below
    /// <see cref="SparseTopKMinimumClasses"/> classes it is response-based distillation (standard Hinton). From
    /// that width up (a language model's vocabulary) it is sparse Top-K distillation with an exact remainder tail
    /// bucket over the teacher's <see cref="SparseTopK"/> most likely classes, which keeps the full tail mass in the
    /// loss instead of renormalizing it away (see
    /// <see cref="AiDotNet.KnowledgeDistillation.DistillationStrategyFactory{T}.ResolveStrategyForOutputWidth"/>).</para>
    /// </remarks>
    public IDistillationStrategy<T>? Strategy { get; set; }

    /// <summary>
    /// Gets or sets a privileged teacher <c>f(x, x*)</c> that sees, while training only, features the student never
    /// sees (learning using privileged information). Used with an imitation-gap weighted strategy such as
    /// <see cref="AiDotNet.KnowledgeDistillation.Strategies.AdvisorDistillationStrategy{T}"/>.
    /// </summary>
    /// <remarks>
    /// <para>The privileged features travel as the last <see cref="PrivilegedFeatureCount"/> columns of the training
    /// input, so every split and shuffle keeps them on their rows. The build removes those columns before anything
    /// else sees the data: the student trains, validates and predicts on the observable columns alone. The teacher is
    /// trained on the training rows for <see cref="PrivilegedDistillation"/>'s <c>TeacherEpochs</c> (0 keeps a
    /// teacher trained beforehand), then the student is distilled with per-sample imitation weights. The build's targets
    /// train the teacher and feed the strategy's task loss: with an expected-reward task loss they are per-action rewards,
    /// so train the teacher on its labels beforehand and set <c>TeacherEpochs</c> to 0.</para>
    /// <para>Set this instead of the other teacher sources.</para>
    /// <para><b>For Beginners:</b> An "oracle" teacher can look at tomorrow's data while training. The student cannot,
    /// so it copies the oracle only where today's data could have told it the same thing.</para>
    /// </remarks>
    public IPrivilegedTeacherModel<T>? PrivilegedTeacher { get; set; }

    /// <summary>
    /// Gets or sets how many trailing columns of the training input are privileged features for
    /// <see cref="PrivilegedTeacher"/>. Defaults to 0 (none).
    /// </summary>
    public int PrivilegedFeatureCount { get; set; }

    /// <summary>
    /// Gets or sets the schedule of privileged distillation (teacher epochs, probe warm-up, student epochs, batch size
    /// and seed); null uses the defaults.
    /// </summary>
    public AiDotNet.KnowledgeDistillation.Privileged.PrivilegedDistillationOptions? PrivilegedDistillation { get; set; }

    /// <summary>
    /// Gets or sets how many of the teacher's most likely classes the default large-vocabulary strategy matches
    /// exactly (the rest are one tail bucket).
    /// </summary>
    /// <value>The number of top teacher classes kept exactly. Default is 64.</value>
    /// <remarks>
    /// <para>Used only when <see cref="Strategy"/> is null and the teacher's output has at least
    /// <see cref="SparseTopKMinimumClasses"/> classes. An explicitly configured <see cref="Strategy"/> always takes
    /// precedence, and this value is then ignored.</para>
    /// <para><b>For Beginners:</b> A language model's teacher predicts a probability for every word in a vocabulary
    /// that can hold tens of thousands of entries. Most of those probabilities are tiny. This setting keeps only the
    /// teacher's 64 most likely words for the student to copy one by one, and groups everything else into a single
    /// "other words" bucket. The student still learns how much probability belongs to that bucket, so no mass is lost,
    /// but training is much cheaper. Larger values copy the teacher more closely and cost more memory and time.</para>
    /// </remarks>
    public int SparseTopK { get; set; } = 64;

    /// <summary>
    /// Gets or sets the output width (number of classes, a vocabulary size) from which the default strategy is sparse
    /// Top-K tail-bucket distillation rather than response-based distillation.
    /// </summary>
    /// <value>The minimum number of output classes that selects the sparse default. Default is 1024.</value>
    /// <remarks>
    /// <para>Used only when <see cref="Strategy"/> is null. An explicitly configured <see cref="Strategy"/> always
    /// takes precedence, and this value is then ignored. Set <see cref="int.MaxValue"/> to always use response-based
    /// distillation for the default.</para>
    /// <para><b>For Beginners:</b> Small classifiers (for example 10 image classes) are distilled by matching the
    /// teacher's full probability list. Models with very many outputs, such as a language model's vocabulary, switch
    /// to the cheaper sparse Top-K method once the number of outputs reaches this value. You rarely need to change
    /// it.</para>
    /// </remarks>
    public int SparseTopKMinimumClasses { get; set; } = 1024;

    /// <summary>
    /// Gets or sets the temperature for softmax scaling.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Temperature controls how "soft" predictions are:
    /// - Low (1-2): Sharp predictions
    /// - Medium (3-5): Balanced (recommended)
    /// - High (6-10): Very soft predictions</para>
    ///
    /// <para>Higher temperature reveals more about class relationships but may be harder to optimize.</para>
    /// </remarks>
    public double Temperature { get; set; } = 3.0;

    /// <summary>
    /// Gets or sets the alpha parameter balancing hard and soft loss.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Alpha controls the balance:
    /// - 0.0: Only learn from teacher
    /// - 0.3-0.5: Balanced (recommended)
    /// - 1.0: Only learn from labels (no distillation)</para>
    ///
    /// <para>Use lower alpha when labels are noisy or you want to rely more on the teacher.</para>
    /// </remarks>
    public double Alpha { get; set; } = 0.3;

    /// <summary>
    /// Gets or sets the number of training epochs.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> An epoch is one complete pass through the training data.
    /// Typical values: 10-50 epochs depending on dataset size and complexity.</para>
    /// </remarks>
    public int Epochs
    {
        get => _epochs ?? 20;
        set => _epochs = value;
    }

    private int? _epochs;

    /// <summary><see cref="Epochs"/> when the caller set it, else null: the student's own setting applies.</summary>
    internal int? ConfiguredEpochs => _epochs;

    /// <summary>
    /// Gets or sets the batch size for training.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Batch size is how many samples to process at once:
    /// - Small (16-32): Less memory, noisier gradients
    /// - Medium (64-128): Balanced
    /// - Large (256+): More memory, smoother gradients</para>
    /// </remarks>
    public int BatchSize
    {
        get => _batchSize ?? 32;
        set => _batchSize = value;
    }

    private int? _batchSize;

    /// <summary><see cref="BatchSize"/> when the caller set it, else null: the student's own setting applies.</summary>
    internal int? ConfiguredBatchSize => _batchSize;

    /// <summary>
    /// Gets or sets the learning rate for student training.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Learning rate controls how fast the student learns:
    /// - Too low: Slow training
    /// - Too high: Unstable training
    /// - Typical: 0.001-0.01</para>
    /// </remarks>
    public double LearningRate
    {
        get => _learningRate ?? 0.001;
        set => _learningRate = value;
    }

    private double? _learningRate;

    /// <summary><see cref="LearningRate"/> when the caller set it, else null: the student's own setting applies.</summary>
    internal double? ConfiguredLearningRate => _learningRate;

    /// <summary>
    /// Gets or sets whether to use label smoothing.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Applies to the hard-label term of the training loss only: a label <c>y</c> over <c>K</c> classes becomes
    /// <c>(1 - e) y + e / K</c> with <c>e</c> the <see cref="LabelSmoothingFactor"/> (Szegedy et al. 2016). It has no effect
    /// when <see cref="Alpha"/> gives that term no weight. Validation reads the labels as they are. Class-index labels are
    /// expanded to one row of <c>K</c> values each, which costs memory for a large vocabulary. Privileged distillation
    /// refuses it.
    /// </para>
    /// <para><b>For Beginners:</b> Label smoothing softens hard labels slightly,
    /// which can improve generalization. Usually not needed with distillation.</para>
    /// </remarks>
    public bool UseLabelSmoothing { get; set; } = false;

    /// <summary>
    /// Gets or sets the label smoothing factor (if enabled).
    /// </summary>
    /// <remarks>
    /// <para>Typical values: 0.1-0.2. Higher values smooth labels more.</para>
    /// </remarks>
    public double LabelSmoothingFactor { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets whether to freeze teacher model during training.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Usually true - teacher should remain fixed.
    /// Set to false for online distillation where teacher updates with student.</para>
    /// </remarks>
    public bool FreezeTeacher { get; set; } = true;

    /// <summary>
    /// Gets or sets callback function invoked after each epoch.
    /// </summary>
    /// <remarks>
    /// <para><b>For Advanced Users:</b> Use this to log progress, save checkpoints,
    /// or implement custom logic during training.</para>
    /// </remarks>
    public Action<int, T>? OnEpochComplete { get; set; }

    /// <summary>
    /// Gets or sets whether to validate model after each epoch.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Reads <see cref="ValidationInputs"/> and <see cref="ValidationLabels"/>. The loss is reported to the training
    /// monitor and callbacks as <c>validation_loss</c> and, with <see cref="UseEarlyStopping"/>, decides when to stop.
    /// Without validation data nothing is evaluated and the training loss decides.
    /// </para>
    /// <para><b>For Beginners:</b> If true, evaluates student on validation set
    /// after each epoch to monitor progress.</para>
    /// </remarks>
    public bool ValidateAfterEpoch { get; set; } = true;

    /// <summary>
    /// Gets or sets validation data inputs (if validation is enabled).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Each entry is one sample, or a batch laid out like the training input, before preprocessing. With a
    /// <see cref="PrivilegedTeacher"/> the last <see cref="PrivilegedFeatureCount"/> columns are the privileged ones, as
    /// in the training input. A streaming build refuses these; set <c>StreamingTrainingOptions.ValidationLoader</c>.
    /// </para>
    /// </remarks>
    public TInput[]? ValidationInputs { get; set; }

    /// <summary>
    /// Gets or sets validation data labels (if validation is enabled), one entry per <see cref="ValidationInputs"/> entry.
    /// </summary>
    public TOutput[]? ValidationLabels { get; set; }

    /// <summary>
    /// Gets or sets layer pairs for feature-based distillation.
    /// Format: "teacher_feature:student_feature"
    /// </summary>
    /// <remarks>
    /// <para><b>For Feature-Based Distillation:</b> Specify which intermediate features of the student should match which
    /// features of the teacher (FitNets, Romero et al. 2015). Each step adds the mean squared error of every pair,
    /// averaged over the pairs, to the distillation loss; the student's features come from its own training forward, so
    /// the error trains the layers that produce them. Both models' features must have the same number of values.</para>
    /// <para>A feature is named either as <c>GetNamedLayerActivations</c> keys a layer's output (<c>"Layer_3_DenseLayer`1"</c>: the type's CLR name, with its generic arity;
    /// a layer's later calls in one forward are <c>"#1"</c>, <c>"#2"</c>, ... after it; not under the student's gradient checkpointing),
    /// or by a name the model reports it under: every SAM-family model (SAM, MobileSAM, EdgeSAM, SlimSAM, EfficientSAM,
    /// MedSAM) reports its image embedding as <c>"image_encoder"</c>, so <c>["image_encoder:image_encoder"]</c> with
    /// <see cref="FeatureWeight"/> 1 is MobileSAM's encoder distillation from a SAM teacher.</para>
    /// <para>Needs a neural-network student trained by a gradient-based optimizer and one teacher
    /// (<see cref="TeacherModel"/>, <see cref="Teacher"/> or <see cref="TeacherForward"/>). Applies to in-memory and
    /// streaming training alike.</para>
    /// </remarks>
    public Vector<string>? FeatureLayerPairs { get; set; }

    /// <summary>
    /// Gets or sets weight for feature loss (if using feature-based distillation).
    /// </summary>
    /// <remarks>
    /// <para>Controls how much to weight feature matching vs output matching: the step's loss is
    /// <c>(1 − FeatureWeight) · strategy loss + FeatureWeight · feature loss</c>, so 1 trains on the features alone.
    /// Must be in [0, 1]. Typical values: 0.3-0.7</para>
    /// </remarks>
    public double FeatureWeight { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets the layers whose attention maps the student learns to match (attention transfer, Zagoruyko and
    /// Komodakis 2017).
    /// </summary>
    /// <remarks>
    /// <para>
    /// A layer's attention map is where it is active: the mean of its squared activations over the channels, one value per
    /// position, scaled to unit length. Each step adds the mean squared difference between the student's and the teacher's
    /// maps, summed over the layers and multiplied by <see cref="AttentionWeight"/>. This compares layer outputs, not a transformer's attention weights.
    /// </para>
    /// <para>
    /// Name a layer as in <see cref="FeatureLayerPairs"/>: one name for both models, or <c>"teacher:student"</c> when they
    /// differ. Its output is <c>[batch, positions, features]</c> or <c>[batch, channels, height, width]</c>; the two models may
    /// have different channel counts but need the same positions. The student and teacher requirements are also those of
    /// <see cref="FeatureLayerPairs"/>, and both options can be used together.
    /// </para>
    /// <para><b>For Beginners:</b> The student learns to look where the teacher looks, without having to copy what the
    /// teacher computes there.</para>
    /// </remarks>
    public Vector<string>? AttentionLayers { get; set; }

    /// <summary>
    /// Gets or sets the factor β of the attention loss when <see cref="AttentionLayers"/> is set (default 1000, the
    /// value of the paper and the authors' code).
    /// </summary>
    /// <remarks>
    /// <para>The step's loss is <c>main loss + AttentionWeight · Σ attention loss</c>, summed over the layers. Any finite value
    /// from 0 up is allowed. The maps have unit length, so their mean squared difference is small (at most 2 divided by the
    /// number of positions), and a factor near 1 has almost no effect.</para>
    /// </remarks>
    public double AttentionWeight { get; set; } = 1000.0;

    /// <summary>
    /// Gets or sets how <see cref="AttentionWeight"/> changes from epoch to epoch, or <c>null</c> (the default) to keep it
    /// constant, as the authors' code does.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Zagoruyko and Komodakis (2017) decay β when attention transfer is combined with distillation, "in order to simplify
    /// learning harder examples", without giving the schedule. Any schedule of the learning-rate kind can be used: it sets
    /// only the shape. Epoch <c>e</c>, counted from 0, uses <c>AttentionWeight · rate(e) / BaseLearningRate</c>, so the
    /// schedule's own base rate does not matter. The schedule is only read, never stepped, and starts over with each of
    /// <see cref="SelfDistillationGenerations"/>.
    /// </para>
    /// <para>
    /// A schedule that follows a metric (<see cref="ReduceOnPlateauScheduler"/>, <see cref="AdaptiveFitnessScheduler"/>, or a
    /// <see cref="SequentialLRScheduler"/> containing one) has no rate for a given epoch and is refused.
    /// </para>
    /// <para><b>For Beginners:</b> Early on, copying where the teacher looks helps most. A decaying schedule, such as
    /// <c>new CosineAnnealingLRScheduler(1.0, tMax: epochs)</c>, lets the student rely on its own view later.</para>
    /// </remarks>
    public ILearningRateScheduler? AttentionWeightSchedule { get; set; }

    /// <summary>The factor of the attention loss in an epoch, counted from 0 within a generation.</summary>
    internal double AttentionWeightAt(int epoch)
    {
        if (AttentionWeightSchedule is not { } schedule) return AttentionWeight;
        double weight = AttentionWeight * (schedule.GetLearningRateAtStep(epoch) / schedule.BaseLearningRate);
        return !double.IsNaN(weight) && !double.IsInfinity(weight) && weight >= 0
            ? weight
            : throw new InvalidOperationException(
                $"AttentionWeightSchedule gives epoch {epoch} the attention weight {weight}; it must be finite and not negative.");
    }

    /// <summary>
    /// Throws when <see cref="AttentionWeightSchedule"/> follows a metric; the training paths check this even when
    /// <see cref="Validate"/> is not called.
    /// </summary>
    internal void ValidateAttentionWeightSchedule()
    {
        if (AttentionWeightSchedule is { } schedule && FollowsAMetric(schedule))
            throw new ArgumentException(
                $"AttentionWeightSchedule needs a schedule whose rate depends on the step alone; {schedule.GetType().Name} "
                + "changes it by a metric. Use for example CosineAnnealingLRScheduler, ExponentialLRScheduler or LambdaLRScheduler.",
                nameof(AttentionWeightSchedule));
    }

    private static bool FollowsAMetric(ILearningRateScheduler schedule)
        => schedule is ReduceOnPlateauScheduler or AdaptiveFitnessScheduler
            || (schedule is SequentialLRScheduler sequence && sequence.Schedulers.Any(FollowsAMetric));

    /// <summary>
    /// Gets or sets whether the student's weights are averaged over training, and the average is what is validated and
    /// returned (default false).
    /// </summary>
    /// <remarks>
    /// <para>
    /// After every optimizer step, <c>average = EMADecay * average + (1 - EMADecay) * weights</c>; the first step copies
    /// the weights, as PyTorch's <c>AveragedModel</c> does, and there is no decay warm-up. The optimizer keeps training
    /// the plain weights. Validation reads the average, and training ends with the average in the student: TensorFlow's
    /// <c>ExponentialMovingAverage</c> documents both ("use the moving averages in place of the last trained values for
    /// evaluations", "building an evaluation model"). The reported training loss is the plain weights'.
    /// </para>
    /// <para>
    /// A checkpoint holds the plain weights, and a streaming run's checkpoint also the average and its step count, so a
    /// resumed run continues both. This option is not supported with a privileged teacher.
    /// </para>
    /// <para><b>For Beginners:</b> Weights jitter from step to step. Their running average is steadier and often predicts
    /// better, at no cost when the model is used.</para>
    /// </remarks>
    public bool UseEMA { get; set; } = false;

    /// <summary>
    /// Gets or sets the decay of the averaged student weights when <see cref="UseEMA"/> is set, between 0 and 1.
    /// </summary>
    /// <remarks>
    /// <para>The average covers roughly the last <c>1 / (1 - EMADecay)</c> optimizer steps, 100 at the default 0.99. Use a
    /// lower value for a short run: with fewer steps than that, the average stays close to the first step's weights.</para>
    /// </remarks>
    public double EMADecay { get; set; } = 0.99;

    /// <summary>
    /// Gets or sets how many generations of the student are trained, each one taught by the one before (born-again
    /// networks, Furlanello et al. 2018). The default, 1, trains the student once.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The first generation learns from the configured teacher, or from the labels alone when there is none. For every
    /// further one, "a new identical model is initialized from a different random seed and trained from the supervision of
    /// the earlier generation": the trained student becomes the frozen teacher, the student's weights are drawn again and
    /// the optimizer starts over. The last generation is returned. A seeded student stays reproducible.
    /// </para>
    /// <para>
    /// Each generation runs the full number of epochs, or until early stopping ends it; the epoch numbers reported to
    /// callbacks continue from one generation to the next. A streaming step budget (<c>MaxSteps</c>) covers all of them.
    /// In a later generation a <see cref="FeatureLayerPairs"/> or <see cref="AttentionLayers"/> entry reads the pair's
    /// student layer from both models, since the teacher is then a copy of the student.
    /// </para>
    /// <para>
    /// With LoRA, a generation draws only the adapters again: every one starts from the pretrained weights the student
    /// had before training, whether or not the adapters freeze them.
    /// </para>
    /// <para>
    /// A <see cref="PrivilegedTeacher"/> teaches the first generation only. The later ones learn from the student before
    /// them by plain distillation, with <see cref="Alpha"/> and <see cref="Temperature"/>.
    /// </para>
    /// <para>
    /// With structured pruning, every generation starts at full width and runs the pruning schedule from its first step; its
    /// teacher is the pruned student before it. SlimSAM, which is narrowed from pretrained weights, trains one generation only.
    /// </para>
    /// <para>
    /// In a quantization-aware streaming run, every generation starts its quantization over, warm-up epochs included, and its
    /// teacher is the student before it with quantized weights.
    /// </para>
    /// <para>
    /// More than one generation needs a neural-network student. In a distributed run every rank trains the weights rank 0 draws, and keeps its own
    /// copy of the teacher. A streaming run's checkpoints hold the current teacher, so it can be resumed in any generation.
    /// </para>
    /// <para><b>For Beginners:</b> A student taught by a trained copy of itself often ends up better than the copy. Two or
    /// three generations are typical; each one costs a full training run.</para>
    /// </remarks>
    public int SelfDistillationGenerations { get; set; } = 1;

    /// <summary>
    /// Gets or sets whether to stop distillation once the loss has stopped improving.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The loss is the epoch's distillation loss on <see cref="ValidationInputs"/> when they are set and
    /// <see cref="ValidateAfterEpoch"/> is on, otherwise its mean distillation loss on the training data. Streaming
    /// distillation uses the streaming validation loss when its options compute one. Turning off either this or the
    /// optimizer's <c>UseEarlyStopping</c> turns stopping off; the patience and minimum delta are the ones set here, not
    /// the optimizer's.
    /// </para>
    /// <para><b>For Production:</b> Saves compute time once more epochs no longer help.</para>
    /// </remarks>
    public bool UseEarlyStopping { get; set; } = true;

    /// <summary>
    /// Gets or sets patience for early stopping (epochs without improvement).
    /// </summary>
    /// <remarks>
    /// <para>Typical values: 3-10. Higher patience allows more time for improvement.</para>
    /// </remarks>
    public int EarlyStoppingPatience { get; set; } = 5;

    /// <summary>
    /// Gets or sets minimum improvement delta for early stopping.
    /// </summary>
    /// <remarks>
    /// <para>Loss must improve by more than this amount to count as improvement.
    /// Typical values: 0.001-0.01</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative or not finite.</exception>
    public double EarlyStoppingMinDelta
    {
        get => _earlyStoppingMinDelta;
        set => _earlyStoppingMinDelta = value < 0 || double.IsNaN(value) || double.IsInfinity(value)
            ? throw new ArgumentOutOfRangeException(nameof(EarlyStoppingMinDelta), value,
                "EarlyStoppingMinDelta must be finite and not negative.")
            : value;
    }

    private double _earlyStoppingMinDelta = 0.001;

    /// <summary>
    /// Gets or sets the number of multi-token prediction (MTP) lookahead steps <c>D</c> trained on the student during
    /// distillation (default <c>0</c> = off).
    /// </summary>
    /// <remarks>
    /// <para>
    /// When positive, the student gets <c>D</c> sequential <see cref="NeuralNetworks.Layers.MultiTokenPredictionHeadLayer{T}"/>
    /// modules (DeepSeek-V3, arXiv:2412.19437, Section 2.2). Depth <c>k</c> combines the depth <c>k - 1</c> hidden state at
    /// position <c>i</c> with the embedding of token <c>t_{i+k}</c> and predicts token <c>t_{i+k+1}</c> through the
    /// student's own output head, and <see cref="MultiTokenLossWeight"/> times the mean of the <c>D</c> cross-entropies is
    /// added to the distillation loss. The student must be a token-level network: an <c>EmbeddingLayer</c> over token ids
    /// (<c>[batch, sequence]</c>) first and the vocabulary output head last, with sequences of at least <c>D + 2</c> tokens.
    /// </para>
    /// <para><b>For Beginners:</b> Besides learning the next token, the student also practices guessing the tokens after
    /// it, which gives it a denser training signal. The extra heads are only used during training.</para>
    /// </remarks>
    public int MultiTokenLookaheadSteps { get; set; }

    /// <summary>
    /// Gets or sets the weight of the multi-token prediction loss added to the distillation loss (default <c>0.3</c>, the
    /// DeepSeek-V3 value for early training).
    /// </summary>
    /// <remarks>Only used when <see cref="MultiTokenLookaheadSteps"/> is positive. Must be finite and non-negative.</remarks>
    public double MultiTokenLossWeight { get; set; } = 0.3;

    /// <summary>
    /// Gets or sets whether the training-only auxiliary heads (the multi-token prediction modules) are removed from the
    /// trained model when distillation finishes (default <c>true</c>).
    /// </summary>
    /// <remarks>
    /// <para>The heads never change the main model's predictions. When removed, the exported model has exactly the
    /// student's own parameters. When kept, the heads stay attached to the student as extra trainable layers (their
    /// parameters remain part of its parameter vector), for example for speculative decoding.</para>
    /// </remarks>
    public bool DiscardAuxiliaryHeadsOnExport { get; set; } = true;

    /// <summary>
    /// Throws when <see cref="SparseTeacherForward"/> is combined with another teacher source; the training paths check
    /// this even when <see cref="Validate"/> is not called.
    /// </summary>
    internal void ValidateTeacherSources()
    {
        if (PrivilegedFeatureCount < 0)
            throw new ArgumentOutOfRangeException(nameof(PrivilegedFeatureCount), PrivilegedFeatureCount, "Cannot be negative.");
        // A later generation has no privileged teacher any more, but validation inputs still carry the columns to drop.
        if ((PrivilegedTeacher is null) != (PrivilegedFeatureCount == 0) && !_taughtByPreviousGeneration)
            throw new ArgumentException(
                "PrivilegedTeacher and a positive PrivilegedFeatureCount must be set together.", nameof(PrivilegedTeacher));
        if (PrivilegedTeacher is not null
            && (SparseTeacherForward is not null || TeacherForward is not null || TeacherModel is not null || Teacher is not null || Teachers is not null))
            throw new ArgumentException(
                "PrivilegedTeacher cannot be combined with another teacher source; set only one teacher.", nameof(PrivilegedTeacher));
        if (Teachers is not null && (TeacherForward is not null || TeacherModel is not null || Teacher is not null))
            throw new ArgumentException(
                "Teachers cannot be combined with TeacherForward, TeacherModel or Teacher; set only one teacher source.", nameof(Teachers));
        if (Teachers is { Length: 0 })
            throw new ArgumentException("Teachers must hold at least one teacher.", nameof(Teachers));
        if (EnsembleWeights is not null && Teachers is null)
            throw new ArgumentException("EnsembleWeights weighs the teachers of an ensemble; set Teachers.", nameof(EnsembleWeights));
        if (SparseTeacherForward is null) return;
        if (TeacherForward is not null || TeacherModel is not null || Teacher is not null || Teachers is not null)
            throw new ArgumentException(
                "SparseTeacherForward cannot be combined with TeacherForward, TeacherModel, Teacher, or Teachers; set only one teacher.",
                nameof(SparseTeacherForward));
    }

    /// <summary>Whether any teacher is configured.</summary>
    private bool HasTeacher => Teacher is not null || Teachers is not null || TeacherModel is not null
        || TeacherForward is not null || SparseTeacherForward is not null || PrivilegedTeacher is not null;

    /// <summary>Checks <see cref="SelfDistillationGenerations"/> and returns it.</summary>
    internal int ResolveGenerations()
    {
        if (SelfDistillationGenerations < 1)
            throw new ArgumentException("SelfDistillationGenerations must be at least 1", nameof(SelfDistillationGenerations));
        return SelfDistillationGenerations;
    }

    /// <summary>
    /// The options the first of several generations trains with: these, or without a teacher the hard labels alone.
    /// </summary>
    /// <param name="student">Gives the distillation loss logits of the right shape, which it then weights by zero.</param>
    internal KnowledgeDistillationOptions<T, TInput, TOutput> ForFirstGeneration(Func<TInput, TOutput> student)
    {
        if (HasTeacher) return this;
        var options = (KnowledgeDistillationOptions<T, TInput, TOutput>)MemberwiseClone();
        options.TeacherForward = student;
        options.Strategy = null;
        options.Alpha = 1.0;
        options.FeatureLayerPairs = null;
        options.AttentionLayers = null;
        return options;
    }

    private bool _taughtByPreviousGeneration;

    /// <summary>
    /// The options a later generation trains with: the previous generation is its only teacher. After a privileged
    /// teacher this is plain distillation, because a strategy that weights imitation by what the teacher knows and the
    /// student cannot see has nothing to weight: both now read the same columns.
    /// </summary>
    internal KnowledgeDistillationOptions<T, TInput, TOutput> ForNextGeneration(IFullModel<T, TInput, TOutput> previous)
    {
        var options = (KnowledgeDistillationOptions<T, TInput, TOutput>)MemberwiseClone();
        options.Teacher = null;
        options.Teachers = null;
        options.EnsembleWeights = null;
        options.TeacherForward = null;
        options.SparseTeacherForward = null;
        options.PrivilegedTeacher = null;
        if (options.Strategy is IImitationGapWeightedDistillationStrategy<T>) options.Strategy = null;
        options._taughtByPreviousGeneration = true;
        options.TeacherModel = previous;
        options.FreezeTeacher = true;
        options.FeatureLayerPairs = StudentLayers(FeatureLayerPairs);
        options.AttentionLayers = StudentLayers(AttentionLayers);
        return options;
    }

    // "teacher:student" becomes "student:student"; a single name stands for both already.
    private static Vector<string>? StudentLayers(Vector<string>? pairs)
    {
        if (pairs is null) return null;
        return new Vector<string>(pairs.ToArray().Select(pair =>
        {
            int separator = pair.LastIndexOf(':');
            if (separator < 0) return pair;
            string student = pair.Substring(separator + 1);
            return $"{student}:{student}";
        }).ToArray());
    }

    /// <summary>The smoothing the hard-label loss uses: <see cref="LabelSmoothingFactor"/> when on, otherwise 0.</summary>
    internal double ResolveLabelSmoothing()
    {
        if (!UseLabelSmoothing) return 0.0;
        // Written so that NaN fails.
        return LabelSmoothingFactor >= 0.0 && LabelSmoothingFactor <= 1.0
            ? LabelSmoothingFactor
            : throw new ArgumentException("LabelSmoothingFactor must be between 0 and 1", nameof(LabelSmoothingFactor));
    }

    /// <summary>
    /// Throws unless the validation inputs and labels are both unset, or both set with the same number of entries; the
    /// training paths check this even when <see cref="Validate"/> is not called.
    /// </summary>
    internal void ValidateValidationData()
    {
        if (ValidationInputs != null || ValidationLabels != null)
        {
            // If either is provided, both must be provided
            if (ValidationInputs == null)
                throw new ArgumentNullException(nameof(ValidationInputs), "ValidationLabels is provided but ValidationInputs is null");
            if (ValidationLabels == null)
                throw new ArgumentNullException(nameof(ValidationLabels), "ValidationInputs is provided but ValidationLabels is null");

            // Both must be non-empty
            if (ValidationInputs.Length == 0)
                throw new ArgumentException("ValidationInputs cannot be empty", nameof(ValidationInputs));
            if (ValidationLabels.Length == 0)
                throw new ArgumentException("ValidationLabels cannot be empty", nameof(ValidationLabels));

            // Both must have the same length
            if (ValidationInputs.Length != ValidationLabels.Length)
                throw new ArgumentException(
                    $"ValidationInputs and ValidationLabels must have the same length. " +
                    $"ValidationInputs.Length = {ValidationInputs.Length}, ValidationLabels.Length = {ValidationLabels.Length}");
        }
    }

    /// <summary>
    /// Validates the options and throws if any are invalid.
    /// </summary>
    public void Validate()
    {
        if (Temperature <= 0)
            throw new ArgumentException("Temperature must be positive", nameof(Temperature));
        if (SparseTopK <= 0)
            throw new ArgumentOutOfRangeException(nameof(SparseTopK), SparseTopK, "SparseTopK must be at least 1.");
        if (SparseTopKMinimumClasses <= 0)
            throw new ArgumentOutOfRangeException(nameof(SparseTopKMinimumClasses), SparseTopKMinimumClasses, "SparseTopKMinimumClasses must be at least 1.");
        if (Alpha < 0 || Alpha > 1)
            throw new ArgumentException("Alpha must be between 0 and 1", nameof(Alpha));
        if (Epochs <= 0)
            throw new ArgumentException("Epochs must be positive", nameof(Epochs));
        if (BatchSize <= 0)
            throw new ArgumentException("BatchSize must be positive", nameof(BatchSize));
        if (LearningRate <= 0)
            throw new ArgumentException("LearningRate must be positive", nameof(LearningRate));
        if (FeatureWeight < 0 || FeatureWeight > 1)
            throw new ArgumentException("FeatureWeight must be between 0 and 1", nameof(FeatureWeight));
        if (double.IsNaN(AttentionWeight) || double.IsInfinity(AttentionWeight) || AttentionWeight < 0)
            throw new ArgumentException("AttentionWeight must be finite and not negative", nameof(AttentionWeight));
        ValidateAttentionWeightSchedule();
        if (EMADecay < 0 || EMADecay > 1)
            throw new ArgumentException("EMADecay must be between 0 and 1", nameof(EMADecay));
        if (LabelSmoothingFactor < 0 || LabelSmoothingFactor > 1)
            throw new ArgumentException("LabelSmoothingFactor must be between 0 and 1", nameof(LabelSmoothingFactor));
        if (SelfDistillationGenerations < 1)
            throw new ArgumentException("SelfDistillationGenerations must be at least 1", nameof(SelfDistillationGenerations));
        if (MultiTokenLookaheadSteps < 0)
            throw new ArgumentOutOfRangeException(nameof(MultiTokenLookaheadSteps), MultiTokenLookaheadSteps, "MultiTokenLookaheadSteps cannot be negative.");
        if (double.IsNaN(MultiTokenLossWeight) || double.IsInfinity(MultiTokenLossWeight) || MultiTokenLossWeight < 0)
            throw new ArgumentOutOfRangeException(nameof(MultiTokenLossWeight), MultiTokenLossWeight, "MultiTokenLossWeight must be finite and non-negative.");
        ValidateTeacherSources();
        if (OnPolicyRolloutInterval < 1)
            throw new ArgumentOutOfRangeException(nameof(OnPolicyRolloutInterval), OnPolicyRolloutInterval, "OnPolicyRolloutInterval must be at least 1.");
        if (OnPolicyRolloutTokens < 1)
            throw new ArgumentOutOfRangeException(nameof(OnPolicyRolloutTokens), OnPolicyRolloutTokens, "OnPolicyRolloutTokens must be at least 1.");

        ValidateValidationData();

        // If validation is enabled, validation data must be provided
        if (ValidateAfterEpoch && ValidationInputs == null)
            throw new ArgumentException("Validation data must be provided when ValidateAfterEpoch is true");
    }

    /// <summary>
    /// Gets or sets whether some distillation batches train on sequences the student generated itself (on-policy
    /// distillation) instead of the dataset's.
    /// </summary>
    /// <value><c>false</c> by default.</value>
    /// <remarks>
    /// <para>
    /// When on, every <see cref="OnPolicyRolloutInterval"/>-th distillation batch is replaced by a rollout: the student
    /// continues each sequence in the batch with <see cref="OnPolicyRolloutTokens"/> tokens sampled from its own
    /// next-token distribution, the teacher scores that sequence, and the step distills on it. The rolled-out batch has
    /// no ground-truth labels, so it trains on the teacher term alone. Both the in-memory and the streaming
    /// distillation loops apply it, and with a streaming seed (<c>StreamingTrainingOptions.Seed</c>) the sampled tokens
    /// are reproducible, including across a resume from a checkpoint.
    /// </para>
    /// <para>
    /// It needs a token-sequence student: batches of token ids shaped <c>[batch, length]</c> and next-token logits
    /// <c>[batch, length, vocabulary]</c> out. Any other shape stops training with a <see cref="NotSupportedException"/>
    /// at the first rollout.
    /// </para>
    /// <para><b>For Beginners:</b> A student trained only on the dataset's text never sees its own mistakes, so at
    /// generation time one wrong word can lead it somewhere it has never been. Turning this on lets the student write a
    /// few words of its own now and then, and the teacher shows it how to continue from there.</para>
    /// </remarks>
    public bool EnableOnPolicyRollouts { get; set; }

    /// <summary>
    /// Gets or sets how often a distillation batch is a rollout when <see cref="EnableOnPolicyRollouts"/> is on.
    /// </summary>
    /// <value>Every <c>4</c>th batch by default; at least <c>1</c> (every batch).</value>
    /// <remarks>
    /// <para>Counted in distillation batches (each loader batch is split into <see cref="BatchSize"/>-row batches, and with
    /// gradient accumulation several of them make one optimizer step).</para>
    /// <para><b>For Beginners:</b> 4 means one batch in four uses the student's own text and three use the dataset.</para>
    /// </remarks>
    public int OnPolicyRolloutInterval { get; set; } = 4;

    /// <summary>
    /// Gets or sets how many tokens the student generates for each sequence of a rollout batch.
    /// </summary>
    /// <value><c>16</c> by default; at least <c>1</c>.</value>
    /// <remarks>
    /// <para>Each generated token is appended and the oldest one dropped, so the batch keeps its length; a value at or
    /// above the sequence length replaces the whole sequence with generated tokens. Each token costs one student forward
    /// over the batch.</para>
    /// <para><b>For Beginners:</b> How many words the student writes on its own before the teacher grades them.</para>
    /// </remarks>
    public int OnPolicyRolloutTokens { get; set; } = 16;
}
