using AiDotNet.Enums;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// Settings of self-supervised pretraining. A value left at null takes the one the chosen method was published with.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Self-supervised learning teaches a network from data without labels. Choose a method, give it your
/// network and hand the same settings to it:</para>
/// <code>
/// builder.ConfigureSelfSupervisedLearning(config =>
/// {
///     config.PretrainingEpochs = 200;
///     config.BatchSize = 256;
///     config.MoCo = new MoCoConfig { QueueSize = 4096 };
///     config.Method = new MoCoV2&lt;double&gt;(encoder, encoderOutputDimension: 512, config);
/// });
/// </code>
/// </remarks>
public class SelfSupervisedLearningConfig<T>
{
    /// <summary>
    /// Gets or sets the method: <see cref="SimCLR{T}"/>, <see cref="MoCo{T}"/>, <see cref="MoCoV2{T}"/>, <see cref="MoCoV3{T}"/>,
    /// <see cref="BYOL{T}"/>, <see cref="SimSiam{T}"/>, <see cref="BarlowTwins{T}"/>, <see cref="DINO{T}"/>, <see cref="iBOT{T}"/>,
    /// <see cref="MAE{T}"/> or one of your own. Pass this object to its constructor, so that it reads these settings.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public ISelfSupervisedLearningMethod<T>? Method { get; set; }

    /// <summary>Gets or sets the number of passes over the data.</summary>
    public int? PretrainingEpochs { get; set; }

    /// <summary>Gets or sets the number of samples per step.</summary>
    public int? BatchSize { get; set; }

    /// <summary>Gets or sets whether every epoch visits the samples in a new random order. Default: true.</summary>
    public bool ShuffleData { get; set; } = true;

    /// <summary>
    /// Gets or sets whether the samples that do not fill a batch at the end of an epoch are left out of that epoch. Data smaller
    /// than one batch is always used. Default: true, as in the published code.
    /// </summary>
    public bool DropIncompleteBatches { get; set; } = true;

    /// <summary>Gets or sets the seed of views, masks, order and starting weights of the heads. Default: null (random).</summary>
    public int? Seed { get; set; }

    // === Optimizer ===

    /// <summary>Gets or sets the optimizer.</summary>
    public SelfSupervisedLearningOptimizerType? OptimizerType { get; set; }

    /// <summary>
    /// Gets or sets the learning rate for a batch of 256 samples. The rate of a step is this value times
    /// <see cref="BatchSize"/> / 256.
    /// </summary>
    public double? LearningRate { get; set; }

    /// <summary>Gets or sets the learning rate at the end of the cosine decay. It is not scaled with the batch size.</summary>
    public double? FinalLearningRate { get; set; }

    /// <summary>Gets or sets whether the learning rate falls along a cosine after the warmup.</summary>
    public bool? UseCosineDecay { get; set; }

    /// <summary>Gets or sets the number of epochs over which the learning rate rises from zero.</summary>
    public int? WarmupEpochs { get; set; }

    /// <summary>Gets or sets the weight decay, or its value at the start when it is scheduled.</summary>
    public double? WeightDecay { get; set; }

    /// <summary>Gets or sets the weight decay at the end of training, reached along a cosine. Null keeps it constant, except in
    /// DINO and iBOT, which raise it to 0.4.</summary>
    public double? FinalWeightDecay { get; set; }

    /// <summary>
    /// Gets or sets whether biases and normalization weights, the parameters with one axis, are kept free of weight decay and of
    /// the layer-wise scaling of LARS and LAMB.
    /// </summary>
    public bool? ExcludeBiasAndNormalization { get; set; }

    /// <summary>Gets or sets the momentum of SGD and LARS. Default: 0.9.</summary>
    public double? Momentum { get; set; }

    /// <summary>Gets or sets the first beta of Adam, AdamW and LAMB. Default: 0.9.</summary>
    public double? Beta1 { get; set; }

    /// <summary>Gets or sets the second beta of Adam, AdamW and LAMB. Default: 0.999, and 0.95 in MAE.</summary>
    public double? Beta2 { get; set; }

    /// <summary>
    /// Gets or sets the largest norm of a gradient; 0 turns clipping off. Default: off, except in DINO and iBOT, which clip the
    /// gradient of every parameter at 3.
    /// </summary>
    public double? GradientClipNorm { get; set; }

    /// <summary>Gets or sets whether the norm is taken per parameter, as in DINO, or over all parameters.</summary>
    public bool? ClipPerParameter { get; set; }

    // === Projection head ===

    /// <summary>Gets or sets the width of the projector's output.</summary>
    public int? ProjectorOutputDimension { get; set; }

    /// <summary>Gets or sets the width of the projector's hidden layers.</summary>
    public int? ProjectorHiddenDimension { get; set; }

    /// <summary>Gets or sets the number of linear layers of the projector.</summary>
    public int? ProjectorLayers { get; set; }

    // === Temperature ===

    /// <summary>Gets or sets the temperature of the contrastive losses, or its value at the start when it is scheduled.</summary>
    public double? Temperature { get; set; }

    /// <summary>Gets or sets the temperature at the end of training. Default: null (constant).</summary>
    public double? FinalTemperature { get; set; }

    /// <summary>Gets or sets how the temperature moves to <see cref="FinalTemperature"/>. Default: along a cosine.</summary>
    public TemperatureScheduleType TemperatureSchedule { get; set; } = TemperatureScheduleType.CosineDecay;

    // === Views ===

    /// <summary>Gets or sets the augmentation of the first view; null for the method's own.</summary>
    public ViewAugmentation? FirstViewAugmentation { get; set; }

    /// <summary>Gets or sets the augmentation of the second view; null for the method's own.</summary>
    public ViewAugmentation? SecondViewAugmentation { get; set; }

    /// <summary>Gets or sets the augmentation of the small crops of DINO and iBOT; null for the method's own.</summary>
    public ViewAugmentation? LocalViewAugmentation { get; set; }

    // === Method-specific settings ===

    /// <summary>Gets or sets the settings of MoCo.</summary>
    public MoCoConfig? MoCo { get; set; }

    /// <summary>Gets or sets the settings of BYOL.</summary>
    public BYOLConfig? BYOL { get; set; }

    /// <summary>Gets or sets the settings of SimSiam.</summary>
    public SimSiamConfig? SimSiam { get; set; }

    /// <summary>Gets or sets the settings of DINO; iBOT reads them too.</summary>
    public DINOConfig? DINO { get; set; }

    /// <summary>Gets or sets the settings that only iBOT has.</summary>
    public IBOTConfig? IBOT { get; set; }

    /// <summary>Gets or sets the settings of MAE.</summary>
    public MAEConfig? MAE { get; set; }

    /// <summary>Gets or sets the settings of Barlow Twins.</summary>
    public BarlowTwinsConfig? BarlowTwins { get; set; }

    // === Evaluation ===

    /// <summary>
    /// Gets or sets whether a linear classifier on the frozen encoder measures its quality during training. It needs labelled
    /// data. Default: false.
    /// </summary>
    public bool EnableLinearEvaluation { get; set; }

    /// <summary>Gets or sets after how many epochs the evaluations run; the last epoch always counts. Default: 10.</summary>
    public int EvaluationFrequency { get; set; } = 10;

    /// <summary>Gets or sets the number of epochs the linear classifier trains. Default: 100.</summary>
    public int LinearEvaluationEpochs { get; set; } = 100;

    /// <summary>
    /// Gets or sets whether a nearest-neighbour classifier on the encoder's output measures its quality during training. It needs
    /// labelled data. Default: true.
    /// </summary>
    public bool EnableKNNEvaluation { get; set; } = true;

    /// <summary>Gets or sets the number of neighbours that vote. Default: 20.</summary>
    public int KNNNeighbors { get; set; } = 20;

    // === Checkpoints ===

    /// <summary>Gets or sets after how many epochs a checkpoint is written to <see cref="CheckpointPath"/>; 0 writes one only at the end. Default: 10.</summary>
    public int CheckpointFrequency { get; set; } = 10;

    /// <summary>Gets or sets the file checkpoints are written to; null writes none.</summary>
    public string? CheckpointPath { get; set; }

    /// <summary>Gets or sets whether training continues from <see cref="CheckpointPath"/> when that file exists. Default: false.</summary>
    public bool ResumeFromCheckpoint { get; set; }

    // === Several workers ===

    /// <summary>Gets or sets the settings for training with several workers; null for one worker.</summary>
    public SelfSupervisedLearningDistributedConfig? Distributed { get; set; }

    /// <summary>Creates a copy of these settings. The copy has no <see cref="Method"/>, because a method belongs to one configuration.</summary>
    public SelfSupervisedLearningConfig<T> Clone()
    {
        var copy = (SelfSupervisedLearningConfig<T>)MemberwiseClone();
        copy.Method = null;
        copy.FirstViewAugmentation = FirstViewAugmentation?.Clone();
        copy.SecondViewAugmentation = SecondViewAugmentation?.Clone();
        copy.LocalViewAugmentation = LocalViewAugmentation?.Clone();
        copy.MoCo = MoCo?.Clone();
        copy.BYOL = BYOL?.Clone();
        copy.SimSiam = SimSiam?.Clone();
        copy.DINO = DINO?.Clone();
        copy.IBOT = IBOT?.Clone();
        copy.MAE = MAE?.Clone();
        copy.BarlowTwins = BarlowTwins?.Clone();
        copy.Distributed = Distributed?.Clone();
        return copy;
    }

    /// <summary>Throws when a value is outside its range.</summary>
    public void Validate()
    {
        RequirePositive(PretrainingEpochs, nameof(PretrainingEpochs));
        RequirePositive(BatchSize, nameof(BatchSize));
        RequirePositive(ProjectorOutputDimension, nameof(ProjectorOutputDimension));
        RequirePositive(ProjectorHiddenDimension, nameof(ProjectorHiddenDimension));
        RequirePositive(ProjectorLayers, nameof(ProjectorLayers));
        RequirePositive(Temperature, nameof(Temperature));
        RequirePositive(FinalTemperature, nameof(FinalTemperature));
        RequirePositive(EvaluationFrequency, nameof(EvaluationFrequency));
        RequirePositive(LinearEvaluationEpochs, nameof(LinearEvaluationEpochs));
        RequirePositive(KNNNeighbors, nameof(KNNNeighbors));
        RequireNotNegative(CheckpointFrequency, nameof(CheckpointFrequency));
        RequireNotNegative(LearningRate, nameof(LearningRate));
        RequireNotNegative(FinalLearningRate, nameof(FinalLearningRate));
        RequireNotNegative(WarmupEpochs, nameof(WarmupEpochs));
        RequireNotNegative(WeightDecay, nameof(WeightDecay));
        RequireNotNegative(FinalWeightDecay, nameof(FinalWeightDecay));
        RequireNotNegative(GradientClipNorm, nameof(GradientClipNorm));
        RequireBelowOne(Momentum, nameof(Momentum));
        RequireBelowOne(Beta1, nameof(Beta1));
        RequireBelowOne(Beta2, nameof(Beta2));
        FirstViewAugmentation?.Validate();
        SecondViewAugmentation?.Validate();
        LocalViewAugmentation?.Validate();
        MoCo?.Validate();
        BYOL?.Validate();
        SimSiam?.Validate();
        BarlowTwins?.Validate();
        MAE?.Validate();
        DINO?.Validate();
        IBOT?.Validate();
        Distributed?.Validate();
        if (ResumeFromCheckpoint && string.IsNullOrWhiteSpace(CheckpointPath))
            throw new ArgumentException("Resuming needs a checkpoint path.", nameof(CheckpointPath));
    }

    internal static void RequirePositive(double? value, string name)
    {
        if (value is { } given && !(given > 0 && !double.IsInfinity(given)))
            throw new ArgumentOutOfRangeException(name, given, "The value must be positive.");
    }

    internal static void RequireNotNegative(double? value, string name)
    {
        if (value is { } given && !(given >= 0 && !double.IsInfinity(given)))
            throw new ArgumentOutOfRangeException(name, given, "The value must not be negative.");
    }

    internal static void RequireBelowOne(double? value, string name)
    {
        if (value is { } given && !(given >= 0 && given < 1))
            throw new ArgumentOutOfRangeException(name, given, "The value must be at least 0 and below 1.");
    }

    /// <summary>Gets the settings that were set, as a dictionary.</summary>
    public IDictionary<string, object> GetConfiguration()
    {
        var config = new Dictionary<string, object>();
        void Add(string name, object? value)
        {
            if (value is not null) config[name] = value;
        }

        Add("method", Method?.Name);
        Add("pretrainingEpochs", PretrainingEpochs);
        Add("batchSize", BatchSize);
        Add("optimizerType", OptimizerType?.ToString());
        Add("learningRate", LearningRate);
        Add("finalLearningRate", FinalLearningRate);
        Add("useCosineDecay", UseCosineDecay);
        Add("warmupEpochs", WarmupEpochs);
        Add("weightDecay", WeightDecay);
        Add("finalWeightDecay", FinalWeightDecay);
        Add("gradientClipNorm", GradientClipNorm);
        Add("temperature", Temperature);
        Add("finalTemperature", FinalTemperature);
        Add("projectorOutputDimension", ProjectorOutputDimension);
        Add("projectorHiddenDimension", ProjectorHiddenDimension);
        Add("projectorLayers", ProjectorLayers);
        Add("enableLinearEvaluation", EnableLinearEvaluation);
        Add("enableKNNEvaluation", EnableKNNEvaluation);
        Add("evaluationFrequency", EvaluationFrequency);
        Add("checkpointPath", CheckpointPath);
        Add("seed", Seed);
        Add("moco", MoCo?.GetConfiguration());
        Add("byol", BYOL?.GetConfiguration());
        Add("simSiam", SimSiam?.GetConfiguration());
        Add("dino", DINO?.GetConfiguration());
        Add("ibot", IBOT?.GetConfiguration());
        Add("mae", MAE?.GetConfiguration());
        Add("barlowTwins", BarlowTwins?.GetConfiguration());
        Add("distributed", Distributed?.GetConfiguration());
        return config;
    }
}

/// <summary>
/// Settings for training with several workers. Every worker runs the same program on its own part of the data; the gradients are
/// combined before every step, so all workers keep the same weights.
/// </summary>
/// <remarks>
/// <para>The contrastive methods and Barlow Twins compare the samples of all workers, as in their published code. Every step
/// needs a batch of the same size from every worker; an epoch ends for all when one of them has no batch left.</para>
/// <para><b>For Beginners:</b> With four workers and 64 samples each, a step learns from 256 samples.</para>
/// </remarks>
public class SelfSupervisedLearningDistributedConfig
{
    /// <summary>Gets or sets whether several workers train together. Default: false.</summary>
    public bool Enabled { get; set; }

    /// <summary>Gets or sets the number of workers. Default: 1.</summary>
    public int WorldSize { get; set; } = 1;

    /// <summary>Gets or sets the number of this worker, starting at 0. Default: 0.</summary>
    public int Rank { get; set; }

    /// <summary>Gets or sets how the workers talk to each other. Default: threads of one process.</summary>
    public SelfSupervisedLearningCommunicationBackend Backend { get; set; } = SelfSupervisedLearningCommunicationBackend.InMemory;

    /// <summary>
    /// Gets or sets whether MoCo's queue takes the keys of all workers, as published, or only the worker's own. Default: true.
    /// </summary>
    public bool SharedMemoryQueue { get; set; } = true;

    /// <summary>
    /// Gets or sets whether MoCo and MoCo v2 mix the samples of all workers before they encode the keys, so that batch
    /// normalization cannot give away which samples belong together. Default: true.
    /// </summary>
    public bool ShuffleBatchNormalization { get; set; } = true;

    /// <summary>
    /// Gets or sets whether batch normalization uses the mean and variance of the samples of all workers. Default: null, what
    /// the published code of the method does: false for MoCo and MoCo v2, which mix the samples instead, true for the others.
    /// </summary>
    /// <remarks>It costs two more exchanges per batch normalization in every step.</remarks>
    public bool? SyncBatchNorm { get; set; }

    /// <summary>Creates a copy of these settings.</summary>
    public SelfSupervisedLearningDistributedConfig Clone() => (SelfSupervisedLearningDistributedConfig)MemberwiseClone();

    /// <summary>Throws when a value is outside its range.</summary>
    public void Validate()
    {
        Guard.Positive(WorldSize);
        if (Rank < 0 || Rank >= WorldSize)
            throw new ArgumentOutOfRangeException(nameof(Rank), Rank, $"The rank must be from 0 to {WorldSize - 1}.");
    }

    /// <summary>Gets these settings as a dictionary.</summary>
    public IDictionary<string, object> GetConfiguration() => new Dictionary<string, object>
    {
        ["enabled"] = Enabled,
        ["worldSize"] = WorldSize,
        ["rank"] = Rank,
        ["backend"] = Backend.ToString(),
        ["sharedMemoryQueue"] = SharedMemoryQueue,
        ["shuffleBatchNormalization"] = ShuffleBatchNormalization,
        ["syncBatchNorm"] = SyncBatchNorm?.ToString() ?? "published",
    };
}

/// <summary>The optimizers of self-supervised pretraining.</summary>
public enum SelfSupervisedLearningOptimizerType
{
    /// <summary>Stochastic gradient descent with momentum (MoCo, SimSiam).</summary>
    SGD,

    /// <summary>Adam with the weight decay in the gradient.</summary>
    Adam,

    /// <summary>Adam with decoupled weight decay (MoCo v3, DINO, iBOT, MAE).</summary>
    AdamW,

    /// <summary>Momentum with a rate per layer (SimCLR, BYOL, Barlow Twins).</summary>
    LARS,

    /// <summary>Adam with a rate per layer, for very large batches.</summary>
    LAMB,
}

/// <summary>How several workers talk to each other.</summary>
public enum SelfSupervisedLearningCommunicationBackend
{
    /// <summary>Threads of one process.</summary>
    InMemory,

    /// <summary>NVIDIA's library for graphics cards.</summary>
    NCCL,

    /// <summary>The Message Passing Interface.</summary>
    MPI,

    /// <summary>Facebook's Gloo.</summary>
    Gloo,
}
