using AiDotNet.Enums;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// Unified configuration for self-supervised learning with industry-standard defaults.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Self-supervised learning (SSL) learns useful representations
/// from unlabeled data. This configuration controls how SSL pretraining works, including
/// the method to use, batch size, training epochs, and method-specific settings.</para>
///
/// <para><b>Key features:</b></para>
/// <list type="bullet">
/// <item>Automatic method selection (defaults to SimCLR)</item>
/// <item>Industry-standard defaults that work well out-of-the-box</item>
/// <item>Method-specific settings for fine-tuning (MoCo, BYOL, DINO, MAE)</item>
/// <item>Evaluation settings for linear probe and k-NN evaluation</item>
/// </list>
///
/// <para><b>Example - Simple usage with defaults:</b></para>
/// <code>
/// var result = builder
///     .ConfigureModel(encoder)
///     .ConfigureSelfSupervisedLearning()  // Uses SimCLR with defaults
///     .Build(unlabeledData);
/// </code>
///
/// <para><b>Example - Custom configuration:</b></para>
/// <code>
/// builder.ConfigureSelfSupervisedLearning(config =>
/// {
///     config.Method = MoCoV2&lt;double&gt;.Create(encoder, encoderOutputDim, createEncoderCopy);
///     config.PretrainingEpochs = 200;
///     config.BatchSize = 256;
///     config.MoCo = new MoCoConfig { QueueSize = 65536 };
/// });
/// </code>
/// </remarks>
public class SelfSupervisedLearningConfig<T>
{
    // === Core Settings ===

    /// <summary>
    /// Gets or sets the SSL method to use.
    /// </summary>
    /// <value>
    /// An SSL method, or <c>null</c> (the default) to use <see cref="SimCLR{T}"/> — the standard
    /// contrastive baseline, and what this library has always defaulted to.
    /// </value>
    /// <remarks>
    /// <para>
    /// The library ships <see cref="SimCLR{T}"/>, <see cref="MoCo{T}"/>, <see cref="MoCoV2{T}"/>,
    /// <see cref="MoCoV3{T}"/>, <see cref="BYOL{T}"/>, <see cref="SimSiam{T}"/>,
    /// <see cref="BarlowTwins{T}"/>, <see cref="DINO{T}"/>, <see cref="iBOT{T}"/> and
    /// <see cref="MAE{T}"/>, each with a static <c>Create</c> factory that builds it from an encoder.
    /// Any other <see cref="ISelfSupervisedLearningMethod{T}"/> works too.
    /// </para>
    /// <para><b>For Beginners:</b> An SSL method is the strategy used to learn from unlabeled data.
    /// Leave this null to get SimCLR, which is simple and performs well. Pick another when you have a
    /// reason to: MoCo variants for limited GPU memory, BYOL or SimSiam to avoid negative samples,
    /// DINO for Vision Transformers, MAE for masked autoencoding.</para>
    /// <para>
    /// This holds a live method object that owns the encoder, so it is not part of the JSON
    /// checkpoint. <see cref="SelfSupervisedLearningSession{T}.FromCheckpoint"/> already takes a method factory to
    /// rebuild it; the method's name is still recorded by <see cref="GetConfiguration"/>.
    /// </para>
    /// </remarks>
    [System.Text.Json.Serialization.JsonIgnore]
    public ISelfSupervisedLearningMethod<T>? Method { get; set; }

    /// <summary>
    /// Gets or sets the number of pretraining epochs.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>100</c></para>
    /// <para>SSL typically requires more epochs than supervised learning. Research papers often use 200-1000 epochs.</para>
    /// </remarks>
    public int? PretrainingEpochs { get; set; }

    /// <summary>
    /// Gets or sets the batch size for pretraining.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>256</c></para>
    /// <para>Larger batch sizes generally help contrastive methods (SimCLR benefits from 4096-8192).</para>
    /// </remarks>
    public int? BatchSize { get; set; }

    /// <summary>
    /// Gets or sets the base learning rate.
    /// </summary>
    /// <remarks>
    /// <para>Default: the method's paper value for its own optimizer, for example <c>0.2</c> for BYOL and <c>1.5e-4</c> for
    /// MAE; <c>1e-3</c> with another optimizer.</para>
    /// <para>The effective learning rate is: base_lr * batch_size / 256</para>
    /// </remarks>
    public double? LearningRate { get; set; }

    /// <summary>
    /// Gets or sets whether to use cosine learning rate decay.
    /// </summary>
    /// <remarks>
    /// <para>Default: the method's own schedule: cosine, except for MoCo (v1), which steps down twice.</para>
    /// <para>Cosine decay is standard for SSL pretraining.</para>
    /// </remarks>
    public bool? UseCosineDecay { get; set; }

    /// <summary>
    /// Gets or sets the number of warmup epochs.
    /// </summary>
    /// <remarks>
    /// <para>Default: the method's paper value: <c>10</c>, <c>40</c> for MoCo v3 and MAE, none for MoCo, MoCo v2 and
    /// SimSiam.</para>
    /// <para>Linear warmup helps stabilize early training.</para>
    /// </remarks>
    public int? WarmupEpochs { get; set; }

    /// <summary>
    /// Gets or sets the weight decay (L2 regularization).
    /// </summary>
    /// <remarks>
    /// <para>Default: the method's paper value for its own optimizer, for example <c>1e-4</c> for MoCo and <c>0.05</c> for
    /// MAE; none with another optimizer.</para>
    /// </remarks>
    public double? WeightDecay { get; set; }

    // === Projection Head Settings ===

    /// <summary>
    /// Gets or sets the output dimension of the projection head.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>128</c></para>
    /// <para>Common values: 128 (SimCLR, MoCo), 256 (BYOL), 2048 (Barlow Twins).</para>
    /// </remarks>
    public int? ProjectorOutputDimension { get; set; }

    /// <summary>
    /// Gets or sets the hidden dimension of the projection head MLP.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>2048</c></para>
    /// </remarks>
    public int? ProjectorHiddenDimension { get; set; }

    /// <summary>
    /// Gets or sets the number of layers in the projection head.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>2</c></para>
    /// <para>Common values: 2 (SimCLR, MoCo), 3 (BYOL with predictor).</para>
    /// </remarks>
    public int? ProjectorLayers { get; set; }

    // === Temperature Settings ===

    /// <summary>
    /// Gets or sets the temperature parameter for contrastive loss.
    /// </summary>
    /// <remarks>
    /// <para>Default: the method's paper value: <c>0.07</c> for MoCo, <c>0.1</c> for SimCLR, <c>0.2</c> for MoCo v2 and v3.</para>
    /// <para>Lower temperature makes the distribution sharper (harder negatives).</para>
    /// <para>Common values: 0.07 (MoCo), 0.1 (SimCLR), 0.5 (some variants).</para>
    /// </remarks>
    public double? Temperature { get; set; }

    /// <summary>
    /// Gets or sets whether to use temperature scheduling.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>false</c></para>
    /// <para>Some methods benefit from scheduling temperature during training.</para>
    /// </remarks>
    public bool? UseTemperatureScheduling { get; set; }

    // === Method-Specific Settings ===

    /// <summary>
    /// Gets or sets MoCo-specific configuration.
    /// </summary>
    public MoCoConfig? MoCo { get; set; }

    /// <summary>
    /// Gets or sets BYOL-specific configuration.
    /// </summary>
    public BYOLConfig? BYOL { get; set; }

    /// <summary>
    /// Gets or sets DINO-specific configuration.
    /// </summary>
    public DINOConfig? DINO { get; set; }

    /// <summary>
    /// Gets or sets MAE-specific configuration.
    /// </summary>
    public MAEConfig? MAE { get; set; }

    /// <summary>
    /// Gets or sets Barlow Twins-specific configuration.
    /// </summary>
    public BarlowTwinsConfig? BarlowTwins { get; set; }

    // === Evaluation Settings ===

    /// <summary>
    /// Gets or sets whether to run linear evaluation during/after pretraining.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>true</c></para>
    /// <para>Linear evaluation trains a linear classifier on frozen features to measure representation quality.</para>
    /// </remarks>
    public bool? EnableLinearEvaluation { get; set; }

    /// <summary>
    /// Gets or sets the frequency of linear evaluation (epochs).
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>10</c></para>
    /// <para>Set to 0 to only evaluate at the end of training.</para>
    /// </remarks>
    public int? LinearEvaluationFrequency { get; set; }

    /// <summary>
    /// Gets or sets whether to run k-NN evaluation.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>true</c></para>
    /// <para>k-NN evaluation is faster than linear and doesn't require training.</para>
    /// </remarks>
    public bool? EnableKNNEvaluation { get; set; }

    /// <summary>
    /// Gets or sets the number of neighbors for k-NN evaluation.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>20</c></para>
    /// </remarks>
    public int? KNNNeighbors { get; set; }

    // === Checkpointing Settings ===

    /// <summary>
    /// Gets or sets the checkpoint save frequency (epochs).
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>20</c></para>
    /// <para>Set to 0 to disable automatic checkpointing.</para>
    /// </remarks>
    public int? CheckpointFrequency { get; set; }

    /// <summary>
    /// Gets or sets the path to save checkpoints.
    /// </summary>
    public string? CheckpointPath { get; set; }

    /// <summary>
    /// Gets or sets the random seed for reproducibility.
    /// </summary>
    public int? Seed { get; set; }

    // === Distributed Training Settings ===

    /// <summary>
    /// Gets or sets the distributed training configuration.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>null</c> (single-GPU/CPU training)</para>
    /// <para>When set, enables distributed data parallel (DDP) training across multiple GPUs/nodes.</para>
    /// <para><b>For Beginners:</b> Distributed training allows you to use multiple GPUs to train faster.
    /// Each GPU processes a different batch, and gradients are averaged across all GPUs. This is
    /// especially important for SSL methods like SimCLR that benefit from very large effective batch sizes.</para>
    /// </remarks>
    public SelfSupervisedLearningDistributedConfig? Distributed { get; set; }

    /// <summary>
    /// Gets or sets the optimizer type for SSL training.
    /// </summary>
    /// <remarks>
    /// <para>Default: the optimizer of the method's paper.</para>
    /// <para>LARS is recommended for large batch SSL training. LAMB is better for transformer-based encoders.</para>
    /// </remarks>
    public SelfSupervisedLearningOptimizerType? OptimizerType { get; set; }

    /// <summary>
    /// Creates a new SSL configuration with industry-standard defaults.
    /// </summary>
    public SelfSupervisedLearningConfig()
    {
    }



    /// <summary>
    /// Gets the configuration as a dictionary for logging or serialization.
    /// </summary>
    /// <returns>A dictionary containing all configuration values.</returns>
    public IDictionary<string, object> GetConfiguration()
    {
        var config = new Dictionary<string, object>();

        if (Method is not null) config["method"] = Method.Name;
        if (PretrainingEpochs.HasValue) config["pretrainingEpochs"] = PretrainingEpochs.Value;
        if (BatchSize.HasValue) config["batchSize"] = BatchSize.Value;
        if (LearningRate.HasValue) config["learningRate"] = LearningRate.Value;
        if (Temperature.HasValue) config["temperature"] = Temperature.Value;
        if (ProjectorOutputDimension.HasValue) config["projectorOutputDimension"] = ProjectorOutputDimension.Value;
        if (EnableLinearEvaluation.HasValue) config["enableLinearEvaluation"] = EnableLinearEvaluation.Value;
        if (EnableKNNEvaluation.HasValue) config["enableKNNEvaluation"] = EnableKNNEvaluation.Value;
        if (Seed.HasValue) config["seed"] = Seed.Value;

        if (MoCo is not null) config["moco"] = MoCo.GetConfiguration();
        if (BYOL is not null) config["byol"] = BYOL.GetConfiguration();
        if (DINO is not null) config["dino"] = DINO.GetConfiguration();
        if (MAE is not null) config["mae"] = MAE.GetConfiguration();
        if (BarlowTwins is not null) config["barlowTwins"] = BarlowTwins.GetConfiguration();
        if (Distributed is not null) config["distributed"] = Distributed.GetConfiguration();
        if (OptimizerType.HasValue) config["optimizerType"] = OptimizerType.Value.ToString();

        return config;
    }
}

/// <summary>
/// Configuration for distributed SSL training using DDP (Distributed Data Parallel).
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> This configuration enables training across multiple GPUs or machines.
/// DDP (Distributed Data Parallel) is the industry-standard approach used by PyTorch, TensorFlow,
/// and JAX for distributed training.</para>
///
/// <para><b>How DDP works for SSL:</b></para>
/// <list type="number">
/// <item>Each GPU/worker processes its own batch of data</item>
/// <item>Each worker computes local gradients</item>
/// <item>Gradients are averaged across all workers (AllReduce)</item>
/// <item>All workers apply the same averaged gradients</item>
/// <item>All workers now have identical parameters</item>
/// </list>
///
/// <para><b>SSL-specific benefits:</b></para>
/// <list type="bullet">
/// <item>Contrastive methods like SimCLR benefit from larger effective batch sizes</item>
/// <item>DDP with 4 GPUs and batch_size=1024 gives effective batch size of 4096</item>
/// <item>Memory bank methods like MoCo can share queue across workers</item>
/// </list>
/// </remarks>
public class SelfSupervisedLearningDistributedConfig
{
    /// <summary>
    /// Gets or sets whether distributed training is enabled.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>false</c></para>
    /// </remarks>
    public bool Enabled { get; set; } = false;

    /// <summary>
    /// Gets or sets the number of workers (GPUs/processes) for distributed training.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>1</c></para>
    /// <para>Set to the number of GPUs available for training.</para>
    /// </remarks>
    public int WorldSize { get; set; } = 1;

    /// <summary>
    /// Gets or sets the rank of this worker (0-indexed).
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>0</c></para>
    /// <para>Each worker must have a unique rank from 0 to WorldSize-1.</para>
    /// </remarks>
    public int Rank { get; set; } = 0;

    /// <summary>
    /// Gets or sets whether to synchronize BatchNorm statistics across workers.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>true</c></para>
    /// <para>SyncBN is important for SSL methods where batch statistics affect training.</para>
    /// </remarks>
    public bool SyncBatchNorm { get; set; } = true;

    /// <summary>
    /// Gets or sets the gradient synchronization frequency.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>1</c> (sync every step)</para>
    /// <para>Set to higher values for gradient accumulation across workers.</para>
    /// </remarks>
    public int GradientSyncFrequency { get; set; } = 1;

    /// <summary>
    /// Gets or sets whether to use gradient compression for communication.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>false</c></para>
    /// <para>Gradient compression reduces communication overhead but may affect convergence.</para>
    /// </remarks>
    public bool UseGradientCompression { get; set; } = false;

    /// <summary>
    /// Gets or sets the communication backend type.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>SelfSupervisedLearningCommunicationBackend.InMemory</c></para>
    /// <para>Use NCCL for multi-GPU, MPI for multi-node training.</para>
    /// </remarks>
    public SelfSupervisedLearningCommunicationBackend Backend { get; set; } = SelfSupervisedLearningCommunicationBackend.InMemory;

    /// <summary>
    /// Gets or sets whether all workers share the same memory queue (for MoCo).
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>true</c></para>
    /// <para>When true, the memory queue is synchronized across workers for MoCo methods.</para>
    /// </remarks>
    public bool SharedMemoryQueue { get; set; } = true;

    /// <summary>
    /// Gets or sets whether to use find_unused_parameters behavior.
    /// </summary>
    /// <remarks>
    /// <para>Default: <c>false</c></para>
    /// <para>Enable if some parameters don't receive gradients (e.g., frozen layers).</para>
    /// </remarks>
    public bool FindUnusedParameters { get; set; } = false;

    /// <summary>
    /// Gets the configuration as a dictionary.
    /// </summary>
    public IDictionary<string, object> GetConfiguration()
    {
        return new Dictionary<string, object>
        {
            ["enabled"] = Enabled,
            ["worldSize"] = WorldSize,
            ["rank"] = Rank,
            ["syncBatchNorm"] = SyncBatchNorm,
            ["gradientSyncFrequency"] = GradientSyncFrequency,
            ["useGradientCompression"] = UseGradientCompression,
            ["backend"] = Backend.ToString(),
            ["sharedMemoryQueue"] = SharedMemoryQueue
        };
    }
}

/// <summary>
/// Optimizer types optimized for SSL training.
/// </summary>
public enum SelfSupervisedLearningOptimizerType
{
    /// <summary>
    /// Standard SGD with momentum.
    /// </summary>
    SGD,

    /// <summary>
    /// Adam optimizer (good for small batches).
    /// </summary>
    Adam,

    /// <summary>
    /// AdamW with decoupled weight decay.
    /// </summary>
    AdamW,

    /// <summary>
    /// LARS (Layer-wise Adaptive Rate Scaling) - recommended for large batch SSL.
    /// </summary>
    LARS,

    /// <summary>
    /// LAMB (Layer-wise Adaptive Moments for Batch training) - good for transformers.
    /// </summary>
    LAMB
}

/// <summary>
/// Communication backends for distributed SSL training.
/// </summary>
public enum SelfSupervisedLearningCommunicationBackend
{
    /// <summary>
    /// In-memory communication (single machine, testing).
    /// </summary>
    InMemory,

    /// <summary>
    /// NCCL backend (NVIDIA GPUs, best for multi-GPU).
    /// </summary>
    NCCL,

    /// <summary>
    /// MPI backend (multi-node, HPC clusters).
    /// </summary>
    MPI,

    /// <summary>
    /// Gloo backend (CPU or fallback).
    /// </summary>
    Gloo
}
