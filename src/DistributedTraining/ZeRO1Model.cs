using AiDotNet.Helpers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;

namespace AiDotNet.DistributedTraining;

/// <summary>
/// Implements ZeRO Stage 1 model wrapper - shards optimizer states only.
/// </summary>
/// <remarks>
/// <para><b>Strategy Overview:</b>
/// ZeRO Stage 1 (Zero Redundancy Optimizer) shards only the optimizer states (momentum, variance buffers)
/// across processes while keeping parameters and gradients replicated. This provides memory savings
/// for the optimizer state without changing the training communication pattern significantly.
/// </para>
/// <para><b>For Beginners:</b>
/// This class implements ZeRO Stage 1, which is a middle ground between DDP and full sharding.
/// The model parameters and gradients are replicated (like DDP), but the optimizer's internal state
/// (like momentum buffers in Adam) is split across processes to save memory.
/// </para>
/// <para>
/// Think of it like a team where everyone has the full playbook (parameters) and shares all their
/// notes (gradients), but each person keeps their own personal training journal (optimizer state)
/// rather than everyone keeping a copy of everyone's journals.
/// </para>
/// <para><b>Use Cases:</b>
/// - When optimizer state is large (Adam, RMSprop) but model fits in memory
/// - Want some memory savings without full FSDP complexity
/// - Gradual migration path from DDP to ZeRO-3/FSDP
/// </para>
/// <para><b>Trade-offs:</b>
/// - Memory: Good - saves optimizer state memory (4x for Adam: fp32 params + momentum + variance + gradients)
/// - Communication: Low - same as DDP (AllReduce gradients)
/// - Complexity: Low - similar to DDP, works with ZeRO1Optimizer
/// - Best for: Large models with stateful optimizers, transitioning from DDP
/// </para>
/// <para>
/// Example:
/// <code>
/// // Original model
/// var model = new NeuralNetworkModel&lt;double&gt;(...);
///
/// // Wrap it for ZeRO-1 distributed training
/// var backend = new InMemoryCommunicationBackend&lt;double&gt;(rank: 0, worldSize: 4);
/// var config = new ShardingConfiguration&lt;double&gt;(backend);
/// var zero1Model = new ZeRO1Model&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(model, config);
///
/// // Use with ZeRO1Optimizer for full ZeRO-1 benefits
/// var zero1Optimizer = new ZeRO1Optimizer&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(optimizer, config);
/// </code>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type</typeparam>
/// <typeparam name="TInput">The input type for the model</typeparam>
/// <typeparam name="TOutput">The output type for the model</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("ZeRO: Memory Optimizations Toward Training Trillion Parameter Models", "https://arxiv.org/abs/1910.02054")]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
public partial class ZeRO1Model<T, TInput, TOutput> : ShardedModelBase<T, TInput, TOutput>
{
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _computedGradients;

    /// <inheritdoc/>
    protected override void InvalidateLayoutState()
    {
        base.InvalidateLayoutState();
        _computedGradients = null;
    }

    /// <summary>
    /// Creates a new ZeRO-1 model wrapping an existing model.
    /// </summary>
    /// <param name="wrappedModel">The model to wrap with ZeRO-1 capabilities</param>
    /// <param name="config">Configuration for sharding and communication</param>
    /// <exception cref="ArgumentNullException">Thrown if model or config is null</exception>
    public ZeRO1Model(IFullModel<T, TInput, TOutput> wrappedModel, IShardingConfiguration<T> config)
        : base(wrappedModel, config)
    {
        // Sharding is initialized lazily via EnsureShardingInitialized() to avoid virtual calls in constructor
    }

    /// <summary>
    /// Initializes ZeRO-1 - no parameter sharding, keeps full parameters like DDP.
    /// </summary>
    protected override void InitializeSharding()
    {
        var fullParameters = InterfaceGuard.Parameterizable(WrappedModel).GetParameters();

        // In ZeRO-1, parameters are replicated (no sharding at model level)
        // Optimizer state sharding is handled by ZeRO1Optimizer
        ShardStartIndex = 0;
        ShardSize = fullParameters.Length;
        LocalShard = new Vector<T>(fullParameters.ToArray());

        CachedFullParameters = null;
    }

    /// <inheritdoc/>
    private protected override bool HoldsAllParameters => true;

    /// <inheritdoc/>
    public override void SynchronizeGradients()
    {
        EnsureShardingInitialized();
        if (_computedGradients == null)
        {
            throw new InvalidOperationException(
                "Gradients have not been computed. Call Train() before SynchronizeGradients().");
        }

        // ZeRO Stage-2 offload: bring gradients to CPU + drop GPU cache
        // entry before the reduce. No-op when CpuOffloadGradients is off.
        OffloadGradientsToCpu(_computedGradients);
        // Same as DDP - AllReduce all gradients
        Config.CommunicationBackend.AllReduce(_computedGradients, ReductionOperation.Average);
        CachedFullParameters = null;
    }

    /// <inheritdoc/>
    public override void Train(TInput input, TOutput expectedOutput)
    {
        // Sharding initializes lazily; without this the first call read an empty LocalShard.
        EnsureShardingInitialized();

        // ZeRO-1 workflow with explicit gradient computation:
        //   1. ComputeGradients: Forward + backward pass to compute TRUE gradients
        //   2. AllReduce gradients (average across all processes - same as DDP)
        //   3. ApplyGradients: Update local parameters using averaged gradients
        //
        // ZeRO-1 is like DDP for the model - full parameters and gradients on each process.
        // The difference is that ZeRO-1 pairs with ZeRO1Optimizer which shards optimizer states.

        // Refresh the layout BEFORE restoring LocalShard. If the wrapped model was resized since the last
        // step, writing the stale shard back would return it to the old count and hide the resize from the
        // layout check that follows gradient computation.
        EnsureShardingInitialized();

        // Set full parameters for gradient computation
        InterfaceGuard.Parameterizable(WrappedModel).SetParameters(LocalShard);

        // Compute TRUE gradients using the model's gradient computation
        _computedGradients = ComputeGradientsForCurrentLayout(input, expectedOutput);

        if (Config.AutoSyncGradients)
        {
            // Synchronize gradients via AllReduce
            SynchronizeGradients();

            // Apply the averaged gradients to update parameters
            // The configured learning rate, as DDP and FSDP use (this was a hard-coded 0.01). For adaptive
            // optimizers, use ZeRO1Optimizer, which shards the optimizer state.
            InterfaceGuard.GradientComputable(WrappedModel).ApplyGradients(_computedGradients, Config.LearningRate);

            // Get updated parameters back to LocalShard
            LocalShard = InterfaceGuard.Parameterizable(WrappedModel).GetParameters();
            InterfaceGuard.Parameterizable(WrappedModel).SetParameters(LocalShard);
            // Cache invalidated by SynchronizeGradients
        }
        else
        {
            // Without gradient synchronization, apply gradients locally
            InterfaceGuard.GradientComputable(WrappedModel).ApplyGradients(_computedGradients, Config.LearningRate);
            LocalShard = InterfaceGuard.Parameterizable(WrappedModel).GetParameters();
        }
        // Note: Cache not invalidated if AutoSyncGradients is false,
        // allowing multiple predictions to benefit from cached full parameters

        // ZeRO Stage-3 param offload: drop GPU-cached params so the next
        // forward re-uploads from the updated CPU-resident values. No-op
        // when CpuOffloadParams is off.
        OffloadParamsToCpu();
    }

    /// <inheritdoc/>
    public override TOutput Predict(TInput input)
    {
        // Sharding initializes lazily; without this the first call read an empty LocalShard.
        EnsureShardingInitialized();

        InterfaceGuard.Parameterizable(WrappedModel).SetParameters(LocalShard);
        return WrappedModel.Predict(input);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = WrappedModel.GetModelMetadata();
        metadata.SetProperty("IsDistributed", true);
        metadata.SetProperty("Strategy", "ZeRO-1");
        metadata.SetProperty("WorldSize", WorldSize);
        metadata.SetProperty("Rank", Rank);
        metadata.SetProperty("OptimizerStateSharded", true);
        metadata.SetProperty("ParametersReplicated", true);
        metadata.SetProperty("GradientsReplicated", true);
        return metadata;
    }

    /// <inheritdoc/>
    public override IFullModel<T, TInput, TOutput> WithParameters(Vector<T> parameters)
    {
        var newModel = InterfaceGuard.Parameterizable(WrappedModel).WithParameters(parameters);
        return new ZeRO1Model<T, TInput, TOutput>(newModel, Config);
    }

    /// <inheritdoc/>
    public override void SaveModel(string filePath)
    {
        Config.CommunicationBackend.Barrier();
        try
        {
            base.SaveModel(filePath);
        }
        finally
        {
            Config.CommunicationBackend.Barrier();
        }
    }

    /// <inheritdoc/>
    public override void LoadModel(string filePath)
    {
        Config.CommunicationBackend.Barrier();
        try
        {
            base.LoadModel(filePath);
        }
        finally
        {
            Config.CommunicationBackend.Barrier();
        }
    }
}
