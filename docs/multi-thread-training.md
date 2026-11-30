# Training on multiple threads

## One model replica per worker

For CPU data-parallel training in a single process, give each worker a model, an optimizer, and a streaming data loader. Configure the builder for `DistributedStrategy.DDP`. Workers exchange gradients before they update their local replicas. Each replica holds a full copy of the model and optimizer state.

Use `InMemoryCommunicationBackend<float>` for workers in the same process. Create one backend per rank with the same world size and session ID. Use a fresh session ID for each training run. All workers must participate in the same collectives, so launch their builds concurrently and wait for all of them before shutting down their backends.

This example assumes `CreateModel` and `CreateOptimizer` construct fresh instances, `InitializeWeights` gives each replica the same initial parameters, and `CreateLoader` opens an independent loader over the same ordered dataset. The streaming builder assigns the shards. A per-rank batch size of four gives a global batch of twelve for a full step with three workers.

```csharp
const int worldSize = 3;
string session = Guid.NewGuid().ToString("N");
var backends = Enumerable.Range(0, worldSize)
    .Select(rank => new InMemoryCommunicationBackend<float>(rank, worldSize, session))
    .ToArray();

try
{
    var weightsByRank = await Task.WhenAll(Enumerable.Range(0, worldSize).Select(rank => Task.Run(async () =>
    {
        var optimizer = CreateOptimizer();
        using var model = CreateModel(optimizer);
        InitializeWeights(model, seed: 702);
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(CreateLoader(batchSize: 4))
            .ConfigureGpuAcceleration(new GpuAccelerationConfig
            {
                DeviceType = GpuDeviceType.CPU,
                UsageLevel = GpuUsageLevel.AlwaysCpu
            })
            .ConfigureDistributedTraining(backends[rank], DistributedStrategy.DDP)
            .ConfigureStreamingTraining(new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 703,
                MaxSteps = 6
            })
            .BuildAsync();

        return model.GetParameters().ToArray();
    })));
}
finally
{
    foreach (var backend in backends)
        if (backend.IsInitialized) backend.Shutdown();
}
```

Keep the shard count, initial weights, streaming seed, input order, and compute backend fixed when checking reproducibility. The in-memory backend reduces contributions in rank order. The CPU regression exercises six Adam updates and compares every parameter byte within and across two independent three-rank runs. A serial run with different batch grouping can change floating-point rounding. [Reproducibility test](../tests/AiDotNet.Tests/IntegrationTests/DistributedTraining/StreamingTrainingConfigurationTests.Reproducibility.cs)

## Training one shared model

The tape-based training API rejects concurrent training calls on one model instance. Concurrent optimizer dictionaries protect dictionary operations. The forward pass, gradients, mutable layer state, and parameter writes still need coordination.

| Proposed trainer | Intended workload | Current status |
| --- | --- | --- |
| HOGWILD! | Sparse updates with limited overlap where the application can tolerate stale gradients. Convergence depends on sparsity and bounded contention. | Proposed. Shared-parameter updates require atomic stores in the underlying kernels. Mixed-precision weight swaps and checkpoint recomputation also require coordination. |
| Striped-lock trainer | Shared parameters with conflicting updates serialized under per-stripe locks. | Proposed. A training step would also need to isolate mutable forward and backward state. |

The tracking issue covers both proposed trainers and the four-workload comparison with PyTorch DDP. [AiDotNet #1369](https://github.com/ooples/AiDotNet/issues/1369)
