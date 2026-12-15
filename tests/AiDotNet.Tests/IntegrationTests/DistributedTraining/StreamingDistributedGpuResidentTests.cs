using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.CheckpointManagement;
using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.MixedPrecision;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;
using Xunit;

using AiDotNet.Tests.Fixtures;
using AiDotNet.Tests.Helpers;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

/// <summary>
/// The streaming distributed tape path with the parameters and the optimizer step on CUDA (#2554). It switches the
/// process engine and clears the assembly's GPU opt-out, so it runs outside every parallel collection.
/// </summary>
[Collection(EngineCurrentGlobalStateCollection.Name)]
[Trait("Category", "GPU")]
[Trait("GpuContract", "Required")]
public sealed class StreamingDistributedGpuResidentTests
{
    private readonly ITestOutputHelper _output;
    public StreamingDistributedGpuResidentTests(ITestOutputHelper output) => _output = output;

    // One fact per strategy: the required-GPU gate identifies each case by class and method name.
    [Fact(Timeout = 180000)]
    public Task GpuResidentOptimizer_Ddp_SynchronizesBeforeGlobalNormClipping() => SynchronizesBeforeGlobalNormClipping(DistributedStrategy.DDP);

    [Fact(Timeout = 180000)]
    public Task GpuResidentOptimizer_ZeRO1_SynchronizesBeforeGlobalNormClipping() => SynchronizesBeforeGlobalNormClipping(DistributedStrategy.ZeRO1);

    [Fact(Timeout = 180000)]
    public Task GpuResidentOptimizer_ZeRO2_SynchronizesBeforeGlobalNormClipping() => SynchronizesBeforeGlobalNormClipping(DistributedStrategy.ZeRO2);

    [Fact(Timeout = 180000)]
    public Task GpuResidentOptimizer_Fsdp_SynchronizesBeforeGlobalNormClipping() => SynchronizesBeforeGlobalNormClipping(DistributedStrategy.FSDP);

    // The same exact-trajectory check with the parameters and the optimizer step on CUDA (#2554): the coordinator keeps
    // the owned shard device-resident and skips the host version bump for device-authoritative parameters, so the
    // reduce-then-clip order has to hold on that path too. A tight global-norm clip fires on every step, and clipping
    // each rank before the all-reduce (0.5*clip(g0) + 0.5*clip(g1)) would leave the single-rank clipped trajectory.
    private async Task SynchronizesBeforeGlobalNormClipping(DistributedStrategy strategy)
    {
        var previousEngine = AiDotNetEngine.Current;
        // The test assembly sets AIDOTNET_DISABLE_GPU (TestAssemblyDeterminismInit), which AlwaysGpu honours; this class
        // runs alone (EngineCurrentGlobalState) and restores it, so no parallel test sees the GPU.
        var disableGpu = Environment.GetEnvironmentVariable("AIDOTNET_DISABLE_GPU");
        Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", null);
        RequiredGpuTestContract? contract = null;

        const double tightClipNorm = 0.05;
        const int dataSeed = 31415;
        var init = StreamingDistributedEnablersTests.CreateInitialWeights(seed: 314);
        var (inputs, targets) = StreamingDistributedEnablersTests.CreateRegressionDataset(sampleCount: 24, seed: 2718);
        var cuda = new GpuAccelerationConfig
        {
            DeviceType = GpuDeviceType.CUDA,
            UsageLevel = GpuUsageLevel.AlwaysGpu,
            EnableGpuPersistence = true,
        };

        try
        {
            // Unavailability fails here, as every required GPU contract does; the lane runs only on CUDA runners.
            contract = new RequiredGpuTestContract(_output);
            async Task<(FeedForwardNeuralNetwork<float> Model, AdamOptimizer<float, Tensor<float>, Tensor<float>> Optimizer)> TrainAsync(
                int perRankBatch, ICommunicationBackend<float>? backend, bool clip)
            {
                var opt = StreamingDistributedEnablersTests.CreateAdamOptimizer(lr: 0.02, enableClipping: clip, maxGradNorm: tightClipNorm);
                var model = StreamingDistributedEnablersTests.CreateMlp(opt);
                model.SetParameters(init.Clone());
                model.SetBaseTrainOptimizer(opt);
                var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(opt)
                    .ConfigureDataLoader(StreamingDistributedEnablersTests.CreateStreamingLoader(inputs, targets, batchSize: perRankBatch), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                    {
                        Seed = dataSeed,
                        MaxSteps = 5,
                    })
                    .ConfigureGpuAcceleration(cuda);
                if (backend is not null) builder = builder.ConfigureDistributedTraining(backend, strategy);
                await builder.BuildAsync();
                return (model, opt);
            }

            var (reference, _) = await TrainAsync(perRankBatch: 8, backend: null, clip: true);
            var refWeights = reference.GetParameters();
            // The clip has to bind, or the test cannot tell the two orders apart.
            var (unclipped, _) = await TrainAsync(perRankBatch: 8, backend: null, clip: false);
            Assert.True(StreamingDistributedEnablersTests.MaxAbsDiff(refWeights, unclipped.GetParameters()) > 1e-3,
                "The 0.05 global-norm clip did not change the single-rank trajectory, so it cannot detect a per-rank clip.");

            var backends = StreamingDistributedEnablersTests.CreateBackends(worldSize: 2, useSharedMemory: false);
            try
            {
                var models = new FeedForwardNeuralNetwork<float>[2];
                var optimizers = new AdamOptimizer<float, Tensor<float>, Tensor<float>>[2];
                await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
                    (models[rank], optimizers[rank]) = await TrainAsync(perRankBatch: 4, backend: backends[rank], clip: true))));

                var gpu = Assert.IsType<AiDotNet.Tensors.Engines.DirectGpuTensorEngine>(AiDotNetEngine.Current);
                // The GPU-resident Adam step allocates its moments on the device and updates them there; the host path keeps
                // them on the host. The weights cannot show it: the build hands the trained model back host-readable.
                var moments = typeof(AdamOptimizer<float, Tensor<float>, Tensor<float>>)
                    .GetField("_tapeM", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;
                foreach (var optimizer in optimizers)
                {
                    var m = (System.Collections.Generic.IDictionary<Tensor<float>, Tensor<float>>)moments.GetValue(optimizer)!;
                    Assert.NotEmpty(m);
                    Assert.True(m.Values.Any(t => t.HasPendingGpuData || gpu.IsDeviceAuthoritative(t)),
                        $"{strategy}: the Adam moments are on the host, so the optimizer step did not run GPU-resident.");
                }

                contract.AssertExecuted();
                // Every rank steps on the same reduced, clipped gradient, so the ranks agree bit for bit.
                double ranks = StreamingDistributedEnablersTests.MaxAbsDiff(models[0].GetParameters(), models[1].GetParameters());
                Assert.True(ranks == 0.0, $"{strategy}: the ranks diverged from each other by {ranks:R}.");
                Assert.True(StreamingDistributedEnablersTests.MaxAbsDiff(refWeights, models[0].GetParameters()) < 1e-5,
                    $"{strategy}: diverged from the single-rank clipped trajectory by {StreamingDistributedEnablersTests.MaxAbsDiff(refWeights, models[0].GetParameters())}.");
            }
            finally
            {
                StreamingDistributedEnablersTests.ShutdownBackends(backends);
            }
        }
        finally
        {
            contract?.Dispose();
            Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", disableGpu);
            AiDotNetEngine.Current = previousEngine;
        }
    }
}
