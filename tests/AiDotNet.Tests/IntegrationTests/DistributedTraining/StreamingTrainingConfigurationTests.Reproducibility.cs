using System;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

public sealed partial class StreamingTrainingConfigurationTests
{
    [Fact(Timeout = 90000)]
    public async Task InProcessDdp_FixedSeedAndWorldSize_ReproduceEveryParameterBit()
    {
        const int worldSize = 3;
        var (inputs, targets) = CreateDataset(sampleCount: 36, seed: 701);

        async Task<byte[]> Run(params int[] launchOrder)
        {
            string session = Guid.NewGuid().ToString("N");
            var backends = Enumerable.Range(0, worldSize)
                .Select(rank => new InMemoryCommunicationBackend<float>(rank, worldSize, session)).ToArray();
            var weights = new byte[worldSize][];
            try
            {
                await Task.WhenAll(launchOrder.Select(rank => Task.Run(async () =>
                {
                    var optimizer = CreateAdam();
                    using var model = CreateMlp(optimizer);
                    var initial = CreateInitialWeights(model.GetParameters().Length, seed: 702);
                    model.SetParameters(initial.Clone());
                    await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                        .ConfigureModel(model)
                        .ConfigureOptimizer(optimizer)
                        .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 4))
                        .ConfigureGpuAcceleration(CpuOnlyConfig())
                        .ConfigureDistributedTraining(backends[rank], DistributedStrategy.DDP)
                        .ConfigureStreamingTraining(StepOptions(maxSteps: 6, seed: 703))
                        .BuildAsync();

                    var trained = model.GetParameters();
                    Assert.True(MaxAbsDiff(initial, trained) > 1e-3);
                    weights[rank] = MemoryMarshal.AsBytes(trained.AsSpan()).ToArray();
                })));

                for (int rank = 1; rank < worldSize; rank++)
                    Assert.Equal(weights[0], weights[rank]);
                return weights[0];
            }
            finally
            {
                Shutdown(backends);
            }
        }

        var ascending = await Run(0, 1, 2);
        var descending = await Run(2, 1, 0);
        Assert.Equal(ascending, descending);
    }
}
