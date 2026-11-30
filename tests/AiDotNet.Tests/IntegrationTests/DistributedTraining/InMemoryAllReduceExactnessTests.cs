using AiDotNet.DistributedTraining;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

public class InMemoryAllReduceExactnessTests
{
    [Fact]
    public async Task EachParticipantReceivesItsRequestedReductionAcrossSuccessiveCalls()
    {
        string session = Guid.NewGuid().ToString("N");
        var backends = Enumerable.Range(0, 2)
            .Select(rank => new InMemoryCommunicationBackend<float>(rank, 2, session)).ToArray();
        try
        {
            await Task.WhenAll(backends.Select(backend => Task.Run(() => backend.Initialize())));
            await Task.WhenAll(backends.Select((backend, rank) => Task.Run(() =>
            {
                for (int round = 1; round <= 2; round++)
                {
                    var data = new Vector<float>(new[] { (rank + 1f) * round });
                    backend.AllReduce(data, rank == 0 ? ReductionOperation.Sum : ReductionOperation.Product);
                    Assert.Equal(rank == 0 ? 3f * round : 2f * round * round, data[0]);
                }
            })));
        }
        finally
        {
            foreach (var backend in backends) backend.Shutdown();
        }
    }

    [Theory]
    [InlineData(ReductionOperation.Sum)]
    [InlineData(ReductionOperation.Average)]
    public async Task Fp32ReductionPreservesRankOrderAndScalarDivision(ReductionOperation operation)
    {
        const int count = 257;
        string session = Guid.NewGuid().ToString("N");
        float[][] inputs = [
            Enumerable.Repeat(1e16f, count).ToArray(),
            Enumerable.Repeat(-1e16f, count).ToArray(),
            Enumerable.Range(0, count).Select(i => (i - 128) * 0.125f).ToArray()
        ];
        var backends = Enumerable.Range(0, inputs.Length)
            .Select(rank => new InMemoryCommunicationBackend<float>(rank, inputs.Length, session)).ToArray();
        try
        {
            await Task.WhenAll(backends.Select(backend => Task.Run(() => backend.Initialize())));
            await Task.WhenAll(backends.Select((backend, rank) => Task.Run(() =>
            {
                var data = new Vector<float>(inputs[rank]);
                backend.AllReduce(data, operation);
                for (int i = 0; i < count; i++)
                {
                    float expected = (1e16f + -1e16f) + (i - 128) * 0.125f;
                    if (operation == ReductionOperation.Average) expected /= inputs.Length;
                    Assert.Equal(expected, data[i]);
                }
            })));
        }
        finally
        {
            foreach (var backend in backends) backend.Shutdown();
        }
    }
}
