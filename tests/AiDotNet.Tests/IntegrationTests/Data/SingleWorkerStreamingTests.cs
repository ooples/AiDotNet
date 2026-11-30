using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
using AiDotNet.Interfaces;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Data;

public class SingleWorkerStreamingTests
{
    [Theory]
    [InlineData(false, 1)]
    [InlineData(true, 1)]
    [InlineData(false, 2)]
    [InlineData(true, 2)]
    public async Task AsyncReadsPreserveSampleOrderAndTheTrailingBatch(bool distributed, int workers)
    {
        var inner = new StreamingDataLoader<float, int, int>(5, async (index, _) =>
        {
            await Task.Yield();
            return (index, index + 10);
        }, batchSize: 2, prefetchCount: 1, numWorkers: workers);

        IStreamingDataLoader<float, int, int> loader = distributed
            ? new DistributedStreamingDataLoader<float, int, int>(inner, new InMemoryCommunicationBackend<float>(0, 1, Guid.NewGuid().ToString("N")))
            : inner;

        await loader.LoadAsync();
        var inputs = new List<int>();
        var outputs = new List<int>();
        var sizes = new List<int>();
        await foreach (var (batchInputs, batchOutputs) in loader.GetBatchesAsync(shuffle: false))
        {
            inputs.AddRange(batchInputs);
            outputs.AddRange(batchOutputs);
            sizes.Add(batchInputs.Length);
        }

        Assert.Equal(new[] { 0, 1, 2, 3, 4 }, inputs);
        Assert.Equal(new[] { 10, 11, 12, 13, 14 }, outputs);
        Assert.Equal(new[] { 2, 2, 1 }, sizes);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task SingleWorkerStopsReadingTheBatchAtTheFirstFault(bool distributed)
    {
        var readIndices = new List<int>();
        var inner = new StreamingDataLoader<float, int, int>(6, async (index, _) =>
        {
            await Task.Yield();
            readIndices.Add(index);
            if (index == 2)
                throw new InvalidDataException("sample 2");
            return (index, index);
        }, batchSize: 6, prefetchCount: 1, numWorkers: 1);

        IStreamingDataLoader<float, int, int> loader = distributed
            ? new DistributedStreamingDataLoader<float, int, int>(inner, new InMemoryCommunicationBackend<float>(0, 1, Guid.NewGuid().ToString("N")))
            : inner;

        await loader.LoadAsync();
        var error = await Assert.ThrowsAsync<InvalidDataException>(async () =>
        {
            await foreach (var _ in loader.GetBatchesAsync(shuffle: false)) { }
        });

        Assert.Equal("sample 2", error.Message);
        Assert.Equal(new[] { 0, 1, 2 }, readIndices);
    }
}
