using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
using AiDotNet.Interfaces;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Data;

public class SingleWorkerStreamingTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task SingleWorkerObservesCancellationBeforeReadingTheNextSample(bool distributed)
    {
        using var stop = new CancellationTokenSource();
        var readIndices = new List<int>();
        var inner = new StreamingDataLoader<float, int, int>(5, (index, _) =>
        {
            readIndices.Add(index);
            if (index == 1)
                stop.Cancel();
            return Task.FromResult((index, index));
        }, batchSize: 5, prefetchCount: 1, numWorkers: 1);
        var loader = SelectLoader(inner, distributed);
        await loader.LoadAsync();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
        {
            await foreach (var _ in loader.GetBatchesAsync(shuffle: false, cancellationToken: stop.Token)) { }
        });
        Assert.Equal(new[] { 0, 1 }, readIndices);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task SingleWorkerIsolatesEachReadersExecutionContext(bool distributed)
    {
        var sampleContext = new AsyncLocal<int>();
        var inner = new StreamingDataLoader<float, int, int>(3, (index, _) =>
        {
            int observed = sampleContext.Value;
            sampleContext.Value = index + 1;
            return Task.FromResult((index, observed));
        }, batchSize: 3, prefetchCount: 1, numWorkers: 1);
        var loader = SelectLoader(inner, distributed);

        await loader.LoadAsync();
        var contexts = new List<int>();
        await foreach (var (_, observed) in loader.GetBatchesAsync(shuffle: false))
            contexts.AddRange(observed);

        Assert.Equal(new[] { 0, 0, 0 }, contexts);
    }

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

        var loader = SelectLoader(inner, distributed);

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

        var loader = SelectLoader(inner, distributed);

        await loader.LoadAsync();
        var error = await Assert.ThrowsAsync<InvalidDataException>(async () =>
        {
            await foreach (var _ in loader.GetBatchesAsync(shuffle: false)) { }
        });

        Assert.Equal("sample 2", error.Message);
        Assert.Equal(new[] { 0, 1, 2 }, readIndices);
    }

    private static IStreamingDataLoader<float, int, int> SelectLoader(
        StreamingDataLoader<float, int, int> inner, bool distributed) =>
        distributed
            ? new DistributedStreamingDataLoader<float, int, int>(
                inner, new InMemoryCommunicationBackend<float>(0, 1, Guid.NewGuid().ToString("N")))
            : inner;
}
