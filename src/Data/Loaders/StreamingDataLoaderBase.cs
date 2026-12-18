using System.Buffers;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Data.Loaders;

/// <summary>
/// Abstract base class for streaming data loaders that process data on-demand.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <typeparam name="TInput">The input data type for each sample.</typeparam>
/// <typeparam name="TOutput">The output/label data type for each sample.</typeparam>
/// <remarks>
/// <para>
/// StreamingDataLoaderBase provides the foundation for data loaders that read data on-demand
/// rather than loading everything into memory. This is essential for:
/// - Large datasets that don't fit in RAM
/// - Real-time data streams
/// - Memory-efficient training pipelines
/// </para>
/// <para><b>For Beginners:</b> When working with huge datasets (millions of images,
/// terabytes of text), you can't load everything into memory at once. This base class
/// handles the complexity of streaming data efficiently while you focus on implementing
/// the actual data reading logic.
/// </para>
/// </remarks>
public abstract class StreamingDataLoaderBase<T, TInput, TOutput> :
    DataLoaderBase<T>,
    IStreamingDataLoader<T, TInput, TOutput>
{
    private readonly int _prefetchCount;
    private readonly int _numWorkers;

    /// <summary>
    /// Initializes a new instance of the StreamingDataLoaderBase class.
    /// </summary>
    /// <param name="batchSize">Number of samples per batch.</param>
    /// <param name="prefetchCount">Number of batches to prefetch for improved throughput. Default is 2.</param>
    /// <param name="numWorkers">Number of parallel workers for sample loading. Default is 4.</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when batchSize is not positive.</exception>
    protected StreamingDataLoaderBase(int batchSize, int prefetchCount = 2, int numWorkers = 4)
        : base(batchSize > 0 ? batchSize : throw new ArgumentOutOfRangeException(nameof(batchSize), "Batch size must be positive."))
    {
        _prefetchCount = Math.Max(1, prefetchCount);
        _numWorkers = Math.Max(1, numWorkers);
    }

    /// <inheritdoc/>
    public abstract int SampleCount { get; }

    /// <inheritdoc/>
    public override int TotalCount => SampleCount;

    /// <inheritdoc/>
    public int PrefetchCount => _prefetchCount;

    /// <inheritdoc/>
    public int NumWorkers => _numWorkers;

    /// <summary>
    /// Indicates whether <see cref="DistributedStreamingDataLoader{T, TInput, TOutput}"/> can slice sample indices
    /// directly via <see cref="ReadSampleAsync"/> without materializing peer ranks' samples.
    /// </summary>
    internal virtual bool CanUseDirectDistributedSlicing => true;

    /// <summary>
    /// Reads a single sample by index.
    /// </summary>
    /// <param name="index">The index of the sample to read.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>A tuple containing the input and output for the sample.</returns>
    /// <remarks>
    /// Derived classes must implement this to read a single sample from the data source.
    /// This method is called by the batching infrastructure to build batches.
    /// </remarks>
    protected abstract Task<(TInput Input, TOutput Output)> ReadSampleAsync(
        int index,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Aggregates multiple samples into a batch.
    /// </summary>
    /// <param name="samples">The individual samples to aggregate.</param>
    /// <returns>A tuple of arrays containing the batched inputs and outputs.</returns>
    /// <remarks>
    /// Override this method if you need custom batching logic (e.g., padding sequences
    /// to the same length, or stacking tensors along a new dimension).
    /// </remarks>
    protected virtual (TInput[] Inputs, TOutput[] Outputs) AggregateSamples(
        IList<(TInput Input, TOutput Output)> samples)
    {
        var inputs = new TInput[samples.Count];
        var outputs = new TOutput[samples.Count];

        for (int i = 0; i < samples.Count; i++)
        {
            inputs[i] = samples[i].Input;
            outputs[i] = samples[i].Output;
        }

        return (inputs, outputs);
    }

    /// <inheritdoc/>
    public virtual IEnumerable<(TInput[] Inputs, TOutput[] Outputs)> GetBatches(
        bool shuffle = true,
        bool dropLast = false,
        int? seed = null)
    {
        EnsureLoaded();

        int sampleCount = SampleCount;
        int[]? indices = shuffle ? RentShuffledIndices(sampleCount, seed) : null;
        try
        {
            int numBatches = dropLast
                ? sampleCount / BatchSize
                : (sampleCount + BatchSize - 1) / BatchSize;

            for (int b = 0; b < numBatches; b++)
            {
                int startIdx = b * BatchSize;
                int endIdx = Math.Min(startIdx + BatchSize, sampleCount);
                int count = endIdx - startIdx;

                if (dropLast && count < BatchSize)
                {
                    continue;
                }

                // Read samples for this batch directly into an array (implements IList<T>)
                var samples = new (TInput Input, TOutput Output)[count];
                for (int i = 0; i < count; i++)
                {
                    int sampleIndex = indices is null ? startIdx + i : indices[startIdx + i];
                    samples[i] = ReadSampleAsync(sampleIndex, CancellationToken.None)
                        .GetAwaiter().GetResult();
                }

                yield return AggregateSamples(samples);
            }
        }
        finally
        {
            if (indices is not null)
            {
                ArrayPool<int>.Shared.Return(indices);
            }
        }
    }

    /// <inheritdoc/>
    public virtual async IAsyncEnumerable<(TInput[] Inputs, TOutput[] Outputs)> GetBatchesAsync(
        bool shuffle = true,
        bool dropLast = false,
        int? seed = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        EnsureLoaded();

        int sampleCount = SampleCount;
        int numBatches = dropLast
            ? sampleCount / BatchSize
            : (sampleCount + BatchSize - 1) / BatchSize;

        // Create bounded channel for prefetching
        var channel = Channel.CreateBounded<(TInput[] Inputs, TOutput[] Outputs)>(
            new BoundedChannelOptions(_prefetchCount)
            {
                FullMode = BoundedChannelFullMode.Wait,
                SingleReader = true,
                SingleWriter = true
            });

        using var producerCancellation = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var producerToken = producerCancellation.Token;

        // Start producer task with bounded parallelism
        var producerTask = Task.Run(async () =>
        {
            // Rented inside the try: if renting or shuffling throws, the finally still completes the
            // channel, so the consumer stops waiting and observes the failure through producerTask.
            int[]? indices = null;
            try
            {
                if (shuffle)
                {
                    indices = RentShuffledIndices(sampleCount, seed);
                }

                for (int b = 0; b < numBatches; b++)
                {
                    producerToken.ThrowIfCancellationRequested();

                    int startIdx = b * BatchSize;
                    int endIdx = Math.Min(startIdx + BatchSize, sampleCount);

                    if (dropLast && endIdx - startIdx < BatchSize)
                    {
                        continue;
                    }

                    var samples = await ReadBatchSamplesAsync(
                        indices, startIdx, endIdx - startIdx, producerToken).ConfigureAwait(false);

                    var batch = AggregateSamples(samples);
                    await channel.Writer.WriteAsync(batch, producerToken).ConfigureAwait(false);
                }
            }
            finally
            {
                if (indices is not null)
                {
                    ArrayPool<int>.Shared.Return(indices);
                }
                channel.Writer.Complete();
            }
        }, producerToken);

        bool completedIteration = false;
        try
        {
            // Consume batches from channel
            while (await channel.Reader.WaitToReadAsync(cancellationToken).ConfigureAwait(false))
            {
                while (channel.Reader.TryRead(out var batch))
                {
                    yield return batch;
                }
            }

            completedIteration = true;
            await producerTask.ConfigureAwait(false);
        }
        finally
        {
            if (!completedIteration)
            {
                producerCancellation.Cancel();
                try
                {
                    await producerTask.ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (producerToken.IsCancellationRequested)
                {
                }
            }
        }
    }

    /// <summary>
    /// Gets indices for iteration, optionally shuffled.
    /// </summary>
    /// <param name="shuffle">Whether to shuffle the indices.</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    /// <returns>An array of indices in the desired order.</returns>
    protected int[] GetShuffledIndices(bool shuffle, int? seed)
    {
        var indices = new int[SampleCount];
        for (int i = 0; i < SampleCount; i++)
        {
            indices[i] = i;
        }

        if (shuffle)
        {
            var random = seed.HasValue
                ? RandomHelper.CreateSeededRandom(seed.Value)
                : RandomHelper.CreateSecureRandom();

            // Fisher-Yates shuffle
            for (int i = indices.Length - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }
        }

        return indices;
    }

    /// <inheritdoc/>
    protected override Task LoadDataCoreAsync(CancellationToken cancellationToken)
    {
        // For streaming loaders, "loading" typically just validates the source
        // and prepares metadata. Actual data reading happens during iteration.
        return Task.CompletedTask;
    }

    /// <inheritdoc/>
    protected override void UnloadDataCore()
    {
        // For streaming loaders, unloading typically just releases any cached
        // resources. Override if specific cleanup is needed.
    }

    /// <summary>
    /// Internal zero-redundant-I/O distributed slice iterator used by <see cref="DistributedStreamingDataLoader{T, TInput, TOutput}"/>
    /// when <see cref="GetBatches"/> is not overridden by a derived class.
    /// </summary>
    internal IEnumerable<(TInput[] Inputs, TOutput[] Outputs, int GlobalBatchSamples)> GetDistributedSliceBatchesCore(
        int rank,
        int[] rankBatchSizes,
        int globalBatchSize,
        long skipSamplesAtStart,
        bool shuffle,
        bool dropLast,
        int? seed)
    {
        EnsureLoaded();
        int sampleCount = SampleCount;
        int[]? indices = shuffle ? RentShuffledIndices(sampleCount, seed) : null;
        try
        {
            long cursor = Math.Max(0L, skipSamplesAtStart);

            while (cursor < sampleCount)
            {
                int startIdx = (int)cursor;
                int endIdx = Math.Min(sampleCount, startIdx + globalBatchSize);
                int globalCount = endIdx - startIdx;
                cursor = endIdx;

                if (dropLast && globalCount < globalBatchSize)
                {
                    yield break;
                }

                DistributedStreamingDataLoader<T, TInput, TOutput>.ComputeRankSlice(
                    globalCount,
                    rankBatchSizes,
                    globalBatchSize,
                    rank,
                    out int rankOffset,
                    out int rankCount);

                if (rankCount <= 0)
                {
                    yield return (Array.Empty<TInput>(), Array.Empty<TOutput>(), globalCount);
                    continue;
                }

                var samples = new (TInput Input, TOutput Output)[rankCount];
                int sliceStart = startIdx + rankOffset;
                for (int i = 0; i < rankCount; i++)
                {
                    int sampleIndex = indices is null ? sliceStart + i : indices[sliceStart + i];
                    samples[i] = ReadSampleAsync(sampleIndex, CancellationToken.None).GetAwaiter().GetResult();
                }

                var aggregated = AggregateSamples(samples);
                yield return (aggregated.Inputs, aggregated.Outputs, globalCount);
            }
        }
        finally
        {
            if (indices is not null)
            {
                ArrayPool<int>.Shared.Return(indices);
            }
        }
    }

    /// <summary>
    /// Internal zero-redundant-I/O async distributed slice iterator with bounded prefetching used by
    /// <see cref="DistributedStreamingDataLoader{T, TInput, TOutput}"/> when <see cref="GetBatchesAsync"/> is not
    /// overridden by a derived class.
    /// </summary>
    internal async IAsyncEnumerable<(TInput[] Inputs, TOutput[] Outputs, int GlobalBatchSamples)> GetDistributedSliceBatchesAsyncCore(
        int rank,
        int[] rankBatchSizes,
        int globalBatchSize,
        long skipSamplesAtStart,
        bool shuffle,
        bool dropLast,
        int? seed,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        EnsureLoaded();
        int sampleCount = SampleCount;
        long initialCursor = Math.Max(0L, skipSamplesAtStart);

        var channel = Channel.CreateBounded<(TInput[] Inputs, TOutput[] Outputs, int GlobalBatchSamples)>(
            new BoundedChannelOptions(_prefetchCount)
            {
                FullMode = BoundedChannelFullMode.Wait,
                SingleReader = true,
                SingleWriter = true,
            });

        using var producerCancellation = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var producerToken = producerCancellation.Token;

        var producerTask = Task.Run(async () =>
        {
            // Rented inside the try: if renting or shuffling throws, the finally still completes the
            // channel, so the consumer stops waiting and observes the failure through producerTask.
            int[]? indices = null;
            try
            {
                if (shuffle)
                {
                    indices = RentShuffledIndices(sampleCount, seed);
                }

                long cursor = initialCursor;
                while (cursor < sampleCount)
                {
                    producerToken.ThrowIfCancellationRequested();

                    int startIdx = (int)cursor;
                    int endIdx = Math.Min(sampleCount, startIdx + globalBatchSize);
                    int globalCount = endIdx - startIdx;
                    cursor = endIdx;

                    if (dropLast && globalCount < globalBatchSize)
                    {
                        break;
                    }

                    DistributedStreamingDataLoader<T, TInput, TOutput>.ComputeRankSlice(
                        globalCount,
                        rankBatchSizes,
                        globalBatchSize,
                        rank,
                        out int rankOffset,
                        out int rankCount);

                    if (rankCount <= 0)
                    {
                        await channel.Writer.WriteAsync(
                            (Array.Empty<TInput>(), Array.Empty<TOutput>(), globalCount),
                            producerToken).ConfigureAwait(false);
                        continue;
                    }

                    var samples = await ReadBatchSamplesAsync(
                        indices, startIdx + rankOffset, rankCount, producerToken).ConfigureAwait(false);

                    var batch = AggregateSamples(samples);
                    await channel.Writer.WriteAsync(
                        (batch.Inputs, batch.Outputs, globalCount),
                        producerToken).ConfigureAwait(false);
                }
            }
            finally
            {
                if (indices is not null)
                {
                    ArrayPool<int>.Shared.Return(indices);
                }
                channel.Writer.Complete();
            }
        }, producerToken);

        bool completedIteration = false;
        try
        {
            while (await channel.Reader.WaitToReadAsync(cancellationToken).ConfigureAwait(false))
            {
                while (channel.Reader.TryRead(out var item))
                {
                    yield return item;
                }
            }

            completedIteration = true;
            await producerTask.ConfigureAwait(false);
        }
        finally
        {
            if (!completedIteration)
            {
                producerCancellation.Cancel();
                try
                {
                    await producerTask.ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (producerToken.IsCancellationRequested)
                {
                }
            }
        }
    }

    private static int[] RentShuffledIndices(int count, int? seed)
    {
        int[] indices = ArrayPool<int>.Shared.Rent(count);
        for (int i = 0; i < count; i++)
        {
            indices[i] = i;
        }

        var random = seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();

        for (int i = count - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (indices[i], indices[j]) = (indices[j], indices[i]);
        }

        return indices;
    }

    private async ValueTask<(TInput Input, TOutput Output)[]> ReadBatchSamplesAsync(
        int[]? indices, int start, int count, CancellationToken cancellationToken)
    {
        var samples = new (TInput Input, TOutput Output)[count];
        if (_numWorkers <= 1 || count <= 1)
        {
            // The channel producer is already a background worker. With one reader it can perform
            // each read itself, while the consumer keeps processing the previous prefetched batch.
            for (int i = 0; i < count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int sampleIndex = indices is null ? start + i : indices[start + i];
                samples[i] = await ReadSingleWorkerSampleAsync(sampleIndex, cancellationToken).ConfigureAwait(false);
            }
        }
        else
        {
            await ReadBatchInParallelAsync(indices, start, samples, cancellationToken).ConfigureAwait(false);
        }

        return samples;
    }

    // Keep each user reader's ExecutionContext local to that sample. In particular, an AsyncLocal
    // assignment before a reader returns a completed task must not leak into the next sample.
    private async ValueTask<(TInput Input, TOutput Output)> ReadSingleWorkerSampleAsync(
        int index, CancellationToken cancellationToken) =>
        await ReadSampleAsync(index, cancellationToken).ConfigureAwait(false);

    private async Task ReadBatchInParallelAsync(
        int[]? indices, int start, (TInput Input, TOutput Output)[] samples,
        CancellationToken cancellationToken)
    {
        int count = samples.Length;
        int workerCount = Math.Min(_numWorkers, count);
        int nextIndex = -1;
        var workers = new Task[workerCount];

        try
        {
            for (int w = 0; w < workerCount; w++)
            {
                workers[w] = Task.Run(async () =>
                {
                    while (true)
                    {
                        int localIndex = Interlocked.Increment(ref nextIndex);
                        if (localIndex >= count)
                        {
                            return;
                        }

                        cancellationToken.ThrowIfCancellationRequested();
                        int sampleIndex = indices is null ? start + localIndex : indices[start + localIndex];
                        samples[localIndex] = await ReadSingleWorkerSampleAsync(sampleIndex, cancellationToken).ConfigureAwait(false);
                    }
                }, cancellationToken);
            }

            await Task.WhenAll(workers).ConfigureAwait(false);
        }
        catch
        {
            await DrainLaunchedTasksAsync(workers).ConfigureAwait(false);
            throw;
        }
    }

    private static async Task DrainLaunchedTasksAsync(Task[] launchedTasks)
    {
        for (int i = 0; i < launchedTasks.Length; i++)
        {
            Task? task = launchedTasks[i];
            if (task is null)
            {
                continue;
            }

            try
            {
                await task.ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                // Suppress secondary task exceptions while unwinding primary cancellation/fault.
            }
        }
    }
}
