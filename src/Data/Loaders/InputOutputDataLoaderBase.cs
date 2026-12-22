using System.Buffers;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using AiDotNet.Data.Transforms;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Data.Loaders;

/// <summary>
/// Abstract base class for input-output data loaders providing common supervised learning functionality.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <typeparam name="TInput">The input data type (e.g., Matrix&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <typeparam name="TOutput">The output data type (e.g., Vector&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <remarks>
/// <para>
/// InputOutputDataLoaderBase provides shared implementation for all supervised learning data loaders including:
/// - Feature (X) and label (Y) data management
/// - Train/validation/test splitting
/// - Shuffling and batching capabilities
/// - Progress tracking through ICountable
/// </para>
/// <para><b>For Beginners:</b> This base class handles common input-output data operations:
/// - Storing features (X) and labels (Y) for supervised learning
/// - Splitting data into training, validation, and test sets
/// - Shuffling data to improve training
/// - Iterating through data in batches
///
/// Concrete implementations (CsvDataLoader, ImageDataLoader) extend this
/// to load specific data formats.
/// </para>
/// </remarks>
public abstract class InputOutputDataLoaderBase<T, TInput, TOutput> :
    DataLoaderBase<T>,
    IInputOutputDataLoader<T, TInput, TOutput>,
    IPreparedInputs<T>
{
    /// <summary>
    /// Numeric operations helper for type T.
    /// </summary>
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Storage for loaded feature data.
    /// </summary>
    protected TInput? LoadedFeatures;

    /// <summary>
    /// Storage for loaded label data.
    /// </summary>
    protected TOutput? LoadedLabels;

    /// <summary>
    /// Indices for current data ordering (used for shuffling).
    /// </summary>
    protected int[]? Indices;

    private int _batchSize = 32;
    private int _currentBatchStartIndex;
    private bool _isShuffled;

    /// <summary>
    /// Initializes a new instance of the InputOutputDataLoaderBase class.
    /// </summary>
    /// <param name="batchSize">The batch size for iteration. Default is 32.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This sets how many samples you get per batch when training.
    /// Larger batches are faster but use more memory.
    /// </para>
    /// </remarks>
    protected InputOutputDataLoaderBase(int batchSize = 32)
        : base(batchSize)
    {
        _batchSize = Math.Max(1, batchSize);
    }

    /// <inheritdoc/>
    public TInput Features
    {
        get
        {
            EnsureLoaded();
            return LoadedFeatures
                ?? throw new InvalidOperationException("Features have not been loaded.");
        }
    }

    /// <inheritdoc/>
    public TOutput Labels
    {
        get
        {
            EnsureLoaded();
            return LoadedLabels
                ?? throw new InvalidOperationException("Labels have not been loaded.");
        }
    }

    /// <inheritdoc/>
    /// <remarks>Null unless a loader provides it.</remarks>
    public virtual AiDotNet.Models.Inputs.TrainingRowData<T, TInput, TOutput>? RowData => null;

    /// <summary>
    /// Whether a model built from this loader prepares the inputs of <c>Predict</c> the way this loader prepared its rows.
    /// Default <c>Automatic</c>.
    /// </summary>
    /// <remarks>
    /// It has an effect for loaders that scale pixel values (their <c>Normalize</c> setting) or apply a transform you gave
    /// them. The result starts with this value, and it can be changed there, also after loading.
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// Set to <c>On</c> for a loader whose scaling cannot be repeated on new inputs.
    /// </exception>
    public NewInputTransformation TransformNewInputs
    {
        get => _transformNewInputs;
        set
        {
            InputScaling?.Require(value);
            _transformNewInputs = value;
        }
    }

    /// <summary>How <c>Automatic</c> recognises pixel values that are scaled already. The result starts with it.</summary>
    /// <exception cref="ArgumentNullException">Set to null.</exception>
    public PixelValueLimits PixelValueLimits
    {
        get => _pixelValueLimits;
        set => _pixelValueLimits = value ?? throw new ArgumentNullException(nameof(value));
    }

    private NewInputTransformation _transformNewInputs;
    private PixelValueLimits _pixelValueLimits = new();

    // For a loader that holds a part of another one.
    private InputScaling? _givenScaling;
    private LoaderTransform<T>? _givenTransform;

    /// <summary>The fixed scaling this loader builds into its features.</summary>
    internal virtual InputScaling? InputScaling => _givenScaling;

    /// <summary>The user's transform this loader's features went through.</summary>
    internal virtual LoaderTransform<T>? AppliedTransform => _givenTransform;

    /// <summary>A user's transform that still has to learn from the training rows.</summary>
    internal virtual ITransform<T[], T[]>? UnfittedTransform => null;

    /// <summary>The features before <see cref="UnfittedTransform"/>.</summary>
    internal virtual Tensor<T>? SourceFeatures => null;

    NewInputTransformation IPreparedInputs<T>.NewInputs => TransformNewInputs;

    InputScaling? IPreparedInputs<T>.Scaling => InputScaling?.With(PixelValueLimits);

    LoaderTransform<T>? IPreparedInputs<T>.EarlierTransform => null;

    ITransform<T[], T[]>? IPreparedInputs<T>.UnfittedTransform => UnfittedTransform;

    Tensor<T>? IPreparedInputs<T>.SourceFeatures => SourceFeatures;

    TrainingRowData<T, Tensor<T>, Tensor<T>>? IPreparedInputs<T>.SourceRowData
        => (object?)RowData as TrainingRowData<T, Tensor<T>, Tensor<T>>;

    LoaderTransform<T>? IPreparedInputs<T>.AppliedTransform => AppliedTransform;

    /// <summary>Tells the parts of a split what was done to their features.</summary>
    internal (IInputOutputDataLoader<T, TInput, TOutput> Train, IInputOutputDataLoader<T, TInput, TOutput> Validation,
        IInputOutputDataLoader<T, TInput, TOutput> Test) Describe(
        (IInputOutputDataLoader<T, TInput, TOutput> Train, IInputOutputDataLoader<T, TInput, TOutput> Validation,
            IInputOutputDataLoader<T, TInput, TOutput> Test) parts, LoaderTransform<T>? transform = null)
    {
        foreach (var part in new[] { parts.Train, parts.Validation, parts.Test })
        {
            if (part is not InputOutputDataLoaderBase<T, TInput, TOutput> loader) continue;
            loader._givenScaling = InputScaling;
            loader._givenTransform = transform ?? AppliedTransform;
            loader._transformNewInputs = _transformNewInputs;
            loader._pixelValueLimits = _pixelValueLimits;
        }

        return parts;
    }

    /// <inheritdoc/>
    public abstract int FeatureCount { get; }

    /// <inheritdoc/>
    public abstract int OutputDimension { get; }

    /// <inheritdoc/>
    public override int BatchSize
    {
        get => _batchSize;
        set => _batchSize = Math.Max(1, value);
    }

    /// <inheritdoc/>
    public bool HasNext => _currentBatchStartIndex < TotalCount;

    /// <inheritdoc/>
    public bool IsShuffled => _isShuffled;

    /// <inheritdoc/>
    public (TInput Features, TOutput Labels) GetNextBatch()
    {
        EnsureLoaded();

        if (!HasNext)
        {
            throw new InvalidOperationException("No more batches available. Call Reset() to start over.");
        }

        int batchStart = _currentBatchStartIndex;
        int batchEnd = Math.Min(batchStart + BatchSize, TotalCount);
        int actualBatchSize = batchEnd - batchStart;

        // Get indices for this batch (respecting shuffle order)
        var currentIndices = Indices ?? throw new InvalidOperationException("Indices have not been initialized.");
        var batchIndices = new int[actualBatchSize];
        Array.Copy(currentIndices, batchStart, batchIndices, 0, actualBatchSize);

        // Extract features and labels for this batch
        var (features, labels) = ExtractBatch(batchIndices);

        _currentBatchStartIndex = batchEnd;
        AdvanceIndex(actualBatchSize);
        AdvanceBatchIndex();

        return (features, labels);
    }

    /// <inheritdoc/>
    public bool TryGetNextBatch(out (TInput Features, TOutput Labels) batch)
    {
        if (!HasNext)
        {
            batch = default;
            return false;
        }

        batch = GetNextBatch();
        return true;
    }

    /// <inheritdoc/>
    public virtual void Shuffle(int? seed = null)
    {
        EnsureLoaded();

        var random = seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();

        // Fisher-Yates shuffle
        var shuffleIndices = Indices ?? throw new InvalidOperationException("Indices have not been initialized.");
        for (int i = shuffleIndices.Length - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (shuffleIndices[i], shuffleIndices[j]) = (shuffleIndices[j], shuffleIndices[i]);
        }

        _isShuffled = true;
    }

    /// <inheritdoc/>
    public virtual void Unshuffle()
    {
        EnsureLoaded();

        // Restore original order
        var unshuffleIndices = Indices ?? throw new InvalidOperationException("Indices have not been initialized.");
        for (int i = 0; i < unshuffleIndices.Length; i++)
        {
            unshuffleIndices[i] = i;
        }

        _isShuffled = false;
    }

    /// <inheritdoc/>
    public abstract (IInputOutputDataLoader<T, TInput, TOutput> Train,
        IInputOutputDataLoader<T, TInput, TOutput> Validation,
        IInputOutputDataLoader<T, TInput, TOutput> Test) Split(
        double trainRatio = 0.7,
        double validationRatio = 0.15,
        int? seed = null);

    /// <inheritdoc/>
    protected override void OnReset()
    {
        _currentBatchStartIndex = 0;
    }

    /// <summary>
    /// Initializes indices array after data is loaded.
    /// </summary>
    /// <param name="count">The number of samples in the dataset.</param>
    protected void InitializeIndices(int count)
    {
        Indices = new int[count];
        for (int i = 0; i < count; i++)
        {
            Indices[i] = i;
        }
    }

    /// <summary>
    /// Extracts a batch of features and labels at the specified indices.
    /// </summary>
    /// <param name="indices">The indices of samples to extract.</param>
    /// <returns>A tuple containing the features and labels for the batch.</returns>
    /// <remarks>
    /// Derived classes must implement this to extract data based on their specific
    /// TInput and TOutput types.
    /// </remarks>
    protected abstract (TInput Features, TOutput Labels) ExtractBatch(int[] indices);

    /// <summary>
    /// Validates split ratios.
    /// </summary>
    /// <param name="trainRatio">Training ratio.</param>
    /// <param name="validationRatio">Validation ratio.</param>
    /// <exception cref="ArgumentException">Thrown when ratios are invalid.</exception>
    protected static void ValidateSplitRatios(double trainRatio, double validationRatio)
    {
        if (trainRatio <= 0 || trainRatio >= 1)
        {
            throw new ArgumentException("Train ratio must be between 0 and 1 (exclusive).", nameof(trainRatio));
        }

        if (validationRatio < 0 || validationRatio >= 1)
        {
            throw new ArgumentException("Validation ratio must be between 0 and 1 (exclusive).", nameof(validationRatio));
        }

        if (trainRatio + validationRatio >= 1)
        {
            throw new ArgumentException("Train ratio + validation ratio must be less than 1.");
        }
    }

    /// <summary>
    /// Computes split sizes from ratios and total count.
    /// </summary>
    /// <param name="totalCount">Total number of samples.</param>
    /// <param name="trainRatio">Training ratio.</param>
    /// <param name="validationRatio">Validation ratio.</param>
    /// <returns>A tuple containing train, validation, and test sizes.</returns>
    protected static (int TrainSize, int ValidationSize, int TestSize) ComputeSplitSizes(
        int totalCount,
        double trainRatio,
        double validationRatio)
    {
        int trainSize = (int)(totalCount * trainRatio);
        int validationSize = (int)(totalCount * validationRatio);
        int testSize = totalCount - trainSize - validationSize;

        return (trainSize, validationSize, testSize);
    }

    #region PyTorch-Style Batch Iteration

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// This implementation uses yield return for lazy evaluation, matching PyTorch's DataLoader behavior.
    /// The method creates a fresh shuffled index array for each call, ensuring reproducible results
    /// when a seed is provided.
    /// </para>
    /// <para>
    /// <b>Performance Notes:</b>
    /// - Uses Fisher-Yates shuffle (O(n) time, O(1) extra space for in-place shuffle)
    /// - Batch extraction is O(batchSize) per batch
    /// - Memory overhead is minimal: only the shuffled indices array is allocated upfront
    /// </para>
    /// </remarks>
    public virtual IEnumerable<(TInput Features, TOutput Labels)> GetBatches(
        int? batchSize = null,
        bool shuffle = true,
        bool dropLast = false,
        int? seed = null)
    {
        EnsureLoaded();

        int effectiveBatchSize = batchSize ?? BatchSize;
        if (effectiveBatchSize < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(batchSize), "Batch size must be at least 1.");
        }

        int totalSamples = TotalCount;
        if (totalSamples == 0)
        {
            yield break;
        }

        // Calculate number of batches
        int numCompleteBatches = totalSamples / effectiveBatchSize;
        int remainingSamples = totalSamples % effectiveBatchSize;
        int numBatches = dropLast || remainingSamples == 0
            ? numCompleteBatches
            : numCompleteBatches + 1;

        if (!shuffle)
        {
            // Unshuffled: avoid allocating a full totalSamples index array.
            for (int batchIdx = 0; batchIdx < numBatches; batchIdx++)
            {
                int startIdx = batchIdx * effectiveBatchSize;
                int currentBatchSize = batchIdx < numCompleteBatches
                    ? effectiveBatchSize
                    : remainingSamples;

                int[] batchIndices = new int[currentBatchSize];
                for (int i = 0; i < currentBatchSize; i++)
                {
                    batchIndices[i] = startIdx + i;
                }

                yield return ExtractBatch(batchIndices);
            }

            yield break;
        }

        // Rent a temporary index buffer from ArrayPool (never escapes this iterator)
        int[] iterationIndices = ArrayPool<int>.Shared.Rent(totalSamples);
        try
        {
            for (int i = 0; i < totalSamples; i++)
            {
                iterationIndices[i] = i;
            }

            var random = seed.HasValue
                ? RandomHelper.CreateSeededRandom(seed.Value)
                : RandomHelper.CreateSecureRandom();

            for (int i = totalSamples - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (iterationIndices[i], iterationIndices[j]) = (iterationIndices[j], iterationIndices[i]);
            }

            // Yield batches using lazy evaluation
            for (int batchIdx = 0; batchIdx < numBatches; batchIdx++)
            {
                int startIdx = batchIdx * effectiveBatchSize;
                int currentBatchSize = batchIdx < numCompleteBatches
                    ? effectiveBatchSize
                    : remainingSamples;

                // Extract batch indices
                int[] batchIndices = new int[currentBatchSize];
                Array.Copy(iterationIndices, startIdx, batchIndices, 0, currentBatchSize);

                // Extract and yield batch data
                yield return ExtractBatch(batchIndices);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(iterationIndices);
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// This implementation uses a bounded Channel for prefetching, similar to PyTorch's prefetch_factor.
    /// A background task prepares batches ahead of consumption, hiding data preparation latency.
    /// </para>
    /// <para>
    /// <b>Implementation Details:</b>
    /// - Uses System.Threading.Channels for thread-safe producer-consumer pattern
    /// - Bounded channel capacity = prefetchCount to limit memory usage
    /// - Producer runs in background task, consumer yields via async enumerable
    /// - Proper cancellation support via CancellationToken
    /// </para>
    /// <para>
    /// <b>Performance Considerations:</b>
    /// - Optimal prefetchCount depends on batch preparation time vs consumption time
    /// - Too low: consumer waits for producer (underutilization)
    /// - Too high: excessive memory usage
    /// - Default of 2 is a good balance for most scenarios
    /// </para>
    /// </remarks>
    public virtual async IAsyncEnumerable<(TInput Features, TOutput Labels)> GetBatchesAsync(
        int? batchSize = null,
        bool shuffle = true,
        bool dropLast = false,
        int? seed = null,
        int prefetchCount = 2,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        EnsureLoaded();

        if (prefetchCount < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(prefetchCount), "Prefetch count must be at least 1.");
        }

        int effectiveBatchSize = batchSize ?? BatchSize;
        if (effectiveBatchSize < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(batchSize), "Batch size must be at least 1.");
        }

        int totalSamples = TotalCount;
        if (totalSamples == 0)
        {
            yield break;
        }

        // Create bounded channel for prefetching
        var channel = Channel.CreateBounded<(TInput Features, TOutput Labels)>(
            new BoundedChannelOptions(prefetchCount)
            {
                FullMode = BoundedChannelFullMode.Wait,
                SingleReader = true,
                SingleWriter = true
            });

        // Start producer task
        var producerTask = Task.Run(async () =>
        {
            int[]? iterationIndices = null;
            try
            {
                if (shuffle)
                {
                    iterationIndices = ArrayPool<int>.Shared.Rent(totalSamples);
                    for (int i = 0; i < totalSamples; i++)
                    {
                        iterationIndices[i] = i;
                    }

                    var random = seed.HasValue
                        ? RandomHelper.CreateSeededRandom(seed.Value)
                        : RandomHelper.CreateSecureRandom();

                    for (int i = totalSamples - 1; i > 0; i--)
                    {
                        int j = random.Next(i + 1);
                        (iterationIndices[i], iterationIndices[j]) = (iterationIndices[j], iterationIndices[i]);
                    }
                }

                // Calculate batch counts
                int numCompleteBatches = totalSamples / effectiveBatchSize;
                int remainingSamples = totalSamples % effectiveBatchSize;
                int numBatches = dropLast || remainingSamples == 0
                    ? numCompleteBatches
                    : numCompleteBatches + 1;

                // Produce batches
                for (int batchIdx = 0; batchIdx < numBatches; batchIdx++)
                {
                    cancellationToken.ThrowIfCancellationRequested();

                    int startIdx = batchIdx * effectiveBatchSize;
                    int currentBatchSize = batchIdx < numCompleteBatches
                        ? effectiveBatchSize
                        : remainingSamples;

                    int[] batchIndices = new int[currentBatchSize];
                    if (iterationIndices is not null)
                    {
                        Array.Copy(iterationIndices, startIdx, batchIndices, 0, currentBatchSize);
                    }
                    else
                    {
                        for (int i = 0; i < currentBatchSize; i++)
                        {
                            batchIndices[i] = startIdx + i;
                        }
                    }

                    var batch = ExtractBatch(batchIndices);
                    await channel.Writer.WriteAsync(batch, cancellationToken).ConfigureAwait(false);
                }
            }
            finally
            {
                if (iterationIndices is not null)
                {
                    ArrayPool<int>.Shared.Return(iterationIndices);
                }
                channel.Writer.Complete();
            }
        }, cancellationToken);

        // Consume batches (net471 compatible - no ReadAllAsync)
        while (await channel.Reader.WaitToReadAsync(cancellationToken).ConfigureAwait(false))
        {
            while (channel.Reader.TryRead(out var batch))
            {
                yield return batch;
            }
        }

        // Ensure producer task completed without errors
        await producerTask.ConfigureAwait(false);
    }

    #endregion
}
