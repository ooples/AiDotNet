namespace AiDotNet.Data.Loaders;

/// <summary>
/// Abstract base class providing common functionality for all data loaders.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// DataLoaderBase implements shared functionality for all data loaders including:
/// - State management (loaded/unloaded)
/// - Iteration tracking (current index, progress)
/// - Reset functionality
/// - Thread-safe operations where needed
/// </para>
/// <para>
/// Domain-specific base classes (GraphDataLoaderBase, InputOutputDataLoaderBase)
/// extend this class with specialized functionality.
/// </para>
/// <para><b>For Beginners:</b> This class handles the "boring but important" stuff
/// that all data loaders need to do: tracking where you are in the data, resetting
/// to start over, and making sure data is loaded before you try to use it.
///
/// When you create a custom data loader, you extend one of the domain-specific base
/// classes (like GraphDataLoaderBase) which in turn extends this class, so you get
/// all this functionality for free.
/// </para>
/// </remarks>
public abstract class DataLoaderBase<T> : IDataLoader<T>
{
    private int _currentIndex;
    private int _currentBatchIndex;
    private bool _isLoaded;
    private int _batchSize;

    /// <summary>
    /// Initializes a new instance of the DataLoaderBase class.
    /// </summary>
    /// <param name="batchSize">The batch size for iteration. Default is 32.</param>
    protected DataLoaderBase(int batchSize = 32)
    {
        _batchSize = batchSize;
    }

    /// <inheritdoc/>
    public abstract string Name { get; }

    /// <inheritdoc/>
    public virtual string Description => $"{Name} data loader";

    /// <inheritdoc/>
    public bool IsLoaded
    {
        get => Volatile.Read(ref _isLoaded);
        protected set => Volatile.Write(ref _isLoaded, value);
    }

    /// <inheritdoc/>
    public abstract int TotalCount { get; }

    /// <inheritdoc/>
    public int CurrentIndex
    {
        get => Volatile.Read(ref _currentIndex);
        protected set => Volatile.Write(ref _currentIndex, value);
    }

    /// <summary>
    /// Gets or sets the batch size for iteration.
    /// </summary>
    public virtual int BatchSize
    {
        get => _batchSize;
        set => _batchSize = value;
    }

    /// <inheritdoc/>
    public int BatchCount
    {
        get
        {
            int total = TotalCount;
            if (total <= 0)
            {
                return 0;
            }

            int batchSize = BatchSize;
            return (int)(((long)total + batchSize - 1) / batchSize);
        }
    }

    /// <inheritdoc/>
    public int CurrentBatchIndex
    {
        get => Volatile.Read(ref _currentBatchIndex);
        protected set => Volatile.Write(ref _currentBatchIndex, value);
    }

    /// <inheritdoc/>
    public double Progress => TotalCount > 0 ? (double)CurrentIndex / TotalCount : 0.0;

    /// <inheritdoc/>
    public virtual void Reset()
    {
        Volatile.Write(ref _currentIndex, 0);
        Volatile.Write(ref _currentBatchIndex, 0);
        OnReset();
    }

    /// <inheritdoc/>
    public async Task LoadAsync(CancellationToken cancellationToken = default)
    {
        if (IsLoaded)
        {
            return; // Idempotent - already loaded
        }

        await LoadDataCoreAsync(cancellationToken).ConfigureAwait(false);
        IsLoaded = true;
        Reset();
    }

    /// <inheritdoc/>
    public virtual void Unload()
    {
        UnloadDataCore();
        IsLoaded = false;
        Reset();
    }

    /// <summary>
    /// Core data loading implementation to be provided by derived classes.
    /// </summary>
    /// <param name="cancellationToken">Cancellation token for async operation.</param>
    /// <returns>A task that completes when loading is finished.</returns>
    /// <remarks>
    /// <para>
    /// Derived classes must implement this to perform actual data loading:
    /// - Load from files, databases, or remote sources
    /// - Parse and validate data format
    /// - Store in appropriate internal structures
    /// </para>
    /// </remarks>
    protected abstract Task LoadDataCoreAsync(CancellationToken cancellationToken);

    /// <summary>
    /// Core data unloading implementation to be provided by derived classes.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Derived classes should implement this to release resources:
    /// - Clear internal data structures
    /// - Release file handles or connections
    /// - Allow garbage collection of loaded data
    /// </para>
    /// </remarks>
    protected abstract void UnloadDataCore();

    /// <summary>
    /// Called after Reset() to allow derived classes to perform additional reset operations.
    /// </summary>
    /// <remarks>
    /// Override this to reset any domain-specific state. The base indices are already reset
    /// when this is called.
    /// </remarks>
    protected virtual void OnReset()
    {
        // Default implementation does nothing - override in derived classes if needed
    }

    /// <summary>
    /// Ensures data is loaded before operations that require it.
    /// </summary>
    /// <exception cref="InvalidOperationException">Thrown when data is not loaded.</exception>
    protected void EnsureLoaded()
    {
        if (!IsLoaded)
        {
            throw new InvalidOperationException(
                $"Data has not been loaded. Call LoadAsync() before accessing data from {Name}.");
        }
    }

    /// <summary>
    /// Advances the current index by the specified amount.
    /// </summary>
    /// <param name="count">Number of samples to advance by.</param>
    protected void AdvanceIndex(int count)
    {
        int total = TotalCount;
        int current;
        int next;
        do
        {
            current = Volatile.Read(ref _currentIndex);
            next = Math.Min(current + count, total);
        }
        while (Interlocked.CompareExchange(ref _currentIndex, next, current) != current);
    }

    /// <summary>
    /// Advances the batch index by one.
    /// </summary>
    protected void AdvanceBatchIndex()
    {
        Interlocked.Increment(ref _currentBatchIndex);
    }
}
