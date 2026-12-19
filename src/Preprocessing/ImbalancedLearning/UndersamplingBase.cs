using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Preprocessing.ImbalancedLearning;

/// <summary>
/// Base class for undersampling strategies that reduce majority class samples.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Undersampling strategies reduce the number of majority class samples to achieve
/// a more balanced dataset. Unlike oversampling, no synthetic samples are created.
/// </para>
/// <para>
/// <b>For Beginners:</b> If you have 1000 "normal" samples and 50 "fraud" samples,
/// undersampling might reduce the "normal" samples to 50-100 to balance the classes.
///
/// Advantages of undersampling:
/// - Reduces training time (fewer samples)
/// - Simpler than synthetic generation
/// - Works well with large datasets
///
/// Disadvantages:
/// - Loses potentially useful information
/// - Can underfit if too aggressive
/// - Not suitable for small datasets
///
/// Different undersampling strategies choose which samples to remove:
/// - Random: Remove majority samples randomly
/// - Tomek Links: Remove majority samples that form Tomek links with minority
/// - ENN: Remove samples misclassified by nearest neighbors
/// - NearMiss: Keep majority samples closest to minority samples
/// </para>
/// </remarks>
public abstract class UndersamplingBase<T> : IResamplingStrategy<T>
{
    /// <summary>
    /// Numeric operations helper for generic math.
    /// </summary>
    protected readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Random number generator.
    /// </summary>
    protected readonly Random Random;

    /// <summary>
    /// The target ratio of minority to majority class samples.
    /// </summary>
    protected readonly double SamplingStrategy;

    /// <summary>
    /// Statistics about the last resampling operation.
    /// </summary>
    protected ResamplingStatistics<T>? LastStatistics;

    /// <summary>
    /// Gets the name of this undersampling strategy.
    /// </summary>
    public abstract string Name { get; }

    /// <summary>
    /// Initializes a new instance of the UndersamplingBase class.
    /// </summary>
    /// <param name="samplingStrategy">Target ratio of minority to majority (1.0 for balanced).</param>
    /// <param name="seed">Random seed for reproducibility.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// - samplingStrategy = 1.0: Reduce majority to same size as minority
    /// - samplingStrategy = 0.5: Reduce majority to 2x size of minority
    /// - Lower values = more aggressive undersampling
    /// </para>
    /// </remarks>
    protected UndersamplingBase(double samplingStrategy = 1.0, int? seed = null)
    {
        if (samplingStrategy <= 0 || samplingStrategy > 1.0)
        {
            throw new ArgumentOutOfRangeException(nameof(samplingStrategy),
                "Sampling strategy must be between 0 (exclusive) and 1 (inclusive).");
        }

        SamplingStrategy = samplingStrategy;
        Random = seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    /// <summary>
    /// Resamples the dataset by removing majority samples.
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="y">The class labels.</param>
    /// <returns>The resampled features and labels.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method:
    /// 1. Identifies the majority and minority classes
    /// 2. Calculates how many majority samples to keep
    /// 3. Selects which majority samples to keep (strategy-specific)
    /// 4. Returns the reduced dataset
    /// </para>
    /// </remarks>
    public virtual (Matrix<T> resampledX, Vector<T> resampledY) Resample(Matrix<T> x, Vector<T> y)
    {
        // Analyze class distribution. imbalanced-learn's sampling_strategy="auto" ("not minority"): every class
        // except the minority class is undersampled, every class stays in the output, and balanced input is
        // returned unchanged (each class already has the target count) instead of failing.
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (y is null) throw new ArgumentNullException(nameof(y));
        if (x.Rows != y.Length)
        {
            throw new ArgumentException($"The features have {x.Rows} rows but there are {y.Length} labels.", nameof(y));
        }

        var classCounts = GetClassCounts(y);

        // Initialize statistics
        LastStatistics = new ResamplingStatistics<T>
        {
            TotalOriginalSamples = x.Rows
        };

        foreach (var kvp in classCounts)
        {
            LastStatistics.OriginalClassCounts[kvp.Key] = kvp.Value;
        }

        if (classCounts.Count == 0)
        {
            LastStatistics.TotalResampledSamples = 0;
            return (x, y);
        }

        T minorityClass = ResamplingTensorOps.MinorityClass(classCounts);
        int minorityCount = classCounts[minorityClass];

        // Calculate target count of every non-minority class
        // imbalanced-learn (float sampling_strategy): int(n_minority / sampling_strategy), truncated
        int targetMajorityCount = (int)(minorityCount / SamplingStrategy);

        var minorityIndices = GetClassIndices(y, minorityClass);
        var indicesToKeep = new List<int>(minorityIndices);
        LastStatistics.SamplesAddedPerClass[minorityClass] = 0;
        LastStatistics.SamplesRemovedPerClass[minorityClass] = 0;
        LastStatistics.ResampledClassCounts[minorityClass] = minorityIndices.Count;

        foreach (var kvp in classCounts)
        {
            if (EqualityComparer<T>.Default.Equals(kvp.Key, minorityClass))
            {
                continue;
            }

            var classIndices = GetClassIndices(y, kvp.Key);

            // Select this class's samples to keep
            List<int> classIndicesToKeep = classIndices.Count > targetMajorityCount
                ? SelectSamplesToKeep(x, y, classIndices, minorityIndices, targetMajorityCount)
                : classIndices;

            indicesToKeep.AddRange(classIndicesToKeep);
            LastStatistics.SamplesAddedPerClass[kvp.Key] = 0;
            LastStatistics.SamplesRemovedPerClass[kvp.Key] = classIndices.Count - classIndicesToKeep.Count;
            LastStatistics.ResampledClassCounts[kvp.Key] = classIndicesToKeep.Count;
        }

        indicesToKeep.Sort();

        // Build result matrices
        var (resampledX, resampledY) = KeepSelectedRows(x, y, indicesToKeep);
        LastStatistics.TotalResampledSamples = resampledX.Rows;

        return (resampledX, resampledY);
    }

    /// <summary>
    /// Selects which majority samples to keep.
    /// </summary>
    /// <param name="x">The full feature matrix.</param>
    /// <param name="y">The class labels.</param>
    /// <param name="majorityIndices">Indices of majority class samples.</param>
    /// <param name="minorityIndices">Indices of minority class samples.</param>
    /// <param name="targetCount">Number of majority samples to keep.</param>
    /// <returns>Indices of majority samples to keep.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Each undersampling strategy implements this differently:
    /// - Random: Pick randomly
    /// - NearMiss: Pick samples closest to minority
    /// - Tomek/ENN: Remove specific "problematic" samples
    /// </para>
    /// </remarks>
    protected abstract List<int> SelectSamplesToKeep(
        Matrix<T> x,
        Vector<T> y,
        List<int> majorityIndices,
        List<int> minorityIndices,
        int targetCount);

    /// <summary>
    /// Gets the count of samples per class.
    /// </summary>
    protected NumericDictionary<T, int> GetClassCounts(Vector<T> y)
    {
        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var counts = new NumericDictionary<T, int>();
            var span = y.AsSpan();
            for (int i = 0; i < span.Length; i++)
            {
                T label = span[i];
                counts[label] = counts.TryGetValue(label, out int c) ? c + 1 : 1;
            }
            return counts;
        }
        return ResamplingTensorOps.ClassCounts(y);
    }

    /// <summary>
    /// Gets the indices of samples belonging to a specific class.
    /// </summary>
    protected List<int> GetClassIndices(Vector<T> y, T targetClass)
    {
        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                var span = y.AsSpan();
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                T tc = targetClass;
                double target = Unsafe.As<T, double>(ref tc);
                var result = new List<int>();
                for (int i = 0; i < span.Length; i++)
                {
                    if (Unsafe.Add(ref src, i) == target) result.Add(i);
                }
                return result;
            }
            if (typeof(T) == typeof(float))
            {
                var span = y.AsSpan();
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                T tc = targetClass;
                float target = Unsafe.As<T, float>(ref tc);
                var result = new List<int>();
                for (int i = 0; i < span.Length; i++)
                {
                    if (Unsafe.Add(ref src, i) == target) result.Add(i);
                }
                return result;
            }
        }
        return ResamplingTensorOps.ClassIndices(y, targetClass);
    }

    private static (Matrix<T> X, Vector<T> Y) KeepSelectedRows(Matrix<T> x, Vector<T> y, List<int> indicesToKeep)
    {
        if (AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int keepCount = indicesToKeep.Count;
            int numCols = x.Columns;
            var resX = new Matrix<T>(keepCount, numCols);
            var resY = new Vector<T>(keepCount);
            var srcX = x.AsSpan();
            var srcY = y.AsSpan();
            var dstX = resX.AsWritableSpan();
            var dstY = resY.AsWritableSpan();

            for (int i = 0; i < keepCount; i++)
            {
                int row = indicesToKeep[i];
                srcX.Slice(row * numCols, numCols).CopyTo(dstX.Slice(i * numCols, numCols));
                dstY[i] = srcY[row];
            }

            return (resX, resY);
        }

        return ResamplingTensorOps.KeepRows(x, y, indicesToKeep.ToArray());
    }

    /// <summary>
    /// Computes the Euclidean distance between two vectors.
    /// </summary>
    protected T EuclideanDistance(Vector<T> a, Vector<T> b)
    {
        return VectorHelper.EuclideanDistance(a, b);
    }

    /// <summary>
    /// Gets statistics about the last resampling operation.
    /// </summary>
    public ResamplingStatistics<T> GetStatistics()
    {
        return LastStatistics ?? new ResamplingStatistics<T>();
    }

}
