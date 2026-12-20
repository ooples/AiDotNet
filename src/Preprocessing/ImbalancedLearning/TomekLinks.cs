using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.ImbalancedLearning;

/// <summary>
/// Implements Tomek Links undersampling for handling imbalanced datasets.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Tomek Links removes majority class samples that form "Tomek links" with minority
/// samples. A Tomek link is a pair of samples from different classes that are each
/// other's nearest neighbor.
/// </para>
/// <para>
/// <b>For Beginners:</b> A Tomek link is a special relationship between two samples:
///
/// 1. Sample A (minority class) and Sample B (majority class)
/// 2. A's nearest neighbor is B
/// 3. B's nearest neighbor is A
/// 4. They are each other's closest sample across classes!
///
/// Why Tomek links are important:
/// - They represent borderline or noisy samples
/// - Removing the majority sample from a Tomek link cleans the decision boundary
/// - It helps the classifier focus on clearer cases
///
/// Visual example:
/// ```
/// Before:  M . . . . m M . . . m . . . . M
///          ^         ^
///          These two might be a Tomek link
///
/// After:   . . . . . m . . . . m . . . . M
///          Majority sample removed, cleaner boundary
/// ```
///
/// M = majority, m = minority
///
/// When to use:
/// - Data cleaning before training
/// - In combination with oversampling (SMOTE + Tomek)
/// - When you want minimal but targeted undersampling
///
/// References:
/// - Tomek (1976). "Two Modifications of CNN"
/// </para>
/// </remarks>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class TomekLinks<T> : IResamplingStrategy<T>
{
    /// <summary>
    /// Statistics about the last resampling operation.
    /// </summary>
    private ResamplingStatistics<T>? _lastStatistics;

    /// <summary>
    /// Gets the name of this undersampling strategy.
    /// </summary>
    public string Name => "TomekLinks";

    /// <summary>
    /// Initializes a new instance of the TomekLinks class.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Tomek Links doesn't have a sampling strategy parameter
    /// because it only removes specific samples (those forming Tomek links), not a
    /// target ratio. The amount of undersampling depends on the data.
    /// </para>
    /// </remarks>
    public TomekLinks()
    {
    }

    /// <summary>
    /// When true, every class is cleaned, the minority class included (imbalanced-learn
    /// <c>sampling_strategy="all"</c>, which <see cref="SMOTETomek{T}"/> uses); otherwise every class except the
    /// minority class is cleaned (<c>sampling_strategy="auto"</c>).
    /// </summary>
    internal bool CleanAllClasses { get; set; }

    /// <summary>
    /// Resamples the dataset by removing Tomek links.
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="y">The class labels.</param>
    /// <returns>The resampled features and labels.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method:
    /// 1. Finds all Tomek links in the dataset
    /// 2. Removes the majority class sample from each Tomek link
    /// 3. Keeps all minority samples and non-Tomek majority samples
    /// </para>
    /// </remarks>
    public (Matrix<T> resampledX, Vector<T> resampledY) Resample(Matrix<T> x, Vector<T> y)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (y is null) throw new ArgumentNullException(nameof(y));
        if (x.Rows != y.Length)
        {
            throw new ArgumentException($"The features have {x.Rows} rows but there are {y.Length} labels.", nameof(y));
        }

        var classCounts = GetClassCounts(y);

        // Initialize statistics
        _lastStatistics = new ResamplingStatistics<T>
        {
            TotalOriginalSamples = x.Rows
        };

        foreach (var kvp in classCounts)
        {
            _lastStatistics.OriginalClassCounts[kvp.Key] = kvp.Value;
        }

        if (classCounts.Count == 0 || x.Rows < 2)
        {
            foreach (var kvp in classCounts)
            {
                _lastStatistics.SamplesAddedPerClass[kvp.Key] = 0;
                _lastStatistics.SamplesRemovedPerClass[kvp.Key] = 0;
                _lastStatistics.ResampledClassCounts[kvp.Key] = kvp.Value;
            }

            _lastStatistics.TotalResampledSamples = x.Rows;
            return (x, y);
        }

        // imbalanced-learn TomekLinks (is_tomek): a sample of a class being cleaned is removed when its nearest
        // neighbor has a different label (any class) and has it as its own nearest neighbor. sampling_strategy="auto"
        // cleans every class except the minority class (balanced input included); SMOTETomek uses "all".
        T minorityClass = ResamplingTensorOps.MinorityClass(classCounts);
        var comparer = EqualityComparer<T>.Default;
        bool binary = classCounts.Count == 2;
        int labelledRows = 0;
        foreach (var kvp in classCounts) labelledRows += kvp.Value;
        // The direct kernels only see the two classes, so a NaN (unlabelled) row, which the shared path can still
        // remove as a minority row's reciprocal neighbour, keeps the input on the shared path.
        if (binary
            && labelledRows == y.Length
            && !CleanAllClasses
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null)
        {
            T majorityClass = minorityClass;
            foreach (var kvp in classCounts)
            {
                if (!comparer.Equals(kvp.Key, minorityClass))
                {
                    majorityClass = kvp.Key;
                    break;
                }
            }

            if (typeof(T) == typeof(double))
                return ResampleFastDouble(x, y, minorityClass, majorityClass);
            if (typeof(T) == typeof(float))
                return ResampleFastFloat(x, y, minorityClass, majorityClass);
        }

        var data = Tensor<T>.FromMatrix(x);
        var labels = y.ToArray();
        // Nearest neighbours are computed on demand (ties to the lowest index, as NearestOther breaks them).
        var nearest = new int[x.Rows];
        for (int i = 0; i < nearest.Length; i++) nearest[i] = -2;
        int Nearest(int i)
        {
            if (nearest[i] == -2) nearest[i] = ResamplingTensorOps.NearestOther(data, i);
            return nearest[i];
        }

        var tomekLinksToRemove = new HashSet<int>();
        if (binary)
        {
            // Two classes: every link joins a minority row to a majority row, so only the minority rows and their
            // nearest neighbours need a neighbour search (O(n_minority * n) distances instead of O(n^2)).
            foreach (int m in GetClassIndices(y, minorityClass))
            {
                int nn = Nearest(m);
                if (nn >= 0 && !comparer.Equals(labels[nn], minorityClass) && Nearest(nn) == m)
                {
                    tomekLinksToRemove.Add(nn);
                    if (CleanAllClasses) tomekLinksToRemove.Add(m);
                }
            }
        }

        foreach (var classEntry in classCounts)
        {
            T label = classEntry.Key;
            int removedFromClass = 0;
            if (binary)
            {
                foreach (int idx in tomekLinksToRemove)
                {
                    if (comparer.Equals(labels[idx], label)) removedFromClass++;
                }
            }
            else if (CleanAllClasses || !comparer.Equals(label, minorityClass))
            {
                foreach (int idx in GetClassIndices(y, label))
                {
                    int nn = Nearest(idx);
                    if (nn >= 0 && !comparer.Equals(labels[nn], label) && Nearest(nn) == idx)
                    {
                        tomekLinksToRemove.Add(idx);
                        removedFromClass++;
                    }
                }
            }

            _lastStatistics.SamplesAddedPerClass[label] = 0;
            _lastStatistics.SamplesRemovedPerClass[label] = removedFromClass;
            _lastStatistics.ResampledClassCounts[label] = classEntry.Value - removedFromClass;
        }

        // Build result matrices from the rows to keep
        var (resampledX, resampledY) = ResamplingTensorOps.KeepRows(
            x, y, ResamplingTensorOps.RowsExcept(x.Rows, tomekLinksToRemove));
        _lastStatistics.TotalResampledSamples = resampledX.Rows;

        return (resampledX, resampledY);
    }

    private (Matrix<T> resampledX, Vector<T> resampledY) ResampleFastDouble(Matrix<T> x, Vector<T> y, T minorityClass, T majorityClass)
    {
        int nRows = x.Rows;
        int nCols = x.Columns;
        ref double srcX = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
        ref double srcY = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));

        T minT = minorityClass;
        T majT = majorityClass;
        double minVal = Unsafe.As<T, double>(ref minT);
        double majVal = Unsafe.As<T, double>(ref majT);

        bool[] isRemoved = ArrayPool<bool>.Shared.Rent(nRows);
        Array.Clear(isRemoved, 0, nRows);
        try
        {
            int minCount = 0;
            int majCount = 0;
            int removedCount = 0;

            for (int i = 0; i < nRows; i++)
            {
                double yi = Unsafe.Add(ref srcY, i);
                if (yi == minVal)
                {
                    minCount++;
                    int nn = FindNearestOtherDouble(ref srcX, nRows, nCols, i);
                    if (nn >= 0 && Unsafe.Add(ref srcY, nn) == majVal && !isRemoved[nn])
                    {
                        int majNn = FindNearestOtherDouble(ref srcX, nRows, nCols, nn);
                        if (majNn == i)
                        {
                            isRemoved[nn] = true;
                            removedCount++;
                        }
                    }
                }
                else if (yi == majVal)
                {
                    majCount++;
                }
            }

            int keepCount = nRows - removedCount;
            var resX = new Matrix<T>(keepCount, nCols);
            var resY = new Vector<T>(keepCount);
            ref double dstX = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(resX.AsWritableSpan()));
            ref double dstY = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(resY.AsWritableSpan()));

            int outRow = 0;
            for (int i = 0; i < nRows; i++)
            {
                if (isRemoved[i]) continue;
                int sOff = i * nCols;
                int dOff = outRow * nCols;
                for (int c = 0; c < nCols; c++)
                    Unsafe.Add(ref dstX, dOff + c) = Unsafe.Add(ref srcX, sOff + c);
                Unsafe.Add(ref dstY, outRow) = Unsafe.Add(ref srcY, i);
                outRow++;
            }

            if (_lastStatistics is not null)
            {
                _lastStatistics.TotalResampledSamples = keepCount;
                _lastStatistics.SamplesAddedPerClass[minorityClass] = 0;
                _lastStatistics.SamplesAddedPerClass[majorityClass] = 0;
                _lastStatistics.SamplesRemovedPerClass[minorityClass] = 0;
                _lastStatistics.SamplesRemovedPerClass[majorityClass] = removedCount;
                _lastStatistics.ResampledClassCounts[minorityClass] = minCount;
                _lastStatistics.ResampledClassCounts[majorityClass] = majCount - removedCount;
            }

            return (resX, resY);
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(isRemoved);
        }
    }

    private (Matrix<T> resampledX, Vector<T> resampledY) ResampleFastFloat(Matrix<T> x, Vector<T> y, T minorityClass, T majorityClass)
    {
        int nRows = x.Rows;
        int nCols = x.Columns;
        ref float srcX = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
        ref float srcY = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));

        T minT = minorityClass;
        T majT = majorityClass;
        float minVal = Unsafe.As<T, float>(ref minT);
        float majVal = Unsafe.As<T, float>(ref majT);

        bool[] isRemoved = ArrayPool<bool>.Shared.Rent(nRows);
        Array.Clear(isRemoved, 0, nRows);
        try
        {
            int minCount = 0;
            int majCount = 0;
            int removedCount = 0;

            for (int i = 0; i < nRows; i++)
            {
                float yi = Unsafe.Add(ref srcY, i);
                if (yi == minVal)
                {
                    minCount++;
                    int nn = FindNearestOtherFloat(ref srcX, nRows, nCols, i);
                    if (nn >= 0 && Unsafe.Add(ref srcY, nn) == majVal && !isRemoved[nn])
                    {
                        int majNn = FindNearestOtherFloat(ref srcX, nRows, nCols, nn);
                        if (majNn == i)
                        {
                            isRemoved[nn] = true;
                            removedCount++;
                        }
                    }
                }
                else if (yi == majVal)
                {
                    majCount++;
                }
            }

            int keepCount = nRows - removedCount;
            var resX = new Matrix<T>(keepCount, nCols);
            var resY = new Vector<T>(keepCount);
            ref float dstX = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(resX.AsWritableSpan()));
            ref float dstY = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(resY.AsWritableSpan()));

            int outRow = 0;
            for (int i = 0; i < nRows; i++)
            {
                if (isRemoved[i]) continue;
                int sOff = i * nCols;
                int dOff = outRow * nCols;
                for (int c = 0; c < nCols; c++)
                    Unsafe.Add(ref dstX, dOff + c) = Unsafe.Add(ref srcX, sOff + c);
                Unsafe.Add(ref dstY, outRow) = Unsafe.Add(ref srcY, i);
                outRow++;
            }

            if (_lastStatistics is not null)
            {
                _lastStatistics.TotalResampledSamples = keepCount;
                _lastStatistics.SamplesAddedPerClass[minorityClass] = 0;
                _lastStatistics.SamplesAddedPerClass[majorityClass] = 0;
                _lastStatistics.SamplesRemovedPerClass[minorityClass] = 0;
                _lastStatistics.SamplesRemovedPerClass[majorityClass] = removedCount;
                _lastStatistics.ResampledClassCounts[minorityClass] = minCount;
                _lastStatistics.ResampledClassCounts[majorityClass] = majCount - removedCount;
            }

            return (resX, resY);
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(isRemoved);
        }
    }

    private static int FindNearestOtherDouble(ref double srcX, int nRows, int nCols, int targetRow)
    {
        // Same rule as ResamplingTensorOps.NearestOther: the lowest index at the smallest distance below MaxValue
        // (compared after the square root, so gaps that round to one distance tie; NaN never qualifies).
        int bestIdx = -1;
        double bestDist = double.MaxValue;
        int offA = targetRow * nCols;
        for (int j = 0; j < nRows; j++)
        {
            if (j == targetRow) continue;
            int offB = j * nCols;
            double sumSq = 0.0;
            for (int c = 0; c < nCols; c++)
            {
                double d = Unsafe.Add(ref srcX, offA + c) - Unsafe.Add(ref srcX, offB + c);
                sumSq += d * d;
            }
            double dist = Math.Sqrt(sumSq);
            if (dist < bestDist)
            {
                bestDist = dist;
                bestIdx = j;
            }
        }
        return bestIdx;
    }

    private static int FindNearestOtherFloat(ref float srcX, int nRows, int nCols, int targetRow)
    {
        // Same rule and precision as ResamplingTensorOps.NearestOther's float search: accumulated in float, so a
        // gap whose square overflows is infinite and never qualifies.
        int bestIdx = -1;
        float bestDist = float.MaxValue;
        int offA = targetRow * nCols;
        for (int j = 0; j < nRows; j++)
        {
            if (j == targetRow) continue;
            int offB = j * nCols;
            float sumSq = 0.0f;
            for (int c = 0; c < nCols; c++)
            {
                float d = Unsafe.Add(ref srcX, offA + c) - Unsafe.Add(ref srcX, offB + c);
                sumSq += d * d;
            }
            float dist = (float)Math.Sqrt(sumSq);
            if (dist < bestDist)
            {
                bestDist = dist;
                bestIdx = j;
            }
        }
        return bestIdx;
    }


    /// <summary>
    /// Gets the count of samples per class.
    /// </summary>
    private NumericDictionary<T, int> GetClassCounts(Vector<T> y) => ResamplingTensorOps.ClassCounts(y);

    /// <summary>
    /// Gets the indices of samples belonging to a specific class.
    /// </summary>
    private List<int> GetClassIndices(Vector<T> y, T targetClass) => ResamplingTensorOps.ClassIndices(y, targetClass);

    /// <summary>
    /// Gets statistics about the last resampling operation.
    /// </summary>
    public ResamplingStatistics<T> GetStatistics()
    {
        return _lastStatistics ?? new ResamplingStatistics<T>();
    }

}
