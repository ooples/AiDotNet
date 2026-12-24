using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Constraint;

/// <summary>
/// Constraint-based Feature Selection with domain constraints.
/// </summary>
/// <remarks>
/// <para>
/// Selects features while respecting domain-specific constraints such as
/// mandatory features that must be included, forbidden features that must
/// be excluded, and group constraints where features must be selected together.
/// </para>
/// <para><b>For Beginners:</b> Sometimes domain experts know certain features
/// must be included (like patient age in medical data) or must be excluded
/// (like sensitive personal info). This method respects those rules while
/// still finding the best possible feature subset.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ConstraintBasedSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int[]? _mandatoryFeatures;
    private readonly int[]? _forbiddenFeatures;
    private readonly int[][]? _featureGroups;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ConstraintBasedSelector(
        int nFeaturesToSelect = 10,
        int[]? mandatoryFeatures = null,
        int[]? forbiddenFeatures = null,
        int[][]? featureGroups = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        if (mandatoryFeatures is not null && mandatoryFeatures.Length > nFeaturesToSelect)
            throw new ArgumentException(
                $"Mandatory features count ({mandatoryFeatures.Length}) exceeds nFeaturesToSelect ({nFeaturesToSelect}).",
                nameof(mandatoryFeatures));

        if (mandatoryFeatures is not null && forbiddenFeatures is not null)
        {
            var overlap = mandatoryFeatures.Intersect(forbiddenFeatures).ToArray();
            if (overlap.Length > 0)
                throw new ArgumentException(
                    $"Features cannot be both mandatory and forbidden: [{string.Join(", ", overlap)}]");
        }

        _nFeaturesToSelect = nFeaturesToSelect;
        _mandatoryFeatures = mandatoryFeatures;
        _forbiddenFeatures = forbiddenFeatures;
        _featureGroups = featureGroups;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ConstraintBasedSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        // Validate mandatory feature indices
        if (_mandatoryFeatures is not null)
        {
            var outOfRange = _mandatoryFeatures.Where(idx => idx < 0 || idx >= p).ToArray();
            if (outOfRange.Length > 0)
                throw new ArgumentException(
                    $"Mandatory feature indices out of range [0, {p}): [{string.Join(", ", outOfRange)}]");
        }

        // Validate forbidden feature indices
        if (_forbiddenFeatures is not null)
        {
            var outOfRange = _forbiddenFeatures.Where(idx => idx < 0 || idx >= p).ToArray();
            if (outOfRange.Length > 0)
                throw new ArgumentException(
                    $"Forbidden feature indices out of range [0, {p}): [{string.Join(", ", outOfRange)}]");
        }

        if (TryFitDirectCpu(data, target, n, p))
        {
            IsFitted = true;
            return;
        }

        // Compute feature scores (|correlation| with target; 0 for a (near-)constant feature or target)
        var scores = Engine.TensorAbs(PreprocessingTensorOps.TargetCorrelations(
            Tensor<T>.FromMatrix(data), Tensor<T>.FromVector(target)));
        _featureScores = scores.ToVector();

        // Initialize selection with mandatory features
        var selected = new HashSet<int>();
        if (_mandatoryFeatures is not null)
        {
            foreach (int idx in _mandatoryFeatures)
            {
                if (idx >= 0 && idx < p)
                    selected.Add(idx);
            }
        }

        // Get candidate features (excluding forbidden and already selected)
        var forbidden = _forbiddenFeatures?.ToHashSet() ?? new HashSet<int>();
        var candidates = PreprocessingTensorOps.StableOrder(scores, descending: true)
            .Where(j => !selected.Contains(j) && !forbidden.Contains(j))
            .ToList();

        // Add features respecting group constraints
        foreach (int candidate in candidates)
        {
            if (selected.Count >= _nFeaturesToSelect)
                break;

            // Check if candidate is part of a group
            var group = _featureGroups?.FirstOrDefault(g => g.Contains(candidate));
            if (group is not null)
            {
                // Add entire group if not already added and space permits (validate bounds)
                var groupToAdd = group
                    .Where(f => f >= 0 && f < p && !selected.Contains(f) && !forbidden.Contains(f))
                    .ToList();
                if (selected.Count + groupToAdd.Count <= _nFeaturesToSelect)
                {
                    foreach (int f in groupToAdd)
                        selected.Add(f);
                }
            }
            else
            {
                selected.Add(candidate);
            }
        }

        _selectedIndices = selected.OrderBy(x => x).ToArray();
        IsFitted = true;
    }

    private bool TryFitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        if (Engine.GetType() != typeof(CpuEngine) || GraphMode.IsActive || GradientTape<T>.Current is not null)
        {
            return false;
        }

        bool isDouble = typeof(T) == typeof(double);
        if (!isDouble && typeof(T) != typeof(float))
        {
            return false;
        }

        if (n <= 0 || p <= 0)
        {
            return false;
        }

        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] yc = ArrayPool<double>.Shared.Rent(n);
        double[] scoreVals = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        byte[] selectedMask = ArrayPool<byte>.Shared.Rent(p);
        byte[] forbiddenMask = ArrayPool<byte>.Shared.Rent(p);
        int[] groupStamp = ArrayPool<int>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;
            double syy = 0.0;

            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double ySum = 0.0;
                for (int i = 0; i < n; i++) ySum += Unsafe.Add(ref tRef, i);
                double yMean = ySum * invN;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref tRef, i) - yMean;
                    yc[i] = dy;
                    syy += dy * dy;
                }

                double sqrtSyy = syy > 1e-10 ? Math.Sqrt(syy) : 0.0;
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    double rel = 0.0;
                    if (syy > 1e-10)
                    {
                        double xSum = 0.0;
                        for (int i = 0; i < n; i++) xSum += Unsafe.Add(ref dRef, i * p + j);
                        double xMean = xSum * invN;
                        double sxx = 0.0;
                        double sxy = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double dx = Unsafe.Add(ref dRef, i * p + j) - xMean;
                            sxx += dx * dx;
                            sxy += dx * yc[i];
                        }

                        if (sxx > 1e-10)
                        {
                            rel = Math.Abs(sxy / (Math.Sqrt(sxx) * sqrtSyy));
                        }
                    }

                    Unsafe.Add(ref sRef, j) = rel;
                    scoreVals[j] = rel;
                    order[j] = j;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                double ySum = 0.0;
                for (int i = 0; i < n; i++) ySum += Unsafe.Add(ref tRef, i);
                double yMean = ySum * invN;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref tRef, i) - yMean;
                    yc[i] = dy;
                    syy += dy * dy;
                }

                double sqrtSyy = syy > 1e-10 ? Math.Sqrt(syy) : 0.0;
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    double rel = 0.0;
                    if (syy > 1e-10)
                    {
                        double xSum = 0.0;
                        for (int i = 0; i < n; i++) xSum += Unsafe.Add(ref dRef, i * p + j);
                        double xMean = xSum * invN;
                        double sxx = 0.0;
                        double sxy = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double dx = Unsafe.Add(ref dRef, i * p + j) - xMean;
                            sxx += dx * dx;
                            sxy += dx * yc[i];
                        }

                        if (sxx > 1e-10)
                        {
                            rel = Math.Abs(sxy / (Math.Sqrt(sxx) * sqrtSyy));
                        }
                    }

                    float relF = (float)rel;
                    Unsafe.Add(ref sRef, j) = relF;
                    scoreVals[j] = relF;
                    order[j] = j;
                }
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scoreVals[b].CompareTo(scoreVals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            Array.Clear(selectedMask, 0, p);
            Array.Clear(forbiddenMask, 0, p);
            int selCount = 0;

            Array.Clear(groupStamp, 0, p);
            int stamp = 0;

            if (_mandatoryFeatures is not null)
            {
                for (int i = 0; i < _mandatoryFeatures.Length; i++)
                {
                    int idx = _mandatoryFeatures[i];
                    if (idx >= 0 && idx < p && selectedMask[idx] == 0)
                    {
                        selectedMask[idx] = 2;
                        selCount++;
                    }
                }
            }

            if (_forbiddenFeatures is not null)
            {
                for (int i = 0; i < _forbiddenFeatures.Length; i++)
                {
                    int idx = _forbiddenFeatures[i];
                    if (idx >= 0 && idx < p)
                    {
                        forbiddenMask[idx] = 1;
                    }
                }
            }

            for (int k = 0; k < p && selCount < _nFeaturesToSelect; k++)
            {
                int cand = order[k];
                if (selectedMask[cand] == 2 || forbiddenMask[cand] != 0)
                {
                    continue;
                }

                int[]? group = null;
                if (_featureGroups is not null)
                {
                    for (int g = 0; g < _featureGroups.Length; g++)
                    {
                        var grp = _featureGroups[g];
                        for (int m = 0; m < grp.Length; m++)
                        {
                            if (grp[m] == cand)
                            {
                                group = grp;
                                break;
                            }
                        }

                        if (group is not null) break;
                    }
                }

                if (group is not null)
                {
                    stamp++;
                    int toAdd = 0;
                    for (int m = 0; m < group.Length; m++)
                    {
                        int f = group[m];
                        if (f >= 0 && f < p && selectedMask[f] == 0 && forbiddenMask[f] == 0 && groupStamp[f] != stamp)
                        {
                            groupStamp[f] = stamp;
                            toAdd++;
                        }
                    }

                    if (selCount + toAdd <= _nFeaturesToSelect)
                    {
                        for (int m = 0; m < group.Length; m++)
                        {
                            int f = group[m];
                            if (f >= 0 && f < p && selectedMask[f] == 0 && forbiddenMask[f] == 0)
                            {
                                selectedMask[f] = 1;
                                selCount++;
                            }
                        }
                    }
                }
                else if (selectedMask[cand] == 0)
                {
                    selectedMask[cand] = 1;
                    selCount++;
                }
            }

            var selected = new int[selCount];
            int pos = 0;
            for (int j = 0; j < p; j++)
            {
                if (selectedMask[j] != 0)
                {
                    selected[pos++] = j;
                }
            }

            _featureScores = scoresVec;
            _selectedIndices = selected;
            return true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yc);
            ArrayPool<double>.Shared.Return(scoreVals);
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<byte>.Shared.Return(selectedMask);
            ArrayPool<byte>.Shared.Return(forbiddenMask);
            ArrayPool<int>.Shared.Return(groupStamp);
        }
    }

    /// <inheritdoc />
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ConstraintBasedSelector has not been fitted.");

        foreach (int column in _selectedIndices)
        {
            if ((uint)column >= (uint)data.Columns)
                throw new ArgumentOutOfRangeException(nameof(data), $"Selected feature index {column} is outside the input columns [0, {data.Columns}).");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, dstCols);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }
            else
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("ConstraintBasedSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ConstraintBasedSelector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ConstraintBasedSelector has not been fitted.");

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        if (_selectedIndices.Any(i => i >= inputFeatureNames.Length))
            throw new ArgumentException(
                "Input feature names array is shorter than expected based on selected indices.",
                nameof(inputFeatureNames));

        return _selectedIndices.Select(i => inputFeatureNames[i]).ToArray();
    }
}
