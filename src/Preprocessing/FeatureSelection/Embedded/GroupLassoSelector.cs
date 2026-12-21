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

namespace AiDotNet.Preprocessing.FeatureSelection.Embedded;

/// <summary>
/// Group Lasso feature selection for selecting groups of related features.
/// </summary>
/// <remarks>
/// <para>
/// Extends Lasso to select entire groups of features together rather than individual
/// features. Useful when features naturally belong to groups (e.g., dummy variables
/// for a categorical feature, or related gene pathways).
/// </para>
/// <para><b>For Beginners:</b> Sometimes features come in natural groups. For example,
/// if you have a categorical variable converted to multiple dummy columns, you want
/// to keep or remove ALL columns for that category together. Group Lasso ensures
/// related features are selected or dropped as a unit.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GroupLassoSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>
{
    private readonly int _nGroupsToSelect;
    private readonly int[][]? _groups;
    private readonly double _alpha;
    private readonly int _maxIterations;
    private readonly double _tolerance;

    private Vector<T>? _groupNorms;
    private int[]? _selectedGroups;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public int NGroupsToSelect => _nGroupsToSelect;
    public Vector<T>? GroupNorms => _groupNorms;
    public int[]? SelectedGroups => _selectedGroups;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GroupLassoSelector(
        int nGroupsToSelect = 5,
        int[][]? groups = null,
        double alpha = 1.0,
        int maxIterations = 1000,
        double tolerance = 1e-4,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nGroupsToSelect < 1)
            throw new ArgumentException("Number of groups must be at least 1.", nameof(nGroupsToSelect));

        _nGroupsToSelect = nGroupsToSelect;
        _groups = groups;
        _alpha = alpha;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "GroupLassoSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        // Create default groups if not provided (one feature per group)
        var groups = _groups ?? Enumerable.Range(0, p).Select(i => new[] { i }).ToArray();
        int nGroups = groups.Length;

        // Validate groups
        if (nGroups == 0)
            throw new ArgumentException("At least one group must be defined.");

        var seenIndices = new HashSet<int>();
        foreach (var group in groups)
        {
            if (group.Length == 0)
                throw new ArgumentException("Groups cannot be empty.");

            foreach (int idx in group)
            {
                if (idx < 0 || idx >= p)
                    throw new ArgumentException($"Group index {idx} is out of bounds [0, {p}).");
                if (!seenIndices.Add(idx))
                    throw new ArgumentException($"Feature index {idx} appears in multiple groups.");
            }
        }

        if (n > 0 && p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, groups, n, p, nGroups);
            return;
        }

        var engine = Engine;

        // Standardize data (population std; a near-zero std is replaced by 1) and center the target
        var X = FeatureScoringTensorOps.Standardize(Tensor<T>.FromMatrix(data), out _);
        var residuals = FeatureScoringTensorOps.Center(Tensor<T>.FromVector(target));

        // Per-group column blocks, single columns and penalty thresholds alpha * sqrt(|group|)
        T one = NumOps.One;
        T zero = NumOps.Zero;
        T count = NumOps.FromDouble(n);
        T epsilon = PreprocessingTensorOps.Tolerance<T>(1e-10);
        T alpha = NumOps.FromDouble(_alpha);
        T tol = NumOps.FromDouble(_tolerance);
        var columnShape = new[] { n };
        var groupBlocks = new Tensor<T>[nGroups];
        var groupThresholds = new Tensor<T>[nGroups];
        var columns = new Tensor<T>[p];
        for (int j = 0; j < p; j++)
            columns[j] = PreprocessingTensorOps.ColumnVector(X, j);
        for (int g = 0; g < nGroups; g++)
        {
            groupBlocks[g] = engine.TensorIndexSelect(X, new Tensor<int>(groups[g], new[] { groups[g].Length }), 1);
            groupThresholds[g] = engine.TensorMultiplyScalar(engine.TensorSqrt(engine.ReduceSum(
                PreprocessingTensorOps.Filled(new[] { groups[g].Length }, one), new[] { 0 }, true)), alpha);
        }

        // Block coordinate descent; beta is kept as one [1] tensor per feature
        var beta = new Tensor<T>[p];
        for (int j = 0; j < p; j++)
            beta[j] = new Tensor<T>(new[] { 1 });

        for (int iter = 0; iter < _maxIterations; iter++)
        {
            var maxChange = new Tensor<T>(new[] { 1 });

            for (int g = 0; g < nGroups; g++)
            {
                var group = groups[g];
                int groupSize = group.Length;
                var block = groupBlocks[g];

                // Gradient X_G' r for this group, then the group soft-thresholded step
                var gradient = engine.ReduceSum(engine.TensorMultiply(block, engine.TensorBroadcastTo(
                    engine.Reshape(residuals, new[] { n, 1 }), new[] { n, groupSize })), new[] { 0 }, false);
                var old = engine.TensorConcatenate(group.Select(j => beta[j]).ToArray(), 0);
                var step = engine.TensorAdd(old, engine.TensorDivideScalar(gradient, count));
                var gradNorm = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(step), new[] { 0 }, true));
                var scale = engine.TensorMax(engine.TensorAddScalar(engine.TensorNegate(
                    engine.TensorDivide(groupThresholds[g], engine.TensorAddScalar(gradNorm, epsilon))), one), zero);
                var updated = engine.TensorMultiply(step, engine.TensorBroadcastTo(scale, new[] { groupSize }));

                // Update coefficients and residuals one feature at a time
                for (int k = 0; k < groupSize; k++)
                {
                    int j = group[k];
                    var newBeta = engine.TensorSlice(updated, new[] { k }, new[] { 1 });
                    var delta = engine.TensorSubtract(newBeta, beta[j]);
                    beta[j] = newBeta;
                    residuals = engine.TensorSubtract(residuals,
                        engine.TensorMultiply(engine.TensorBroadcastTo(delta, columnShape), columns[j]));
                    maxChange = engine.TensorMax(maxChange, engine.TensorAbs(delta));
                }
            }

            if (PreprocessingTensorOps.IsBelow(engine.TensorMaxValue(maxChange), tol))
                break;
        }

        // Compute group norms
        var groupNorms = engine.TensorConcatenate(groups.Select(group => engine.TensorSqrt(engine.ReduceSum(
            engine.TensorSquare(engine.TensorConcatenate(group.Select(j => beta[j]).ToArray(), 0)),
            new[] { 0 }, true))).ToArray(), 0);
        _groupNorms = groupNorms.ToVector();
        // Select top groups
        int nToSelect = Math.Min(_nGroupsToSelect, nGroups);
        _selectedGroups = PreprocessingTensorOps.TopKIndicesSorted(groupNorms, nToSelect);

        // Collect all selected feature indices
        var selectedSet = new HashSet<int>();
        foreach (int g in _selectedGroups)
            foreach (int j in groups[g])
                selectedSet.Add(j);

        _selectedIndices = selectedSet.OrderBy(x => x).ToArray();
        IsFitted = true;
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
            throw new InvalidOperationException("GroupLassoSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int[][] groups, int n, int p, int nGroups)
    {
        double[] xCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] residuals = ArrayPool<double>.Shared.Rent(n);
        double[] beta = ArrayPool<double>.Shared.Rent(p);
        double[] groupThresholds = ArrayPool<double>.Shared.Rent(nGroups);
        double[] groupNorms = ArrayPool<double>.Shared.Rent(nGroups);
        double[] stepBuf = ArrayPool<double>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double yMean = 0.0;

            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) yMean += Unsafe.Add(ref tRef, r);
                yMean /= n;
                for (int r = 0; r < n; r++) residuals[r] = Unsafe.Add(ref tRef, r) - yMean;

                for (int j = 0; j < p; j++)
                {
                    double mean = 0.0;
                    for (int r = 0; r < n; r++) mean += Unsafe.Add(ref dRef, r * p + j);
                    mean /= n;
                    int colOff = j * n;
                    double sq = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double d = Unsafe.Add(ref dRef, r * p + j) - mean;
                        xCols[colOff + r] = d;
                        sq += d * d;
                    }
                    double std = Math.Sqrt(sq / n);
                    if (std > 1e-10)
                    {
                        double invStd = 1.0 / std;
                        for (int r = 0; r < n; r++) xCols[colOff + r] *= invStd;
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) yMean += Unsafe.Add(ref tRef, r);
                yMean /= n;
                for (int r = 0; r < n; r++) residuals[r] = Unsafe.Add(ref tRef, r) - yMean;

                for (int j = 0; j < p; j++)
                {
                    double mean = 0.0;
                    for (int r = 0; r < n; r++) mean += Unsafe.Add(ref dRef, r * p + j);
                    mean /= n;
                    int colOff = j * n;
                    double sq = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double d = Unsafe.Add(ref dRef, r * p + j) - mean;
                        xCols[colOff + r] = d;
                        sq += d * d;
                    }
                    double std = Math.Sqrt(sq / n);
                    if (std > 1e-10)
                    {
                        double invStd = 1.0 / std;
                        for (int r = 0; r < n; r++) xCols[colOff + r] *= invStd;
                    }
                }
            }

            Array.Clear(beta, 0, p);
            for (int g = 0; g < nGroups; g++)
                groupThresholds[g] = Math.Sqrt(groups[g].Length) * _alpha;

            double invN = 1.0 / n;
            const double Eps = 1e-10;

            for (int iter = 0; iter < _maxIterations; iter++)
            {
                double maxChange = 0.0;
                for (int g = 0; g < nGroups; g++)
                {
                    int[] group = groups[g];
                    int gSize = group.Length;
                    double normSq = 0.0;

                    for (int k = 0; k < gSize; k++)
                    {
                        int j = group[k];
                        int colOff = j * n;
                        double grad = 0.0;
                        for (int r = 0; r < n; r++)
                            grad += xCols[colOff + r] * residuals[r];
                        double s = beta[j] + grad * invN;
                        stepBuf[k] = s;
                        normSq += s * s;
                    }

                    double gradNorm = Math.Sqrt(normSq);
                    double scale = 1.0 - groupThresholds[g] / (gradNorm + Eps);
                    if (scale < 0.0) scale = 0.0;

                    for (int k = 0; k < gSize; k++)
                    {
                        int j = group[k];
                        double newBeta = stepBuf[k] * scale;
                        double delta = newBeta - beta[j];
                        beta[j] = newBeta;
                        if (delta != 0.0)
                        {
                            int colOff = j * n;
                            for (int r = 0; r < n; r++)
                                residuals[r] -= delta * xCols[colOff + r];
                            double absD = Math.Abs(delta);
                            if (absD > maxChange) maxChange = absD;
                        }
                    }
                }

                if (maxChange < _tolerance)
                    break;
            }

            var normVec = new Vector<T>(nGroups);
            var normSpan = normVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double nRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(normSpan));
                for (int g = 0; g < nGroups; g++)
                {
                    int[] group = groups[g];
                    double sq = 0.0;
                    for (int k = 0; k < group.Length; k++) { double b = beta[group[k]]; sq += b * b; }
                    double gn = Math.Sqrt(sq);
                    groupNorms[g] = gn;
                    Unsafe.Add(ref nRef, g) = gn;
                }
            }
            else
            {
                ref float nRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(normSpan));
                for (int g = 0; g < nGroups; g++)
                {
                    int[] group = groups[g];
                    double sq = 0.0;
                    for (int k = 0; k < group.Length; k++) { double b = beta[group[k]]; sq += b * b; }
                    double gn = Math.Sqrt(sq);
                    groupNorms[g] = gn;
                    Unsafe.Add(ref nRef, g) = (float)gn;
                }
            }
            _groupNorms = normVec;

            int nToSelect = Math.Min(_nGroupsToSelect, nGroups);
            int[] gOrder = new int[nGroups];
            for (int g = 0; g < nGroups; g++) gOrder[g] = g;
            Array.Sort(gOrder, (a, b) =>
            {
                int cmp = groupNorms[b].CompareTo(groupNorms[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });
            var selectedGroups = new int[nToSelect];
            Array.Copy(gOrder, selectedGroups, nToSelect);
            Array.Sort(selectedGroups);
            _selectedGroups = selectedGroups;

            int totalSel = 0;
            for (int i = 0; i < nToSelect; i++) totalSel += groups[selectedGroups[i]].Length;
            var selectedIndices = new int[totalSel];
            int pos = 0;
            for (int i = 0; i < nToSelect; i++)
            {
                int[] grp = groups[selectedGroups[i]];
                for (int k = 0; k < grp.Length; k++) selectedIndices[pos++] = grp[k];
            }
            Array.Sort(selectedIndices);
            _selectedIndices = selectedIndices;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(residuals);
            ArrayPool<double>.Shared.Return(beta);
            ArrayPool<double>.Shared.Return(groupThresholds);
            ArrayPool<double>.Shared.Return(groupNorms);
            ArrayPool<double>.Shared.Return(stepBuf);
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (k == 0)
            return result;

        int[] indices = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                int column = selectedIndices[c];
                if ((uint)column >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(selectedIndices));
                indices[c] = column;
            }

            if (n == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            ref T srcRef = ref MemoryMarshal.GetReference(srcSpan);
            ref T dstRef = ref MemoryMarshal.GetReference(dstSpan);

            for (int r = 0; r < n; r++)
            {
                int srcRow = r * p;
                int dstRow = r * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dstRow + c) = Unsafe.Add(ref srcRef, srcRow + indices[c]);
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("GroupLassoSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GroupLassoSelector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return Array.Empty<string>();

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
