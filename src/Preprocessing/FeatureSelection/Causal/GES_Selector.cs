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

namespace AiDotNet.Preprocessing.FeatureSelection.Causal;

/// <summary>
/// Greedy Equivalence Search (GES) Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses the GES algorithm for causal structure learning, which searches
/// over equivalence classes of DAGs using a score-based approach.
/// </para>
/// <para><b>For Beginners:</b> GES finds the best causal structure by
/// greedily adding and removing edges to maximize a score (like BIC).
/// Features connected to the target in the learned structure are selected.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GES_Selector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _penaltyDiscount;

    private double[]? _causalScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double[]? CausalScores => _causalScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GES_Selector(
        int nFeaturesToSelect = 10,
        double penaltyDiscount = 1.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _penaltyDiscount = penaltyDiscount;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "GES_Selector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        const long MaxDenseWorkspaceElements = 4_194_304L;
        if (n > 0 && p > 0
            && (long)p * (p + 1) <= MaxDenseWorkspaceElements
            && (long)p * n <= int.MaxValue
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        if (n == 0 || p == 0)
        {
            _causalScores = new double[p];
            int emptySelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = Enumerable.Range(0, emptySelect).ToArray();
            IsFitted = true;
            return;
        }

        double[] xFlat = ConversionsHelper.ToDoubles<T>(data.AsSpan());
        double[] y = ConversionsHelper.ToDoubles<T>(target.AsSpan());
        var X = new double[n, p];
        for (int i = 0; i < n; i++)
        {
            int rowOff = i * p;
            for (int j = 0; j < p; j++)
                X[i, j] = xFlat[rowOff + j];
        }

        // Initialize empty graph (adjacency matrix for edges to target)
        var parents = new HashSet<int>();
        double currentScore = ComputeBIC(X, y, parents, n, p);

        // Forward phase: Add edges
        bool improved = true;
        while (improved)
        {
            improved = false;
            int bestAdd = -1;
            double bestScore = currentScore;

            for (int j = 0; j < p; j++)
            {
                if (parents.Contains(j)) continue;

                var testParents = new HashSet<int>(parents) { j };
                double score = ComputeBIC(X, y, testParents, n, p);
                if (score > bestScore)
                {
                    bestScore = score;
                    bestAdd = j;
                }
            }

            if (bestAdd >= 0)
            {
                parents.Add(bestAdd);
                currentScore = bestScore;
                improved = true;
            }
        }

        // Backward phase: Remove edges
        improved = true;
        while (improved)
        {
            improved = false;
            int bestRemove = -1;
            double bestScore = currentScore;

            foreach (int j in parents)
            {
                var testParents = new HashSet<int>(parents);
                testParents.Remove(j);
                double score = ComputeBIC(X, y, testParents, n, p);
                if (score > bestScore)
                {
                    bestScore = score;
                    bestRemove = j;
                }
            }

            if (bestRemove >= 0)
            {
                parents.Remove(bestRemove);
                currentScore = bestScore;
                improved = true;
            }
        }

        // Compute scores based on regression coefficients
        _causalScores = new double[p];
        foreach (int j in parents)
        {
            double corr = ComputeCorrelation(X, y, j, n);
            _causalScores[j] = Math.Abs(corr);
        }

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = Enumerable.Range(0, p)
            .OrderByDescending(j => _causalScores[j])
            .Take(numToSelect)
            .OrderBy(x => x)
            .ToArray();

        IsFitted = true;
    }

    private double ComputeBIC(double[,] X, double[] y, HashSet<int> parents, int n, int p)
    {
        if (parents.Count == 0)
        {
            double yMean = y.Average();
            double emptyRss = y.Sum(yi => (yi - yMean) * (yi - yMean));
            return -n * Math.Log(emptyRss / n + 1e-10) - _penaltyDiscount * Math.Log(n);
        }

        // Multiple regression
        var parentList = parents.ToList();
        int k = parentList.Count;

        // Compute X'X and X'y
        var XtX = new double[k, k];
        var Xty = new double[k];

        for (int i = 0; i < k; i++)
        {
            int fi = parentList[i];
            for (int j = 0; j < k; j++)
            {
                int fj = parentList[j];
                for (int r = 0; r < n; r++)
                    XtX[i, j] += X[r, fi] * X[r, fj];
            }
            for (int r = 0; r < n; r++)
                Xty[i] += X[r, fi] * y[r];
        }

        // Solve for coefficients (regularized)
        var beta = SolveLinearSystem(XtX, Xty, k);

        // Compute RSS
        double rss = 0;
        for (int r = 0; r < n; r++)
        {
            double pred = 0;
            for (int i = 0; i < k; i++)
                pred += beta[i] * X[r, parentList[i]];
            double err = y[r] - pred;
            rss += err * err;
        }

        return -n * Math.Log(rss / n + 1e-10) - _penaltyDiscount * (k + 1) * Math.Log(n);
    }

    private double[] SolveLinearSystem(double[,] A, double[] b, int n)
    {
        // Add regularization
        for (int i = 0; i < n; i++)
            A[i, i] += 1e-6;

        // Gaussian elimination with partial pivoting
        var aug = new double[n, n + 1];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
                aug[i, j] = A[i, j];
            aug[i, n] = b[i];
        }

        for (int col = 0; col < n; col++)
        {
            int maxRow = col;
            for (int row = col + 1; row < n; row++)
                if (Math.Abs(aug[row, col]) > Math.Abs(aug[maxRow, col]))
                    maxRow = row;

            for (int j = 0; j <= n; j++)
                (aug[col, j], aug[maxRow, j]) = (aug[maxRow, j], aug[col, j]);

            if (Math.Abs(aug[col, col]) < 1e-10)
                continue;

            for (int row = col + 1; row < n; row++)
            {
                double factor = aug[row, col] / aug[col, col];
                for (int j = col; j <= n; j++)
                    aug[row, j] -= factor * aug[col, j];
            }
        }

        var x = new double[n];
        for (int i = n - 1; i >= 0; i--)
        {
            x[i] = aug[i, n];
            for (int j = i + 1; j < n; j++)
                x[i] -= aug[i, j] * x[j];
            x[i] /= (Math.Abs(aug[i, i]) > 1e-10 ? aug[i, i] : 1);
        }

        return x;
    }

    private double ComputeCorrelation(double[,] X, double[] y, int j, int n)
    {
        double xMean = 0, yMean = 0;
        for (int i = 0; i < n; i++) { xMean += X[i, j]; yMean += y[i]; }
        xMean /= n; yMean /= n;

        double sxy = 0, sxx = 0, syy = 0;
        for (int i = 0; i < n; i++)
        {
            double xd = X[i, j] - xMean;
            double yd = y[i] - yMean;
            sxy += xd * yd;
            sxx += xd * xd;
            syy += yd * yd;
        }
        return (sxx > 1e-10 && syy > 1e-10) ? sxy / Math.Sqrt(sxx * syy) : 0;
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
            throw new InvalidOperationException("GES_Selector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        double[] xCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] gram = ArrayPool<double>.Shared.Rent(p * p);
        double[] xty = ArrayPool<double>.Shared.Rent(p);
        double[] aug = ArrayPool<double>.Shared.Rent(p * (p + 1));
        double[] beta = ArrayPool<double>.Shared.Rent(p);
        int[] parents = ArrayPool<int>.Shared.Rent(p);
        int[] testParents = ArrayPool<int>.Shared.Rent(p);
        bool[] inParents = ArrayPool<bool>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double ySum = 0.0;

            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++)
                {
                    double yv = Unsafe.Add(ref tRef, r);
                    yVals[r] = yv;
                    ySum += yv;
                }
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    for (int r = 0; r < n; r++)
                        xCols[colOff + r] = Unsafe.Add(ref dRef, r * p + j);
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++)
                {
                    double yv = Unsafe.Add(ref tRef, r);
                    yVals[r] = yv;
                    ySum += yv;
                }
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    for (int r = 0; r < n; r++)
                        xCols[colOff + r] = Unsafe.Add(ref dRef, r * p + j);
                }
            }

            double yMean = ySum / n;
            double emptyRss = 0.0;
            for (int r = 0; r < n; r++) { double dy = yVals[r] - yMean; emptyRss += dy * dy; }

            // Precompute Gram X'X and X'y once
            for (int a = 0; a < p; a++)
            {
                int offA = a * n;
                double sxy = 0.0;
                for (int r = 0; r < n; r++) sxy += xCols[offA + r] * yVals[r];
                xty[a] = sxy;

                for (int b = a; b < p; b++)
                {
                    int offB = b * n;
                    double dot = 0.0;
                    for (int r = 0; r < n; r++) dot += xCols[offA + r] * xCols[offB + r];
                    gram[a * p + b] = dot;
                    gram[b * p + a] = dot;
                }
            }

            double logN = Math.Log(n);
            double emptyBic = -n * Math.Log(emptyRss / n + 1e-10) - _penaltyDiscount * logN;
            Array.Clear(inParents, 0, p);
            int parentCount = 0;
            double currentScore = emptyBic;

            // Forward phase
            bool improved = true;
            while (improved)
            {
                improved = false;
                int bestAdd = -1;
                double bestScore = currentScore;

                for (int j = 0; j < p; j++)
                {
                    if (inParents[j]) continue;
                    Array.Copy(parents, testParents, parentCount);
                    testParents[parentCount] = j;
                    double score = ComputeBicFromGram(gram, xty, xCols, yVals, testParents, parentCount + 1, p, n, logN, _penaltyDiscount, aug, beta);
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestAdd = j;
                    }
                }

                if (bestAdd >= 0)
                {
                    parents[parentCount++] = bestAdd;
                    inParents[bestAdd] = true;
                    currentScore = bestScore;
                    improved = true;
                }
            }

            // Backward phase
            improved = true;
            while (improved)
            {
                improved = false;
                int bestRemovePos = -1;
                double bestScore = currentScore;

                for (int idx = 0; idx < parentCount; idx++)
                {
                    int k = parentCount - 1;
                    double score;
                    if (k == 0)
                    {
                        score = emptyBic;
                    }
                    else
                    {
                        int w = 0;
                        for (int m = 0; m < parentCount; m++)
                            if (m != idx) testParents[w++] = parents[m];
                        score = ComputeBicFromGram(gram, xty, xCols, yVals, testParents, k, p, n, logN, _penaltyDiscount, aug, beta);
                    }

                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestRemovePos = idx;
                    }
                }

                if (bestRemovePos >= 0)
                {
                    inParents[parents[bestRemovePos]] = false;
                    for (int m = bestRemovePos + 1; m < parentCount; m++)
                        parents[m - 1] = parents[m];
                    parentCount--;
                    currentScore = bestScore;
                    improved = true;
                }
            }

            var causalScores = new double[p];
            for (int i = 0; i < parentCount; i++)
            {
                int j = parents[i];
                int colOff = j * n;
                double xMean = 0.0;
                for (int r = 0; r < n; r++) xMean += xCols[colOff + r];
                xMean /= n;
                double sxx = 0.0, sxy = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double xd = xCols[colOff + r] - xMean;
                    double yd = yVals[r] - yMean;
                    sxx += xd * xd;
                    sxy += xd * yd;
                }
                causalScores[j] = (sxx > 1e-10 && emptyRss > 1e-10) ? Math.Abs(sxy / Math.Sqrt(sxx * emptyRss)) : 0.0;
            }
            _causalScores = causalScores;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = new int[p];
            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, (a, b) =>
            {
                int cmp = causalScores[b].CompareTo(causalScores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });
            var selected = new int[numToSelect];
            Array.Copy(order, selected, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(gram);
            ArrayPool<double>.Shared.Return(xty);
            ArrayPool<double>.Shared.Return(aug);
            ArrayPool<double>.Shared.Return(beta);
            ArrayPool<int>.Shared.Return(parents);
            ArrayPool<int>.Shared.Return(testParents);
            ArrayPool<bool>.Shared.Return(inParents);
        }
    }

    private static double ComputeBicFromGram(
        double[] gram, double[] xty, double[] xCols, double[] yVals, int[] subset, int k, int p, int n, double logN, double penaltyDiscount,
        double[] aug, double[] beta)
    {
        int stride = k + 1;
        for (int i = 0; i < k; i++)
        {
            int fi = subset[i];
            int rowOff = i * stride;
            int gRow = fi * p;
            for (int j = 0; j < k; j++)
                aug[rowOff + j] = gram[gRow + subset[j]];
            aug[rowOff + i] += 1e-6;
            aug[rowOff + k] = xty[fi];
        }

        for (int col = 0; col < k; col++)
        {
            int maxRow = col;
            double maxAbs = Math.Abs(aug[col * stride + col]);
            for (int row = col + 1; row < k; row++)
            {
                double v = Math.Abs(aug[row * stride + col]);
                if (v > maxAbs) { maxAbs = v; maxRow = row; }
            }

            if (maxRow != col)
            {
                int r1 = col * stride, r2 = maxRow * stride;
                for (int j = 0; j <= k; j++)
                {
                    double tmp = aug[r1 + j];
                    aug[r1 + j] = aug[r2 + j];
                    aug[r2 + j] = tmp;
                }
            }

            double diag = aug[col * stride + col];
            if (Math.Abs(diag) < 1e-10)
                continue;

            for (int row = col + 1; row < k; row++)
            {
                double factor = aug[row * stride + col] / diag;
                int rOff = row * stride, cOff = col * stride;
                for (int j = col; j <= k; j++)
                    aug[rOff + j] -= factor * aug[cOff + j];
            }
        }

        for (int i = k - 1; i >= 0; i--)
        {
            int rOff = i * stride;
            double s = aug[rOff + k];
            for (int j = i + 1; j < k; j++)
                s -= aug[rOff + j] * beta[j];
            double diag = aug[rOff + i];
            beta[i] = Math.Abs(diag) > 1e-10 ? s / diag : s;
        }

        double rss = 0.0;
        for (int r = 0; r < n; r++)
        {
            double pred = 0.0;
            for (int i = 0; i < k; i++)
                pred += beta[i] * xCols[subset[i] * n + r];
            double err = yVals[r] - pred;
            rss += err * err;
        }

        return -n * Math.Log(rss / n + 1e-10) - penaltyDiscount * (k + 1) * logN;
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
        throw new NotSupportedException("GES_Selector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GES_Selector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return [];

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
