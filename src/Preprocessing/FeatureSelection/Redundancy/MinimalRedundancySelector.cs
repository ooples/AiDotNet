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
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Redundancy;

/// <summary>
/// Minimal Redundancy Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features that minimize redundancy among selected features while
/// maximizing relevance to the target (mRMR-like approach).
/// </para>
/// <para><b>For Beginners:</b> When features are highly correlated with each
/// other, they provide similar information. This selector picks features that
/// are different from each other while still being useful for prediction.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MinimalRedundancySelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _mrmrScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? MRMRScores => _mrmrScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public MinimalRedundancySelector(
        int nFeaturesToSelect = 10,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "MinimalRedundancySelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if ((typeof(T) == typeof(double) || typeof(T) == typeof(float)) &&
            Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null && n > 0 && p > 0)
        {
            FitCpuDirect(data, target, n, p);
            return;
        }

        var engine = Engine;
        var x = Tensor<T>.FromMatrix(data);

        // Relevance |corr(feature, target)| and redundancy |corr(feature, feature)|
        var relevance = engine.TensorAbs(engine.Reshape(
            FeatureSelectionTensorOps.ColumnCorrelations(x, engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 })), new[] { p }));
        var correlation = engine.TensorAbs(FeatureSelectionTensorOps.ColumnCorrelations(x, x));

        // Greedy mRMR selection; ties go to the lowest feature index
        var selected = new List<int>();
        var mrmrScores = new Tensor<T>(new[] { p });
        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        if (p > 0)
        {
            // First feature: highest relevance
            int firstFeature = PreprocessingTensorOps.StableOrder(relevance, descending: true)[0];
            selected.Add(firstFeature);
            var chosen = FeatureSelectionTensorOps.OneHot<T>(firstFeature, p);
            mrmrScores = engine.TensorMultiply(chosen, relevance);
            var remaining = PreprocessingTensorOps.OneMinus(chosen);
            var redundancySum = engine.Reshape(engine.TensorSlice(correlation, new[] { 0, firstFeature }, new[] { p, 1 }), new[] { p });

            // Subsequent features: maximize relevance - mean redundancy with the selected features
            while (selected.Count < numToSelect)
            {
                var score = engine.TensorSubtract(relevance, engine.TensorDivideScalar(redundancySum, FeatureSelectionTensorOps.Count<T>(selected.Count)));
                var best = FeatureSelectionTensorOps.TopKWhere(score, remaining, 1);
                if (best.Length == 0)
                    break;

                int bestFeature = best[0];
                selected.Add(bestFeature);
                chosen = FeatureSelectionTensorOps.OneHot<T>(bestFeature, p);
                mrmrScores = engine.TensorAdd(mrmrScores, engine.TensorMultiply(chosen, score));
                remaining = engine.TensorSubtract(remaining, chosen);
                redundancySum = engine.TensorAdd(
                    redundancySum, engine.Reshape(engine.TensorSlice(correlation, new[] { 0, bestFeature }, new[] { p, 1 }), new[] { p }));
            }
        }

        _mrmrScores = mrmrScores.ToVector();
        _selectedIndices = selected.OrderBy(index => index).ToArray();

        IsFitted = true;
    }

    private void FitCpuDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] yCentered = ArrayPool<double>.Shared.Rent(n);
        double[] xUnitCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] xNorms = ArrayPool<double>.Shared.Rent(p);
        double[] relevance = ArrayPool<double>.Shared.Rent(p);
        double[] redundancySum = ArrayPool<double>.Shared.Rent(p);
        double[] mrmrOut = ArrayPool<double>.Shared.Rent(p);
        bool[] chosen = ArrayPool<bool>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;
            double yMean = 0.0;

            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    yMean += Unsafe.Add(ref yRef, i);
                yMean *= invN;

                double ySumSq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref yRef, i) - yMean;
                    yCentered[i] = dy;
                    ySumSq += dy * dy;
                }

                double yNorm = Math.Sqrt(ySumSq);
                double invYNorm = yNorm > 0.0 ? 1.0 / yNorm : 0.0;
                for (int i = 0; i < n; i++)
                    yCentered[i] *= invYNorm;

                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double mean = 0.0;
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        mean += Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }
                    mean *= invN;

                    int colBase = j * n;
                    double sumSq = 0.0;
                    double dotY = 0.0;
                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref xRef, idx) - mean;
                        xUnitCols[colBase + i] = dx;
                        sumSq += dx * dx;
                        dotY += dx * yCentered[i];
                        idx += p;
                    }

                    double norm = Math.Sqrt(sumSq);
                    xNorms[j] = norm;
                    if (norm > 0.0)
                    {
                        double invNorm = 1.0 / norm;
                        for (int i = 0; i < n; i++)
                            xUnitCols[colBase + i] *= invNorm;
                    }

                    relevance[j] = (norm * yNorm > 1e-10) ? Math.Abs(dotY / norm) : 0.0;
                    redundancySum[j] = 0.0;
                    mrmrOut[j] = 0.0;
                    chosen[j] = false;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    yMean += Unsafe.Add(ref yRef, i);
                yMean *= invN;

                double ySumSq = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref yRef, i) - yMean;
                    yCentered[i] = dy;
                    ySumSq += dy * dy;
                }

                double yNorm = Math.Sqrt(ySumSq);
                double invYNorm = yNorm > 0.0 ? 1.0 / yNorm : 0.0;
                for (int i = 0; i < n; i++)
                    yCentered[i] *= invYNorm;

                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double mean = 0.0;
                    int idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        mean += Unsafe.Add(ref xRef, idx);
                        idx += p;
                    }
                    mean *= invN;

                    int colBase = j * n;
                    double sumSq = 0.0;
                    double dotY = 0.0;
                    idx = j;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref xRef, idx) - mean;
                        xUnitCols[colBase + i] = dx;
                        sumSq += dx * dx;
                        dotY += dx * yCentered[i];
                        idx += p;
                    }

                    double norm = Math.Sqrt(sumSq);
                    xNorms[j] = norm;
                    if (norm > 0.0)
                    {
                        double invNorm = 1.0 / norm;
                        for (int i = 0; i < n; i++)
                            xUnitCols[colBase + i] *= invNorm;
                    }

                    relevance[j] = (norm * yNorm > 1e-10) ? Math.Abs(dotY / norm) : 0.0;
                    redundancySum[j] = 0.0;
                    mrmrOut[j] = 0.0;
                    chosen[j] = false;
                }
            }

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            var selectedArr = new int[numToSelect];

            int firstFeature = 0;
            double bestRel = relevance[0];
            for (int j = 1; j < p; j++)
            {
                if (relevance[j] > bestRel)
                {
                    bestRel = relevance[j];
                    firstFeature = j;
                }
            }

            selectedArr[0] = firstFeature;
            chosen[firstFeature] = true;
            mrmrOut[firstFeature] = bestRel;

            int lastSelected = firstFeature;
            for (int step = 1; step < numToSelect; step++)
            {
                // Lazy pairwise |corr(x_j, x_lastSelected)| only for remaining unchosen features
                double lastNorm = xNorms[lastSelected];
                if (lastNorm > 0.0)
                {
                    int lastBase = lastSelected * n;
                    for (int j = 0; j < p; j++)
                    {
                        if (chosen[j])
                            continue;
                        if (xNorms[j] * lastNorm <= 1e-10)
                            continue;

                        int jBase = j * n;
                        double dot = 0.0;
                        for (int i = 0; i < n; i++)
                            dot += xUnitCols[jBase + i] * xUnitCols[lastBase + i];
                        redundancySum[j] += Math.Abs(dot);
                    }
                }

                double invCount = 1.0 / step;
                int bestFeature = -1;
                double bestScore = double.NegativeInfinity;
                for (int j = 0; j < p; j++)
                {
                    if (chosen[j])
                        continue;

                    double sc = relevance[j] - redundancySum[j] * invCount;
                    if (bestFeature < 0 || sc > bestScore)
                    {
                        bestScore = sc;
                        bestFeature = j;
                    }
                }

                if (bestFeature < 0)
                    break;

                selectedArr[step] = bestFeature;
                chosen[bestFeature] = true;
                mrmrOut[bestFeature] = bestScore;
                lastSelected = bestFeature;
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dstRef, j) = mrmrOut[j];
            }
            else
            {
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dstRef, j) = (float)mrmrOut[j];
            }

            Array.Sort(selectedArr);
            _mrmrScores = scoreVec;
            _selectedIndices = selectedArr;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(xUnitCols);
            ArrayPool<double>.Shared.Return(xNorms);
            ArrayPool<double>.Shared.Return(relevance);
            ArrayPool<double>.Shared.Return(redundancySum);
            ArrayPool<double>.Shared.Return(mrmrOut);
            ArrayPool<bool>.Shared.Return(chosen);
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
            throw new InvalidOperationException("MinimalRedundancySelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, dstCols);
            if (rows == 0 || dstCols == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            int[] cols = _selectedIndices;

            for (int i = 0; i < rows; i++)
            {
                int srcRow = i * srcCols;
                int dstRow = i * dstCols;
                for (int j = 0; j < dstCols; j++)
                    dstSpan[dstRow + j] = srcSpan[srcRow + cols[j]];
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MinimalRedundancySelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("MinimalRedundancySelector has not been fitted.");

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
