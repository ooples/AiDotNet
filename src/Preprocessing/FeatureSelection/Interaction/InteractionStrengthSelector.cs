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

namespace AiDotNet.Preprocessing.FeatureSelection.Interaction;

/// <summary>
/// Interaction Strength based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features based on their interaction strength with other features
/// in predicting the target.
/// </para>
/// <para><b>For Beginners:</b> Some features are more useful when combined with
/// others (like age and income together predicting spending). This selector
/// finds features that interact strongly with others.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class InteractionStrengthSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _topInteractions;

    private Vector<T>? _interactionScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int TopInteractions => _topInteractions;
    public Vector<T>? InteractionScores => _interactionScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public InteractionStrengthSelector(
        int nFeaturesToSelect = 10,
        int topInteractions = 5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _topInteractions = topInteractions;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "InteractionStrengthSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;
        if (n == 0 && p > 1)
            throw new InvalidOperationException("Sequence contains no elements");

        if (TryFitDirectCpu(data, target, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var y = engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 });

        // Standardize features (population std; a constant column is only centred)
        var centered = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var std = FeatureSelectionTensorOps.CenteredColumnStd(centered);
        var safeStd = engine.TensorWhere(engine.TensorLessThan(std, NumOps.FromDouble(1e-10)), PreprocessingTensorOps.Filled(new[] { p }, NumOps.One), std);
        var X = engine.TensorDivide(centered, engine.Reshape(safeStd, new[] { 1, p }));

        // Individual |correlations| with the target, as a [1, p] row
        var individual = engine.Reshape(engine.TensorAbs(FeatureSelectionTensorOps.ColumnCorrelations(X, y)), new[] { 1, p });

        // For each feature j1, how much each product term X_j1 * X_j2 correlates with the target beyond
        // the stronger of the two individual correlations
        var boostRows = new Tensor<T>[p];
        for (int j1 = 0; j1 < p; j1++)
        {
            var column = engine.TensorSlice(X, new[] { 0, j1 }, new[] { n, 1 });
            var products = engine.TensorMultiply(X, engine.TensorBroadcastTo(column, new[] { n, p }));
            var interactionCorr = engine.Reshape(engine.TensorAbs(FeatureSelectionTensorOps.ColumnCorrelations(products, y)), new[] { 1, p });
            var own = engine.TensorBroadcastTo(engine.TensorSlice(individual, new[] { 0, j1 }, new[] { 1, 1 }), new[] { 1, p });
            boostRows[j1] = engine.TensorSubtract(interactionCorr, engine.TensorMax(individual, own));
        }

        // Feature score = sum of its top positive interaction boosts (the feature itself excluded)
        var scores = new Tensor<T>(new[] { p });
        int top = Math.Min(_topInteractions, p);
        if (p > 0 && top > 0)
        {
            var boosts = engine.TensorMax(engine.TensorConcatenate(boostRows, 0), NumOps.Zero);
            boosts = engine.TensorMultiply(boosts, PreprocessingTensorOps.OneMinus(engine.TensorEye<T>(p)));
            var largest = engine.TensorTopK(boosts, top, 1, out _);
            scores = engine.ReduceSum(largest, new[] { 1 }, false);
        }

        _interactionScores = scores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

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
        int top = Math.Min(_topInteractions, p);
        if (top <= 0 || p <= 1)
        {
            scoresArr.Clear();
            _interactionScores = scoresVec;
            _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
            return true;
        }

        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        double[] xStd = ArrayPool<double>.Shared.Rent(p * n);
        double[] yc = ArrayPool<double>.Shared.Rent(n);
        double[] prod = ArrayPool<double>.Shared.Rent(n);
        double[] indiv = ArrayPool<double>.Shared.Rent(p);
        double[] boosts = ArrayPool<double>.Shared.Rent(p * p);
        double invN = 1.0 / n;

        try
        {
            double ySum = 0.0;
            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++) ySum += Unsafe.Add(ref tRef, i);
                double yMean = ySum * invN;
                double syy = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref tRef, i) - yMean;
                    yc[i] = dy;
                    syy += dy * dy;
                }

                double sqrtSyy = Math.Sqrt(syy);
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double xSum = 0.0;
                    for (int i = 0; i < n; i++) xSum += Unsafe.Add(ref dRef, i * p + j);
                    double xMean = xSum * invN;
                    double ss = 0.0;
                    int colBase = j * n;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dRef, i * p + j) - xMean;
                        xStd[colBase + i] = dx;
                        ss += dx * dx;
                    }

                    double std = Math.Sqrt(ss * invN);
                    if (std >= 1e-10)
                    {
                        double invStd = 1.0 / std;
                        double sxx = 0.0;
                        double sxy = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double xv = xStd[colBase + i] * invStd;
                            xStd[colBase + i] = xv;
                            sxx += xv * xv;
                            sxy += xv * yc[i];
                        }

                        double denom = Math.Sqrt(sxx * syy);
                        indiv[j] = denom > 1e-10 ? Math.Abs(sxy / denom) : 0.0;
                    }
                    else
                    {
                        double sxy = 0.0;
                        for (int i = 0; i < n; i++) sxy += xStd[colBase + i] * yc[i];
                        double denom = Math.Sqrt(ss * syy);
                        indiv[j] = denom > 1e-10 ? Math.Abs(sxy / denom) : 0.0;
                    }
                }

                Array.Clear(boosts, 0, p * p);
                if (sqrtSyy > 0.0)
                {
                    for (int j1 = 0; j1 < p - 1; j1++)
                    {
                        int base1 = j1 * n;
                        double i1 = indiv[j1];
                        for (int j2 = j1 + 1; j2 < p; j2++)
                        {
                            int base2 = j2 * n;
                            double pSum = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double pv = xStd[base1 + i] * xStd[base2 + i];
                                prod[i] = pv;
                                pSum += pv;
                            }

                            double pMean = pSum * invN;
                            double spp = 0.0;
                            double spy = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double dp = prod[i] - pMean;
                                spp += dp * dp;
                                spy += dp * yc[i];
                            }

                            double denom = Math.Sqrt(spp * syy);
                            double corr = denom > 1e-10 ? Math.Abs(spy / denom) : 0.0;
                            double maxIndiv = i1 > indiv[j2] ? i1 : indiv[j2];
                            double b = corr - maxIndiv;
                            if (b > 0.0)
                            {
                                boosts[j1 * p + j2] = b;
                                boosts[j2 * p + j1] = b;
                            }
                        }
                    }
                }

                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));
                for (int j = 0; j < p; j++)
                {
                    int rowBase = j * p;
                    Array.Sort(boosts, rowBase, p);
                    double sum = 0.0;
                    for (int k = 0; k < top; k++)
                    {
                        sum += boosts[rowBase + p - 1 - k];
                    }

                    Unsafe.Add(ref sRef, j) = sum;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++) ySum += Unsafe.Add(ref tRef, i);
                double yMean = ySum * invN;
                double syy = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref tRef, i) - yMean;
                    yc[i] = dy;
                    syy += dy * dy;
                }

                double sqrtSyy = Math.Sqrt(syy);
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double xSum = 0.0;
                    for (int i = 0; i < n; i++) xSum += Unsafe.Add(ref dRef, i * p + j);
                    double xMean = xSum * invN;
                    double ss = 0.0;
                    int colBase = j * n;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dRef, i * p + j) - xMean;
                        xStd[colBase + i] = dx;
                        ss += dx * dx;
                    }

                    double std = Math.Sqrt(ss * invN);
                    if (std >= 1e-10)
                    {
                        double invStd = 1.0 / std;
                        double sxx = 0.0;
                        double sxy = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double xv = xStd[colBase + i] * invStd;
                            xStd[colBase + i] = xv;
                            sxx += xv * xv;
                            sxy += xv * yc[i];
                        }

                        double denom = Math.Sqrt(sxx * syy);
                        indiv[j] = denom > 1e-10 ? Math.Abs(sxy / denom) : 0.0;
                    }
                    else
                    {
                        double sxy = 0.0;
                        for (int i = 0; i < n; i++) sxy += xStd[colBase + i] * yc[i];
                        double denom = Math.Sqrt(ss * syy);
                        indiv[j] = denom > 1e-10 ? Math.Abs(sxy / denom) : 0.0;
                    }
                }

                Array.Clear(boosts, 0, p * p);
                if (sqrtSyy > 0.0)
                {
                    for (int j1 = 0; j1 < p - 1; j1++)
                    {
                        int base1 = j1 * n;
                        double i1 = indiv[j1];
                        for (int j2 = j1 + 1; j2 < p; j2++)
                        {
                            int base2 = j2 * n;
                            double pSum = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double pv = xStd[base1 + i] * xStd[base2 + i];
                                prod[i] = pv;
                                pSum += pv;
                            }

                            double pMean = pSum * invN;
                            double spp = 0.0;
                            double spy = 0.0;
                            for (int i = 0; i < n; i++)
                            {
                                double dp = prod[i] - pMean;
                                spp += dp * dp;
                                spy += dp * yc[i];
                            }

                            double denom = Math.Sqrt(spp * syy);
                            double corr = denom > 1e-10 ? Math.Abs(spy / denom) : 0.0;
                            double maxIndiv = i1 > indiv[j2] ? i1 : indiv[j2];
                            double b = corr - maxIndiv;
                            if (b > 0.0)
                            {
                                boosts[j1 * p + j2] = b;
                                boosts[j2 * p + j1] = b;
                            }
                        }
                    }
                }

                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));
                for (int j = 0; j < p; j++)
                {
                    int rowBase = j * p;
                    Array.Sort(boosts, rowBase, p);
                    double sum = 0.0;
                    for (int k = 0; k < top; k++)
                    {
                        sum += boosts[rowBase + p - 1 - k];
                    }

                    Unsafe.Add(ref sRef, j) = (float)sum;
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xStd);
            ArrayPool<double>.Shared.Return(yc);
            ArrayPool<double>.Shared.Return(prod);
            ArrayPool<double>.Shared.Return(indiv);
            ArrayPool<double>.Shared.Return(boosts);
        }

        _interactionScores = scoresVec;
        _selectedIndices = SelectTopKDirect(scoresVec, Math.Min(_nFeaturesToSelect, p));
        return true;
    }

    private static int[] SelectTopKDirect(Vector<T> scores, int k)
    {
        int p = scores.Length;
        if (k <= 0 || p == 0)
        {
            return Array.Empty<int>();
        }

        var idx = ArrayPool<int>.Shared.Rent(p);
        var vals = ArrayPool<double>.Shared.Rent(p);
        try
        {
            var span = scores.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < p; i++)
                {
                    idx[i] = i;
                    vals[i] = Unsafe.Add(ref sRef, i);
                }
            }

            Array.Sort(idx, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = vals[b].CompareTo(vals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var result = new int[k];
            Array.Copy(idx, 0, result, 0, k);
            Array.Sort(result);
            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idx);
            ArrayPool<double>.Shared.Return(vals);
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
            throw new InvalidOperationException("InteractionStrengthSelector has not been fitted.");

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
        throw new NotSupportedException("InteractionStrengthSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("InteractionStrengthSelector has not been fitted.");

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
