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

namespace AiDotNet.Preprocessing.FeatureSelection;

/// <summary>
/// Mode options for GenericUnivariateSelect.
/// </summary>
public enum SelectionMode
{
    /// <summary>Select top k features by score.</summary>
    KBest,
    /// <summary>Select top percentile of features by score.</summary>
    Percentile,
    /// <summary>Select features with p-value below alpha threshold.</summary>
    FPR,
    /// <summary>Select features with false discovery rate below alpha.</summary>
    FDR,
    /// <summary>Select features controlling family-wise error rate.</summary>
    FWE
}

/// <summary>
/// Generic univariate feature selector with configurable selection mode.
/// </summary>
/// <remarks>
/// <para>
/// GenericUnivariateSelect is a flexible feature selector that can operate in different
/// modes: k-best, percentile, FPR (false positive rate), FDR (false discovery rate),
/// or FWE (family-wise error rate). This provides a unified interface for various
/// univariate selection strategies.
/// </para>
/// <para><b>For Beginners:</b> This is like a Swiss Army knife for feature selection.
/// Instead of using different classes for different strategies, you pick a mode:
/// - KBest: "Give me the top 10 features"
/// - Percentile: "Give me the top 10% of features"
/// - FPR/FDR/FWE: "Give me features with statistical significance below 0.05"
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class GenericUnivariateSelect<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>
{
    private readonly SelectionMode _mode;
    private readonly double _param;
    private readonly Func<Matrix<T>, Vector<T>, (Vector<T> Scores, Vector<T> PValues)>? _scoreFunc;
    private readonly UnivariateScoreFunction _defaultScoreFunc;

    private Vector<T>? _scores;
    private Vector<T>? _pValues;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public SelectionMode Mode => _mode;
    public double Param => _param;
    public Vector<T>? Scores => _scores;
    public Vector<T>? PValues => _pValues;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public GenericUnivariateSelect(
        SelectionMode mode = SelectionMode.KBest,
        double param = 10.0,
        Func<Matrix<T>, Vector<T>, (Vector<T> Scores, Vector<T> PValues)>? scoreFunc = null,
        UnivariateScoreFunction defaultScoreFunc = UnivariateScoreFunction.FClassif,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _mode = mode;
        _param = param;
        _scoreFunc = scoreFunc;
        _defaultScoreFunc = defaultScoreFunc;

        ValidateParameters();
    }

    private void ValidateParameters()
    {
        if (!Enum.IsDefined(typeof(UnivariateScoreFunction), _defaultScoreFunc))
            throw new ArgumentException(
                $"Unknown univariate score function {_defaultScoreFunc}.", "defaultScoreFunc");

        // FPR, FDR and FWE threshold p-values; mutual information is a score without a test distribution
        // (scikit-learn's mutual_info_classif returns no p-values), so it cannot drive them.
        bool needsPValues = _mode == SelectionMode.FPR || _mode == SelectionMode.FDR || _mode == SelectionMode.FWE;
        if (needsPValues && _scoreFunc is null && !ProducesPValues(_defaultScoreFunc))
            throw new ArgumentException(
                $"{_defaultScoreFunc} produces no p-values, so it cannot be used with {_mode} mode. " +
                "Use FClassif, FRegression or Chi2, or pass a custom scoreFunc that returns p-values.",
                "defaultScoreFunc");

        switch (_mode)
        {
            case SelectionMode.KBest:
                if (_param < 1)
                    throw new ArgumentException("k must be at least 1 for KBest mode.");
                break;
            case SelectionMode.Percentile:
                if (_param <= 0 || _param > 100)
                    throw new ArgumentException("Percentile must be in (0, 100].");
                break;
            case SelectionMode.FPR:
            case SelectionMode.FDR:
            case SelectionMode.FWE:
                if (_param <= 0 || _param > 1)
                    throw new ArgumentException("Alpha must be in (0, 1] for statistical tests.");
                break;
        }
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "GenericUnivariateSelect requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        // Compute scores and p-values
        if (_scoreFunc != null)
        {
            var result = _scoreFunc(data, target);
            _scores = result.Scores;
            _pValues = result.PValues;
        }
        else
        {
            (_scores, _pValues) = _defaultScoreFunc switch
            {
                UnivariateScoreFunction.FClassif => ComputeFClassif(data, target, n),
                UnivariateScoreFunction.FRegression => ComputeFRegression(data, target, n),
                UnivariateScoreFunction.Chi2 => ComputeChi2(data, target),
                UnivariateScoreFunction.MutualInfoClassif => ComputeMutualInfoClassif(data, target),
                _ => throw new ArgumentException($"Unknown univariate score function {_defaultScoreFunc}.")
            };
        }

        // Select features based on mode
        _selectedIndices = _mode switch
        {
            SelectionMode.KBest => SelectKBest(p),
            SelectionMode.Percentile => SelectPercentile(p),
            SelectionMode.FPR => SelectFPR(),
            SelectionMode.FDR => SelectFDR(p),
            SelectionMode.FWE => SelectFWE(p),
            _ => SelectKBest(p)
        };

        IsFitted = true;
    }

    private int[] SelectKBest(int p)
    {
        var scores = _scores ?? throw new InvalidOperationException("_scores has not been initialized.");
        int k = Math.Min((int)_param, p);
        if (IsDirectCpuSupported())
        {
            return SelectTopKDirect(scores, k);
        }

        return PreprocessingTensorOps.TopKIndicesSorted(FilterStatisticTensorOps.AsTensor(scores), k);
    }

    private int[] SelectPercentile(int p)
    {
        var scores = _scores ?? throw new InvalidOperationException("_scores has not been initialized.");
        int numToSelect = Math.Max(1, (int)Math.Ceiling(p * _param / 100.0));
        if (IsDirectCpuSupported())
        {
            return SelectTopKDirect(scores, Math.Min(numToSelect, p));
        }

        return PreprocessingTensorOps.TopKIndicesSorted(FilterStatisticTensorOps.AsTensor(scores), numToSelect);
    }

    private int[] SelectFPR()
    {
        if (_pValues is null || _pValues.Length == 0)
            return [0];

        if (IsDirectCpuSupported())
        {
            return BelowOrBestDirect(_pValues, _param);
        }

        // Select features with p-value below alpha
        return BelowOrBest(FilterStatisticTensorOps.AsTensor(_pValues), _param);
    }

    private int[] SelectFDR(int p)
    {
        if (_pValues is null || _pValues.Length == 0)
            return [0];

        if (IsDirectCpuSupported())
        {
            return SelectFDRDirect(_pValues, p);
        }

        // Benjamini-Hochberg step-up procedure (scikit-learn SelectFdr): with the p-values sorted ascending,
        // find the largest rank i with p_(i) <= i * alpha / p and keep every feature ranked at or before it.
        // A NaN p-value sorts last and never passes, so it is never kept (scikit-learn's np.sort does the same).
        var engine = Engine;
        var pValues = FilterStatisticTensorOps.AsTensor(_pValues);
        int count = pValues.Length;
        var order = PreprocessingTensorOps.StableOrder(pValues, descending: false);
        var sorted = engine.TensorIndexSelect(pValues, new Tensor<int>((int[])order.Clone(), new[] { count }), 0);
        var thresholds = engine.TensorDivideScalar(
            engine.TensorMultiplyScalar(engine.TensorArange<T>(1, count + 1, 1), NumOps.FromDouble(_param)),
            NumOps.FromDouble(p));
        var passing = FilterStatisticTensorOps.MaskPositions(engine.TensorLessEqual(sorted, thresholds));

        if (passing.Length == 0)
            return BestUnlessNaN(pValues, order[0]);

        var selected = order.Take(passing[passing.Length - 1] + 1).ToArray();
        Array.Sort(selected);
        return selected;
    }

    private int[] SelectFWE(int p)
    {
        if (_pValues is null || _pValues.Length == 0)
            return [0];

        if (IsDirectCpuSupported())
        {
            return BelowOrBestDirect(_pValues, _param / p);
        }

        // Bonferroni correction for FWE control
        return BelowOrBest(FilterStatisticTensorOps.AsTensor(_pValues), _param / p);
    }

    private bool IsDirectCpuSupported() =>
        Engine.GetType() == typeof(CpuEngine) &&
        !GraphMode.IsActive &&
        GradientTape<T>.Current is null &&
        (typeof(T) == typeof(double) || typeof(T) == typeof(float));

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
                double va = vals[a];
                double vb = vals[b];
                bool aNan = double.IsNaN(va);
                bool bNan = double.IsNaN(vb);
                if (aNan != bNan) return aNan ? 1 : -1;
                int cmp = vb.CompareTo(va);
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

    private static int[] BelowOrBestDirect(Vector<T> pValues, double threshold)
    {
        int count = pValues.Length;
        int[] buf = ArrayPool<int>.Shared.Rent(count);
        try
        {
            int nSel = 0;
            int bestIdx = 0;
            double bestVal = double.NaN;
            var span = pValues.AsSpan();

            if (typeof(T) == typeof(double))
            {
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < count; i++)
                {
                    double v = Unsafe.Add(ref pRef, i);
                    if (v < threshold)
                    {
                        buf[nSel++] = i;
                    }

                    if (!double.IsNaN(v) && (double.IsNaN(bestVal) || v < bestVal))
                    {
                        bestVal = v;
                        bestIdx = i;
                    }
                }
            }
            else
            {
                float thrF = (float)threshold;
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < count; i++)
                {
                    float v = Unsafe.Add(ref pRef, i);
                    if (v < thrF)
                    {
                        buf[nSel++] = i;
                    }

                    if (!float.IsNaN(v) && (double.IsNaN(bestVal) || v < bestVal))
                    {
                        bestVal = v;
                        bestIdx = i;
                    }
                }
            }

            if (nSel > 0)
            {
                var result = new int[nSel];
                Array.Copy(buf, 0, result, 0, nSel);
                return result;
            }

            return double.IsNaN(bestVal) ? Array.Empty<int>() : new[] { bestIdx };
        }
        finally
        {
            ArrayPool<int>.Shared.Return(buf);
        }
    }

    private int[] SelectFDRDirect(Vector<T> pValues, int p)
    {
        int count = pValues.Length;
        int[] order = ArrayPool<int>.Shared.Rent(count);
        double[] vals = ArrayPool<double>.Shared.Rent(count);
        try
        {
            var span = pValues.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < count; i++)
                {
                    order[i] = i;
                    vals[i] = Unsafe.Add(ref pRef, i);
                }
            }
            else
            {
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                for (int i = 0; i < count; i++)
                {
                    order[i] = i;
                    vals[i] = Unsafe.Add(ref pRef, i);
                }
            }

            Array.Sort(order, 0, count, Comparer<int>.Create((a, b) =>
            {
                double va = vals[a];
                double vb = vals[b];
                bool aNan = double.IsNaN(va);
                bool bNan = double.IsNaN(vb);
                if (aNan != bNan) return aNan ? 1 : -1;
                int cmp = va.CompareTo(vb);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            int lastPass = -1;
            double alphaOverP = _param / p;
            for (int i = 0; i < count; i++)
            {
                double v = vals[order[i]];
                if (!double.IsNaN(v) && v <= (i + 1) * alphaOverP)
                {
                    lastPass = i;
                }
            }

            if (lastPass < 0)
            {
                int best = order[0];
                return double.IsNaN(vals[best]) ? Array.Empty<int>() : new[] { best };
            }

            var selected = new int[lastPass + 1];
            Array.Copy(order, 0, selected, 0, lastPass + 1);
            Array.Sort(selected);
            return selected;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<double>.Shared.Return(vals);
        }
    }

    // The features whose p-value is below the threshold, or the one with the lowest p-value when none is.
    // NaN compares false against the threshold and orders last, so a NaN p-value is never selected.
    private int[] BelowOrBest(Tensor<T> pValues, double threshold)
    {
        var selected = FilterStatisticTensorOps.MaskPositions(Engine.TensorLessThan(pValues, NumOps.FromDouble(threshold)));
        return selected.Length > 0 ? selected : BestUnlessNaN(pValues, FilterStatisticTensorOps.FirstArgMin(pValues));
    }

    // The fallback "best feature" when nothing passes the test; empty when even the best p-value is NaN
    // (every p-value is NaN), since a NaN p-value carries no evidence for selecting the feature.
    private int[] BestUnlessNaN(Tensor<T> pValues, int best) =>
        NumOps.IsNaN(pValues[best]) ? Array.Empty<int>() : new[] { best };

    // Whether the built-in scorer comes with a p-value per feature.
    private static bool ProducesPValues(UnivariateScoreFunction scoreFunction) =>
        scoreFunction != UnivariateScoreFunction.MutualInfoClassif;

    private static (Vector<T> Scores, Vector<T>? PValues) ComputeChi2(Matrix<T> data, Vector<T> target)
    {
        var scores = SelectorTensorOps.Chi2(Tensor<T>.FromMatrix(data), target, out var pValues);
        return (scores.ToVector(), pValues.ToVector());
    }

    private static (Vector<T> Scores, Vector<T>? PValues) ComputeMutualInfoClassif(Matrix<T> data, Vector<T> target) =>
        (SelectorTensorOps.MutualInfoClassif(Tensor<T>.FromMatrix(data), target).ToVector(), null);

    private (Vector<T> Scores, Vector<T>? PValues) ComputeFClassif(Matrix<T> data, Vector<T> target, int n)
    {
        int p = data.Columns;
        if (IsDirectCpuSupported() && n > 0 && p > 0)
        {
            return ComputeFClassifDirect(data, target, n, p);
        }

        var engine = Engine;
        var classIndex = FilterStatisticTensorOps.ClassIndex(target, out int k);

        // One-way ANOVA sums of squares of every feature across the classes
        var (ssb, ssw) = FilterStatisticTensorOps.AnovaSums(
            FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.ClassOneHot<T>(classIndex, k));
        var msb = engine.TensorDivideScalar(ssb, NumOps.FromDouble(Math.Max(1, k - 1)));
        var msw = engine.TensorDivideScalar(ssw, NumOps.FromDouble(Math.Max(1, n - k)));

        // F = MSB / MSW; a feature with no within-class scatter whose class means differ separates the
        // classes perfectly and scores +inf (scikit-learn f_classif), a constant feature scores 0
        var scores = FilterStatisticTensorOps.SeparationAwareRatio(msb, msw, 1e-10);
        return (scores.ToVector(), FPValues(scores, k - 1, n - k));
    }

    private (Vector<T> Scores, Vector<T>? PValues) ComputeFClassifDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        int[] classIdx = ArrayPool<int>.Shared.Rent(n);
        var classMap = new Dictionary<double, int>();
        int k = 0;

        try
        {
            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double tv = Unsafe.Add(ref tRef, i);
                    if (!classMap.TryGetValue(tv, out int c))
                    {
                        c = k++;
                        classMap.Add(tv, c);
                    }

                    classIdx[i] = c;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    double tv = Unsafe.Add(ref tRef, i);
                    if (!classMap.TryGetValue(tv, out int c))
                    {
                        c = k++;
                        classMap.Add(tv, c);
                    }

                    classIdx[i] = c;
                }
            }

            int[] classCounts = ArrayPool<int>.Shared.Rent(Math.Max(1, k));
            double[] classSums = ArrayPool<double>.Shared.Rent(Math.Max(1, k));
            var scoresVec = new Vector<T>(p);
            var scoresArr = scoresVec.AsWritableSpan();

            try
            {
                Array.Clear(classCounts, 0, k);
                for (int i = 0; i < n; i++)
                {
                    classCounts[classIdx[i]]++;
                }

                double df1Den = Math.Max(1, k - 1);
                double df2Den = Math.Max(1, n - k);
                double invN = 1.0 / n;

                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

                    for (int j = 0; j < p; j++)
                    {
                        Array.Clear(classSums, 0, k);
                        double totalSum = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dRef, i * p + j);
                            totalSum += v;
                            classSums[classIdx[i]] += v;
                        }

                        double overallMean = totalSum * invN;
                        double ssb = 0.0;
                        for (int c = 0; c < k; c++)
                        {
                            int cnt = classCounts[c];
                            if (cnt > 0)
                            {
                                double meanC = classSums[c] / cnt;
                                double diff = meanC - overallMean;
                                ssb += cnt * diff * diff;
                                classSums[c] = meanC;
                            }
                        }

                        double ssw = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double diff = Unsafe.Add(ref dRef, i * p + j) - classSums[classIdx[i]];
                            ssw += diff * diff;
                        }

                        double msb = ssb / df1Den;
                        double msw = ssw / df2Den;
                        Unsafe.Add(ref sRef, j) = msw > 1e-10 ? msb / msw : (msb > 1e-10 ? double.PositiveInfinity : 0.0);
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

                    for (int j = 0; j < p; j++)
                    {
                        Array.Clear(classSums, 0, k);
                        double totalSum = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double v = Unsafe.Add(ref dRef, i * p + j);
                            totalSum += v;
                            classSums[classIdx[i]] += v;
                        }

                        double overallMean = totalSum * invN;
                        double ssb = 0.0;
                        for (int c = 0; c < k; c++)
                        {
                            int cnt = classCounts[c];
                            if (cnt > 0)
                            {
                                double meanC = classSums[c] / cnt;
                                double diff = meanC - overallMean;
                                ssb += cnt * diff * diff;
                                classSums[c] = meanC;
                            }
                        }

                        double ssw = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double diff = Unsafe.Add(ref dRef, i * p + j) - classSums[classIdx[i]];
                            ssw += diff * diff;
                        }

                        double msb = ssb / df1Den;
                        double msw = ssw / df2Den;
                        Unsafe.Add(ref sRef, j) = msw > 1e-10 ? (float)(msb / msw) : (msb > 1e-10 ? float.PositiveInfinity : 0f);
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(classCounts);
                ArrayPool<double>.Shared.Return(classSums);
            }

            var pValues = k - 1 > 0 && n - k > 0
                ? FilterStatisticTensorOps.FSurvival(Tensor<T>.FromVector(scoresVec), k - 1, n - k).ToVector()
                : CreateFilledVector(p, NumOps.One);
            return (scoresVec, pValues);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(classIdx);
        }
    }

    private (Vector<T> Scores, Vector<T>? PValues) ComputeFRegression(Matrix<T> data, Vector<T> target, int n)
    {
        int p = data.Columns;
        if (IsDirectCpuSupported() && n > 0 && p > 0)
        {
            return ComputeFRegressionDirect(data, target, n, p);
        }

        var engine = Engine;

        // Centred sums of every feature with the target
        var (sxx, sxy, ssTotal) = FilterStatisticTensorOps.CenteredCrossSums(
            FilterStatisticTensorOps.AsTensor(data), FilterStatisticTensorOps.AsTensor(target));
        var beta = FilterStatisticTensorOps.GuardedDivide(sxy, sxx, 1e-10, NumOps.Zero);

        // SS_residual = sum (y - ybar - beta (x - xbar))^2 = Syy - 2 beta Sxy + beta^2 Sxx
        var ssTotalTensor = FilterStatisticTensorOps.FilledLike(sxx, ssTotal);
        var ssResidual = engine.TensorMax(
            engine.TensorAdd(
                engine.TensorSubtract(ssTotalTensor, engine.TensorMultiplyScalar(engine.TensorMultiply(beta, sxy), NumOps.FromDouble(2))),
                engine.TensorMultiply(engine.TensorSquare(beta), sxx)),
            NumOps.Zero);
        var ssRegression = engine.TensorSubtract(ssTotalTensor, ssResidual);
        var msResidual = engine.TensorDivideScalar(ssResidual, NumOps.FromDouble(Math.Max(1, n - 2)));

        // F = SS_regression / MS_residual; a perfect linear fit leaves no residual and scores +inf
        // (scikit-learn f_regression), a constant feature scores 0
        var scores = FilterStatisticTensorOps.SeparationAwareRatio(ssRegression, msResidual, 1e-10);
        return (scores.ToVector(), FPValues(scores, 1, n - 2));
    }

    private (Vector<T> Scores, Vector<T>? PValues) ComputeFRegressionDirect(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        double[] ycPool = ArrayPool<double>.Shared.Rent(n);
        var scoresVec = new Vector<T>(p);
        var scoresArr = scoresVec.AsWritableSpan();

        try
        {
            double invN = 1.0 / n;
            double ySum = 0.0;
            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    ySum += Unsafe.Add(ref tRef, i);
                }

                double yMean = ySum * invN;
                double ssTotal = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref tRef, i) - yMean;
                    ycPool[i] = dy;
                    ssTotal += dy * dy;
                }

                double df2Den = Math.Max(1, n - 2);
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    double xSum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        xSum += Unsafe.Add(ref dRef, i * p + j);
                    }

                    double xMean = xSum * invN;
                    double sxx = 0.0;
                    double sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dRef, i * p + j) - xMean;
                        sxx += dx * dx;
                        sxy += dx * ycPool[i];
                    }

                    double beta = sxx > 1e-10 ? sxy / sxx : 0.0;
                    double ssRes = ssTotal - 2.0 * beta * sxy + beta * beta * sxx;
                    if (ssRes < 0.0) ssRes = 0.0;
                    double ssReg = ssTotal - ssRes;
                    double msRes = ssRes / df2Den;
                    Unsafe.Add(ref sRef, j) = msRes > 1e-10 ? ssReg / msRes : (ssReg > 1e-10 ? double.PositiveInfinity : 0.0);
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                {
                    ySum += Unsafe.Add(ref tRef, i);
                }

                double yMean = ySum * invN;
                double ssTotal = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref tRef, i) - yMean;
                    ycPool[i] = dy;
                    ssTotal += dy * dy;
                }

                double df2Den = Math.Max(1, n - 2);
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoresArr));

                for (int j = 0; j < p; j++)
                {
                    double xSum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        xSum += Unsafe.Add(ref dRef, i * p + j);
                    }

                    double xMean = xSum * invN;
                    double sxx = 0.0;
                    double sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dRef, i * p + j) - xMean;
                        sxx += dx * dx;
                        sxy += dx * ycPool[i];
                    }

                    double beta = sxx > 1e-10 ? sxy / sxx : 0.0;
                    double ssRes = ssTotal - 2.0 * beta * sxy + beta * beta * sxx;
                    if (ssRes < 0.0) ssRes = 0.0;
                    double ssReg = ssTotal - ssRes;
                    double msRes = ssRes / df2Den;
                    Unsafe.Add(ref sRef, j) = msRes > 1e-10 ? (float)(ssReg / msRes) : (ssReg > 1e-10 ? float.PositiveInfinity : 0f);
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(ycPool);
        }

        var pValues = n - 2 > 0
            ? FilterStatisticTensorOps.FSurvival(Tensor<T>.FromVector(scoresVec), 1, n - 2).ToVector()
            : CreateFilledVector(p, NumOps.One);
        return (scoresVec, pValues);
    }

    private static Vector<T> CreateFilledVector(int length, T value)
    {
        var v = new Vector<T>(length);
        v.AsWritableSpan().Fill(value);
        return v;
    }

    // P(F(df1, df2) > F), the exact F-distribution survival function (scipy.stats.f.sf); 1 when a
    // degrees-of-freedom count is not positive.
    private Vector<T> FPValues(Tensor<T> fStatistics, int df1, int df2) =>
        df1 > 0 && df2 > 0
            ? FilterStatisticTensorOps.FSurvival(fStatistics, df1, df2).ToVector()
            : FilterStatisticTensorOps.FilledLike(fStatistics, NumOps.One).ToVector();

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
            throw new InvalidOperationException("GenericUnivariateSelect has not been fitted.");

        if (IsDirectCpuSupported())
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

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("GenericUnivariateSelect does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("GenericUnivariateSelect has not been fitted.");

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
