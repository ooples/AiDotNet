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

namespace AiDotNet.Preprocessing.FeatureSelection.Fairness;

/// <summary>
/// Fair Feature Selection that balances predictive power with fairness constraints.
/// </summary>
/// <remarks>
/// <para>
/// Selects features that maximize predictive accuracy while minimizing correlation
/// with protected attributes to promote fair predictions.
/// </para>
/// <para><b>For Beginners:</b> In ML fairness, we want models that don't discriminate
/// based on protected attributes like race or gender. This selector chooses features
/// that are good for prediction but have low correlation with a specified protected
/// attribute. This helps build fairer models by removing proxies for protected groups.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FairFeatureSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _fairnessWeight;
    private readonly int _protectedAttributeIndex;

    private Vector<T>? _fairnessScores;
    private Vector<T>? _predictiveScores;
    private Vector<T>? _combinedScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double FairnessWeight => _fairnessWeight;
    public int ProtectedAttributeIndex => _protectedAttributeIndex;
    public Vector<T>? FairnessScores => _fairnessScores;
    public Vector<T>? PredictiveScores => _predictiveScores;
    public Vector<T>? CombinedScores => _combinedScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FairFeatureSelector(
        int nFeaturesToSelect = 10,
        int protectedAttributeIndex = 0,
        double fairnessWeight = 0.5,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (fairnessWeight < 0 || fairnessWeight > 1)
            throw new ArgumentException("Fairness weight must be between 0 and 1.", nameof(fairnessWeight));
        if (protectedAttributeIndex < 0)
            throw new ArgumentException("Protected attribute index must be non-negative.", nameof(protectedAttributeIndex));

        _nFeaturesToSelect = nFeaturesToSelect;
        _fairnessWeight = fairnessWeight;
        _protectedAttributeIndex = protectedAttributeIndex;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "FairFeatureSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");
        if (_protectedAttributeIndex >= data.Columns)
            throw new ArgumentException("Protected attribute index exceeds number of columns.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (TryFitDirectCpu(data, target, n, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        var X = Tensor<T>.FromMatrix(data);
        var protectedAttr = PreprocessingTensorOps.ColumnVector(X, _protectedAttributeIndex);

        // Protected attribute itself gets zero scores
        // (a [p] one-hot, not a row of a [p, p] identity: 800 MB of doubles for 10,000 features)
        var isProtected = PreprocessingTensorOps.PositionOneHot<T>(_protectedAttributeIndex, p);
        var zeros = new Tensor<T>(new[] { p });

        // Correlation with target (predictive power), 0 when sqrt(sxx * syy) is not above 1e-10
        var predictiveScores = engine.TensorWhere(isProtected, zeros, engine.TensorAbs(
            PreprocessingTensorOps.CorrelationsWithDenominatorGuard(X, Tensor<T>.FromVector(target))));

        // Fairness score: higher when less correlated with protected attribute
        var protectedCorr = engine.TensorAbs(PreprocessingTensorOps.CorrelationsWithDenominatorGuard(X, protectedAttr));
        var fairnessScores = engine.TensorWhere(isProtected, zeros, PreprocessingTensorOps.OneMinus(protectedCorr));

        // Combined score: balance predictive power with fairness
        var combinedScores = engine.TensorAdd(
            engine.TensorMultiplyScalar(predictiveScores, NumOps.FromDouble(1 - _fairnessWeight)),
            engine.TensorMultiplyScalar(fairnessScores, NumOps.FromDouble(_fairnessWeight)));

        _predictiveScores = predictiveScores.ToVector();
        _fairnessScores = fairnessScores.ToVector();
        _combinedScores = combinedScores.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p - 1); // Exclude protected attribute
        _selectedIndices = PreprocessingTensorOps.StableOrder(combinedScores, descending: true)
            .Where(j => j != _protectedAttributeIndex)
            .Take(numToSelect)
            .OrderBy(x => x)
            .ToArray();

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

        var predVec = new Vector<T>(p);
        var fairVec = new Vector<T>(p);
        var combVec = new Vector<T>(p);
        var predSpan = predVec.AsWritableSpan();
        var fairSpan = fairVec.AsWritableSpan();
        var combSpan = combVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        double[] yc = ArrayPool<double>.Shared.Rent(n);
        double[] pc = ArrayPool<double>.Shared.Rent(n);
        double[] combVals = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;
            double syy = 0.0;
            double spp = 0.0;
            double wPred = 1.0 - _fairnessWeight;
            double wFair = _fairnessWeight;

            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                double ySum = 0.0;
                double pSum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    ySum += Unsafe.Add(ref tRef, i);
                    pSum += Unsafe.Add(ref dRef, i * p + _protectedAttributeIndex);
                }

                double yMean = ySum * invN;
                double pMean = pSum * invN;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref tRef, i) - yMean;
                    double dp = Unsafe.Add(ref dRef, i * p + _protectedAttributeIndex) - pMean;
                    yc[i] = dy;
                    pc[i] = dp;
                    syy += dy * dy;
                    spp += dp * dp;
                }

                double sqrtSyy = Math.Sqrt(syy);
                double sqrtSpp = Math.Sqrt(spp);
                ref double predRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(predSpan));
                ref double fairRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(fairSpan));
                ref double combRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(combSpan));

                for (int j = 0; j < p; j++)
                {
                    order[j] = j;
                    if (j == _protectedAttributeIndex)
                    {
                        Unsafe.Add(ref predRef, j) = 0.0;
                        Unsafe.Add(ref fairRef, j) = 0.0;
                        Unsafe.Add(ref combRef, j) = 0.0;
                        combVals[j] = 0.0;
                        continue;
                    }

                    double xSum = 0.0;
                    for (int i = 0; i < n; i++) xSum += Unsafe.Add(ref dRef, i * p + j);
                    double xMean = xSum * invN;
                    double sxx = 0.0;
                    double sxy = 0.0;
                    double sxp = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dRef, i * p + j) - xMean;
                        sxx += dx * dx;
                        sxy += dx * yc[i];
                        sxp += dx * pc[i];
                    }

                    double sqrtSxx = Math.Sqrt(sxx);
                    double denY = sqrtSxx * sqrtSyy;
                    double denP = sqrtSxx * sqrtSpp;
                    double pred = denY > 1e-10 ? Math.Abs(sxy / denY) : 0.0;
                    double protCorr = denP > 1e-10 ? Math.Abs(sxp / denP) : 0.0;
                    double fair = 1.0 - protCorr;
                    double comb = wPred * pred + wFair * fair;

                    Unsafe.Add(ref predRef, j) = pred;
                    Unsafe.Add(ref fairRef, j) = fair;
                    Unsafe.Add(ref combRef, j) = comb;
                    combVals[j] = comb;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                double ySum = 0.0;
                double pSum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    ySum += Unsafe.Add(ref tRef, i);
                    pSum += Unsafe.Add(ref dRef, i * p + _protectedAttributeIndex);
                }

                double yMean = ySum * invN;
                double pMean = pSum * invN;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref tRef, i) - yMean;
                    double dp = Unsafe.Add(ref dRef, i * p + _protectedAttributeIndex) - pMean;
                    yc[i] = dy;
                    pc[i] = dp;
                    syy += dy * dy;
                    spp += dp * dp;
                }

                double sqrtSyy = Math.Sqrt(syy);
                double sqrtSpp = Math.Sqrt(spp);
                ref float predRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(predSpan));
                ref float fairRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(fairSpan));
                ref float combRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(combSpan));

                for (int j = 0; j < p; j++)
                {
                    order[j] = j;
                    if (j == _protectedAttributeIndex)
                    {
                        Unsafe.Add(ref predRef, j) = 0f;
                        Unsafe.Add(ref fairRef, j) = 0f;
                        Unsafe.Add(ref combRef, j) = 0f;
                        combVals[j] = 0.0;
                        continue;
                    }

                    double xSum = 0.0;
                    for (int i = 0; i < n; i++) xSum += Unsafe.Add(ref dRef, i * p + j);
                    double xMean = xSum * invN;
                    double sxx = 0.0;
                    double sxy = 0.0;
                    double sxp = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dRef, i * p + j) - xMean;
                        sxx += dx * dx;
                        sxy += dx * yc[i];
                        sxp += dx * pc[i];
                    }

                    double sqrtSxx = Math.Sqrt(sxx);
                    double denY = sqrtSxx * sqrtSyy;
                    double denP = sqrtSxx * sqrtSpp;
                    float pred = denY > 1e-10 ? (float)Math.Abs(sxy / denY) : 0f;
                    float protCorr = denP > 1e-10 ? (float)Math.Abs(sxp / denP) : 0f;
                    float fair = 1f - protCorr;
                    float comb = (float)(wPred * pred + wFair * fair);

                    Unsafe.Add(ref predRef, j) = pred;
                    Unsafe.Add(ref fairRef, j) = fair;
                    Unsafe.Add(ref combRef, j) = comb;
                    combVals[j] = comb;
                }
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = combVals[b].CompareTo(combVals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            int numToSelect = Math.Min(_nFeaturesToSelect, p - 1);
            var selected = new int[Math.Max(0, numToSelect)];
            int pos = 0;
            for (int k = 0; k < p && pos < numToSelect; k++)
            {
                int idx = order[k];
                if (idx != _protectedAttributeIndex)
                {
                    selected[pos++] = idx;
                }
            }

            Array.Sort(selected);
            _predictiveScores = predVec;
            _fairnessScores = fairVec;
            _combinedScores = combVec;
            _selectedIndices = selected;
            return true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yc);
            ArrayPool<double>.Shared.Return(pc);
            ArrayPool<double>.Shared.Return(combVals);
            ArrayPool<int>.Shared.Return(order);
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
            throw new InvalidOperationException("FairFeatureSelector has not been fitted.");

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
        throw new NotSupportedException("FairFeatureSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FairFeatureSelector has not been fitted.");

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

    /// <summary>
    /// Computes the disparate impact ratio for a specific feature.
    /// </summary>
    public T GetDisparateImpact(Matrix<T> data, int featureIndex)
    {
        if (featureIndex >= data.Columns || featureIndex < 0)
            throw new ArgumentException("Invalid feature index.");

        if ((uint)_protectedAttributeIndex >= (uint)data.Columns)
            throw new ArgumentException("Protected attribute index exceeds number of columns.", nameof(data));

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && data.Rows > 0)
        {
            int rows = data.Rows;
            int cols = data.Columns;
            double[] protBuf = ArrayPool<double>.Shared.Rent(rows);
            try
            {
                var span = data.AsSpan();
                if (typeof(T) == typeof(double))
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                    for (int i = 0; i < rows; i++)
                    {
                        protBuf[i] = Unsafe.Add(ref dRef, i * cols + _protectedAttributeIndex);
                    }

                    Array.Sort(protBuf, 0, rows);
                    double med = (protBuf[(rows - 1) / 2] * 0.5) + (protBuf[rows / 2] * 0.5);

                    int cntUpper = 0;
                    int cntLower = 0;
                    double sumUpper = 0.0;
                    double sumLower = 0.0;
                    int cntLess = 0;
                    for (int i = 0; i < rows; i++)
                    {
                        double pv = Unsafe.Add(ref dRef, i * cols + _protectedAttributeIndex);
                        double fv = Unsafe.Add(ref dRef, i * cols + featureIndex);
                        if (pv > med)
                        {
                            cntUpper++;
                            sumUpper += fv;
                        }
                        else
                        {
                            cntLower++;
                            sumLower += fv;
                            if (pv < med) cntLess++;
                        }
                    }

                    if (cntUpper == 0 && cntLess > 0)
                    {
                        cntUpper = 0;
                        cntLower = 0;
                        sumUpper = 0.0;
                        sumLower = 0.0;
                        for (int i = 0; i < rows; i++)
                        {
                            double pv = Unsafe.Add(ref dRef, i * cols + _protectedAttributeIndex);
                            double fv = Unsafe.Add(ref dRef, i * cols + featureIndex);
                            if (pv < med)
                            {
                                cntLower++;
                                sumLower += fv;
                            }
                            else
                            {
                                cntUpper++;
                                sumUpper += fv;
                            }
                        }
                    }

                    double m0 = cntLower > 0 ? sumLower / cntLower : 0.0;
                    double m1 = cntUpper > 0 ? sumUpper / cntUpper : 0.0;
                    bool z0 = Math.Abs(m0) < 1e-10;
                    bool z1 = Math.Abs(m1) < 1e-10;
                    if (z1 && z0) return NumOps.One;
                    if (z1) return NumOps.Zero;
                    double r = m0 / m1;
                    double inv = m1 / m0;
                    return NumOps.FromDouble(inv < r ? inv : r);
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                    for (int i = 0; i < rows; i++)
                    {
                        protBuf[i] = Unsafe.Add(ref dRef, i * cols + _protectedAttributeIndex);
                    }

                    Array.Sort(protBuf, 0, rows);
                    double med = (protBuf[(rows - 1) / 2] * 0.5) + (protBuf[rows / 2] * 0.5);

                    int cntUpper = 0;
                    int cntLower = 0;
                    double sumUpper = 0.0;
                    double sumLower = 0.0;
                    int cntLess = 0;
                    for (int i = 0; i < rows; i++)
                    {
                        double pv = Unsafe.Add(ref dRef, i * cols + _protectedAttributeIndex);
                        double fv = Unsafe.Add(ref dRef, i * cols + featureIndex);
                        if (pv > med)
                        {
                            cntUpper++;
                            sumUpper += fv;
                        }
                        else
                        {
                            cntLower++;
                            sumLower += fv;
                            if (pv < med) cntLess++;
                        }
                    }

                    if (cntUpper == 0 && cntLess > 0)
                    {
                        cntUpper = 0;
                        cntLower = 0;
                        sumUpper = 0.0;
                        sumLower = 0.0;
                        for (int i = 0; i < rows; i++)
                        {
                            double pv = Unsafe.Add(ref dRef, i * cols + _protectedAttributeIndex);
                            double fv = Unsafe.Add(ref dRef, i * cols + featureIndex);
                            if (pv < med)
                            {
                                cntLower++;
                                sumLower += fv;
                            }
                            else
                            {
                                cntUpper++;
                                sumUpper += fv;
                            }
                        }
                    }

                    double m0 = cntLower > 0 ? sumLower / cntLower : 0.0;
                    double m1 = cntUpper > 0 ? sumUpper / cntUpper : 0.0;
                    bool z0 = Math.Abs(m0) < 1e-10;
                    bool z1 = Math.Abs(m1) < 1e-10;
                    if (z1 && z0) return NumOps.One;
                    if (z1) return NumOps.Zero;
                    double r = m0 / m1;
                    double inv = m1 / m0;
                    return NumOps.FromDouble(inv < r ? inv : r);
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(protBuf);
            }
        }

        var engine = Engine;
        int n = data.Rows;
        var X = Tensor<T>.FromMatrix(data);
        var protectedVals = PreprocessingTensorOps.ColumnVector(X, _protectedAttributeIndex);
        var featureVals = PreprocessingTensorOps.ColumnVector(X, featureIndex);

        // Split by protected attribute at its conventional sample median: for even n, the midpoint of the two middle
        // sorted values (0.5 * (sorted[(n - 1) / 2] + sorted[n / 2])), so continuous even samples such as [0, 1, 2, 3]
        // split evenly at 1.5 and balanced binary [0, 0, 1, 1] splits at 0.5. When ties at the maximum make the median
        // equal the column maximum of a non-constant attribute (e.g. skewed binary [0, 1, 1, 1] where median = 1),
        // strict "> median" leaves the upper group empty, so fall back to "< median" vs ">= median".
        var protectedColumn = engine.Reshape(protectedVals.Cast<double>(), new[] { n, 1 });
        double lowerMiddle = engine.TensorSum(PreprocessingTensorOps.ColumnOrderStatistic(protectedColumn, (n - 1) / 2));
        double upperMiddle = engine.TensorSum(PreprocessingTensorOps.ColumnOrderStatistic(protectedColumn, n / 2));
        double median = (lowerMiddle * 0.5) + (upperMiddle * 0.5);
        var upper = engine.TensorGreaterThan(protectedColumn, median);
        var lower = PreprocessingTensorOps.Not(upper);
        int count1 = PreprocessingTensorOps.CountNonZero(upper);
        if (count1 == 0 && PreprocessingTensorOps.CountNonZero(engine.TensorLessThan(protectedColumn, median)) > 0)
        {
            lower = engine.TensorLessThan(protectedColumn, median);
            upper = PreprocessingTensorOps.Not(lower);
            count1 = PreprocessingTensorOps.CountNonZero(upper);
        }

        // Compute mean feature value for each group in double: group sizes are counted in int (a Half sum of the 0/1
        // mask stops at 2048), the feature sums are taken in double (a Half sum of four 30000s is infinite), and
        // rows outside a group are selected away rather than multiplied by 0 (0 * inf = NaN).
        int count0 = PreprocessingTensorOps.CountNonZero(lower);
        var wideFeature = engine.Reshape(featureVals.Cast<double>(), new[] { n, 1 });
        var zeros = new Tensor<double>(new[] { n, 1 });
        double mean0 = count0 > 0 ? engine.TensorSum(engine.TensorWhere(lower, wideFeature, zeros)) / count0 : 0.0;
        double mean1 = count1 > 0 ? engine.TensorSum(engine.TensorWhere(upper, wideFeature, zeros)) / count1 : 0.0;

        // Disparate impact ratio (closer to 1 is fairer)
        bool zero0 = Math.Abs(mean0) < 1e-10;
        bool zero1 = Math.Abs(mean1) < 1e-10;
        if (zero1 && zero0)
            return NumOps.One;
        if (zero1)
            return NumOps.Zero;

        double ratio = mean0 / mean1;
        double inverse = mean1 / mean0;
        return NumOps.FromDouble(inverse < ratio ? inverse : ratio);
    }

}
