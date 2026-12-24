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

namespace AiDotNet.Preprocessing.FeatureSelection.Regression;

/// <summary>
/// Least Angle Regression (LARS) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses LARS algorithm to select features by progressively adding features
/// along the direction equiangular to all active features.
/// </para>
/// <para><b>For Beginners:</b> LARS is like a compromise between forward selection
/// and Lasso. It adds features gradually, moving in a direction that's equally
/// correlated with all currently active features. This gives a natural ordering
/// of feature importance.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class LARSSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _featureRanks;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureRanks => _featureRanks;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public LARSSelector(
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
            "LARSSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 0 && p > 0)
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        var engine = Engine;

        // Standardize X (population std; near-constant columns keep scale 1) and centre y
        var x = FilterStatisticTensorOps.CenterColumns(Tensor<T>.FromMatrix(data));
        var stds = engine.TensorSqrt(engine.TensorDivideScalar(
            SelectorTensorOps.ColumnSumOfSquares(x), NumOps.FromDouble(n)));
        stds = engine.TensorWhere(engine.TensorLessThan(stds, NumOps.FromDouble(1e-10)),
            PreprocessingTensorOps.Filled(new[] { p }, NumOps.One), stds);
        x = engine.TensorDivide(x, engine.Reshape(stds, new[] { 1, p }));
        var xt = engine.TensorTranspose(x);
        var yt = Tensor<T>.FromVector(target);
        var y = engine.Reshape(engine.TensorSubtractScalar(yt, engine.TensorMean(yt)), new[] { n, 1 });

        // Least Angle Regression (Efron, Hastie, Johnstone and Tibshirani, 2004): the fit moves along the
        // direction equiangular to the active features until an inactive feature's correlation with the
        // residual catches up; that feature enters next.
        var fitted = PreprocessingTensorOps.Filled(new[] { n, 1 }, NumOps.Zero);
        var featureRanks = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        var activeMask = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        var infinity = PreprocessingTensorOps.Filled(new[] { p }, NumOps.FromDouble(double.PositiveInfinity));
        var ranks = engine.TensorAddScalar(engine.TensorNegate(engine.TensorArange<T>(0, p, 1)), NumOps.FromDouble(p));
        T one = NumOps.One;
        T tiny = NumOps.FromDouble(1e-12);
        T positiveInfinity = NumOps.FromDouble(double.PositiveInfinity);
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        var selectionOrder = new List<int>();

        // First entrant: the feature most correlated with y
        var correlations = engine.Reshape(engine.TensorMatMul(xt, y), new[] { p });
        if (p > 0 && numToSelect > 0 && PreprocessingTensorOps.IsAbove(engine.TensorMaxValue(engine.TensorAbs(correlations)), NumOps.Zero))
        {
            int first = PreprocessingTensorOps.FirstArgMax(engine.TensorAbs(correlations));
            selectionOrder.Add(first);
        }

        while (selectionOrder.Count > 0 && selectionOrder.Count < numToSelect)
        {
            int[] active = selectionOrder.ToArray();
            activeMask = engine.TensorIndexCopy(activeMask, 0, new Tensor<int>(active, new[] { active.Length }),
                PreprocessingTensorOps.Filled(new[] { active.Length }, one));

            // Current correlations c = X'(y - mu) and their common active magnitude C
            correlations = engine.Reshape(
                engine.TensorMatMul(xt, engine.TensorSubtract(y, fitted)), new[] { p });
            var activeIndex = new Tensor<int>(active, new[] { active.Length });
            var signs = engine.TensorSign(engine.TensorIndexSelect(correlations, activeIndex, 0));
            var bigC = engine.ReduceMax(engine.TensorAbs(engine.TensorIndexSelect(correlations, activeIndex, 0)), new[] { 0 }, true);

            // Equiangular direction u = X_A w with w = A_A G^-1 1, A_A = (1' G^-1 1)^(-1/2)
            var xa = engine.TensorMultiply(engine.TensorIndexSelect(x, activeIndex, 1),
                engine.Reshape(signs, new[] { 1, active.Length }));
            var gram = engine.TensorMatMul(engine.TensorTranspose(xa), xa);
            var ginvOnes = PreprocessingTensorOps.SolveOrMinimumNorm(gram, PreprocessingTensorOps.Filled(new[] { active.Length, 1 }, one));
            var aa = engine.TensorDivide(PreprocessingTensorOps.Filled(new[] { 1 }, one),
                engine.TensorSqrt(engine.Reshape(engine.ReduceSum(ginvOnes, new[] { 0, 1 }, false), new[] { 1 })));
            var u = engine.TensorMultiply(engine.TensorMatMul(xa, ginvOnes), aa);
            var a = engine.Reshape(engine.TensorMatMul(xt, u), new[] { p });

            // Step to the first inactive feature whose |correlation| catches up: min+ over
            // (C - c_j) / (A_A - a_j) and (C + c_j) / (A_A + a_j)
            var gammaMinus = engine.TensorDivide(engine.TensorSubtract(bigC, correlations), engine.TensorSubtract(aa, a));
            var gammaPlus = engine.TensorDivide(engine.TensorAdd(bigC, correlations), engine.TensorAdd(aa, a));
            gammaMinus = engine.TensorWhere(engine.TensorGreaterThan(gammaMinus, tiny), gammaMinus, infinity);
            gammaPlus = engine.TensorWhere(engine.TensorGreaterThan(gammaPlus, tiny), gammaPlus, infinity);
            var gamma = engine.TensorWhere(activeMask, infinity, engine.TensorMin(gammaMinus, gammaPlus));
            var smallest = engine.TensorMinValue(gamma);
            if (!PreprocessingTensorOps.IsBelow(smallest, positiveInfinity))
                break;

            int next = PreprocessingTensorOps.FirstArgMax(engine.TensorNegate(gamma));
            fitted = engine.TensorAdd(fitted, engine.TensorMultiplyScalar(u, smallest));
            selectionOrder.Add(next);
        }

        // Rank p for the first entrant, p - 1 for the second, ...
        if (selectionOrder.Count > 0)
        {
            var order = selectionOrder.ToArray();
            featureRanks = engine.TensorIndexCopy(featureRanks, 0, new Tensor<int>(order, new[] { order.Length }),
                engine.TensorSlice(ranks, new[] { 0 }, new[] { order.Length }));
        }

        _featureRanks = featureRanks.ToVector();
        _selectedIndices = selectionOrder.OrderBy(index => index).ToArray();
        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        double invN = 1.0 / n;
        int numToSelect = Math.Min(_nFeaturesToSelect, p);

        var xCols = ArrayPool<double>.Shared.Rent(p * n);
        var yCentered = ArrayPool<double>.Shared.Rent(n);
        var residual = ArrayPool<double>.Shared.Rent(n);
        var u = ArrayPool<double>.Shared.Rent(n);
        var corrs = ArrayPool<double>.Shared.Rent(p);
        var aVec = ArrayPool<double>.Shared.Rent(p);
        var active = ArrayPool<int>.Shared.Rent(numToSelect);
        var isActive = ArrayPool<bool>.Shared.Rent(p);
        var signs = ArrayPool<double>.Shared.Rent(numToSelect);
        var gram = ArrayPool<double>.Shared.Rent(numToSelect * numToSelect);
        var ginvOnes = ArrayPool<double>.Shared.Rent(numToSelect);
        var ranks = ArrayPool<double>.Shared.Rent(p);
        try
        {
            Array.Clear(isActive, 0, p);
            Array.Clear(ranks, 0, p);
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();

            // Standardize X (population std; near-constant columns keep scale 1) and center y
            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                for (int i = 0; i < n; i++)
                {
                    double yc = Unsafe.Add(ref ySpan, i) - yMean;
                    yCentered[i] = yc;
                    residual[i] = yc;
                }

                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    double mean = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        xCols[colOff + i] = v;
                        mean += v;
                    }
                    mean *= invN;
                    double sumSq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double c = xCols[colOff + i] - mean;
                        xCols[colOff + i] = c;
                        sumSq += c * c;
                    }
                    double std = Math.Sqrt(sumSq * invN);
                    if (std >= 1e-10)
                    {
                        double invStd = 1.0 / std;
                        for (int i = 0; i < n; i++)
                            xCols[colOff + i] *= invStd;
                    }
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                for (int i = 0; i < n; i++)
                {
                    double yc = Unsafe.Add(ref ySpan, i) - yMean;
                    yCentered[i] = yc;
                    residual[i] = yc;
                }

                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    double mean = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dSpan, i * p + j);
                        xCols[colOff + i] = v;
                        mean += v;
                    }
                    mean *= invN;
                    double sumSq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double c = xCols[colOff + i] - mean;
                        xCols[colOff + i] = c;
                        sumSq += c * c;
                    }
                    double std = Math.Sqrt(sumSq * invN);
                    if (std >= 1e-10)
                    {
                        double invStd = 1.0 / std;
                        for (int i = 0; i < n; i++)
                            xCols[colOff + i] *= invStd;
                    }
                }
            }

            // First entrant: max |X'y|
            int activeCount = 0;
            int first = -1;
            double maxAbs = 0.0;
            for (int j = 0; j < p; j++)
            {
                int colOff = j * n;
                double dot = 0.0;
                for (int i = 0; i < n; i++)
                    dot += xCols[colOff + i] * residual[i];
                corrs[j] = dot;
                double ac = Math.Abs(dot);
                if (ac > maxAbs)
                {
                    maxAbs = ac;
                    first = j;
                }
            }
            if (first >= 0 && numToSelect > 0)
            {
                active[activeCount++] = first;
                isActive[first] = true;
            }

            const double tiny = 1e-12;
            while (activeCount > 0 && activeCount < numToSelect)
            {
                // Current correlations c = X' residual
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    double dot = 0.0;
                    for (int i = 0; i < n; i++)
                        dot += xCols[colOff + i] * residual[i];
                    corrs[j] = dot;
                }

                double bigC = 0.0;
                for (int k = 0; k < activeCount; k++)
                {
                    double ck = corrs[active[k]];
                    signs[k] = ck > 0.0 ? 1.0 : (ck < 0.0 ? -1.0 : 0.0);
                    double ac = Math.Abs(ck);
                    if (ac > bigC) bigC = ac;
                }

                // Gram matrix G = X_A' X_A where X_A has signed columns
                for (int r = 0; r < activeCount; r++)
                {
                    int offR = active[r] * n;
                    double sR = signs[r];
                    for (int c = 0; c <= r; c++)
                    {
                        int offC = active[c] * n;
                        double dot = 0.0;
                        for (int i = 0; i < n; i++)
                            dot += xCols[offR + i] * xCols[offC + i];
                        double val = dot * sR * signs[c];
                        gram[r * activeCount + c] = val;
                        gram[c * activeCount + r] = val;
                    }
                }

                // Solve G * ginvOnes = 1 using Gaussian elimination with partial pivoting
                for (int r = 0; r < activeCount; r++) ginvOnes[r] = 1.0;
                if (!SolveLinearSystemCpu(gram, ginvOnes, activeCount))
                    break;

                double sumGinv = 0.0;
                for (int r = 0; r < activeCount; r++) sumGinv += ginvOnes[r];
                if (sumGinv <= 0.0)
                    break;

                double aa = 1.0 / Math.Sqrt(sumGinv);

                // Equiangular unit vector u = aa * X_A * ginvOnes
                Array.Clear(u, 0, n);
                for (int k = 0; k < activeCount; k++)
                {
                    double w = aa * signs[k] * ginvOnes[k];
                    int offK = active[k] * n;
                    for (int i = 0; i < n; i++)
                        u[i] += w * xCols[offK + i];
                }

                // a = X' u and find smallest positive gamma over inactive features
                double smallest = double.PositiveInfinity;
                int next = -1;
                for (int j = 0; j < p; j++)
                {
                    if (isActive[j]) continue;
                    int offJ = j * n;
                    double aj = 0.0;
                    for (int i = 0; i < n; i++)
                        aj += xCols[offJ + i] * u[i];

                    double gm = (bigC - corrs[j]) / (aa - aj);
                    double gp = (bigC + corrs[j]) / (aa + aj);
                    double g = double.PositiveInfinity;
                    if (gm > tiny && gm < g) g = gm;
                    if (gp > tiny && gp < g) g = gp;
                    if (g < smallest)
                    {
                        smallest = g;
                        next = j;
                    }
                }

                if (next < 0 || double.IsPositiveInfinity(smallest))
                    break;

                for (int i = 0; i < n; i++)
                    residual[i] -= smallest * u[i];
                active[activeCount++] = next;
                isActive[next] = true;
            }

            for (int k = 0; k < activeCount; k++)
                ranks[active[k]] = p - k;

            var rankVec = new Vector<T>(p);
            var rvSpan = rankVec.AsWritableSpan();
            if (isDouble)
            {
                ref double rvD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rvSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref rvD, j) = ranks[j];
            }
            else
            {
                ref float rvF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rvSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref rvF, j) = (float)ranks[j];
            }
            _featureRanks = rankVec;

            var selected = new int[activeCount];
            Array.Copy(active, 0, selected, 0, activeCount);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(residual);
            ArrayPool<double>.Shared.Return(u);
            ArrayPool<double>.Shared.Return(corrs);
            ArrayPool<double>.Shared.Return(aVec);
            ArrayPool<int>.Shared.Return(active);
            ArrayPool<bool>.Shared.Return(isActive);
            ArrayPool<double>.Shared.Return(signs);
            ArrayPool<double>.Shared.Return(gram);
            ArrayPool<double>.Shared.Return(ginvOnes);
            ArrayPool<double>.Shared.Return(ranks);
        }
    }

    private static bool SolveLinearSystemCpu(double[] a, double[] b, int k)
    {
        for (int i = 0; i < k; i++)
        {
            int pivot = i;
            double maxAbs = Math.Abs(a[i * k + i]);
            for (int r = i + 1; r < k; r++)
            {
                double v = Math.Abs(a[r * k + i]);
                if (v > maxAbs)
                {
                    maxAbs = v;
                    pivot = r;
                }
            }
            if (maxAbs < 1e-14)
                return false;

            if (pivot != i)
            {
                for (int c = i; c < k; c++)
                {
                    double tmp = a[i * k + c];
                    a[i * k + c] = a[pivot * k + c];
                    a[pivot * k + c] = tmp;
                }
                double tb = b[i];
                b[i] = b[pivot];
                b[pivot] = tb;
            }

            double diag = a[i * k + i];
            for (int r = i + 1; r < k; r++)
            {
                double factor = a[r * k + i] / diag;
                for (int c = i + 1; c < k; c++)
                    a[r * k + c] -= factor * a[i * k + c];
                b[r] -= factor * b[i];
            }
        }

        for (int i = k - 1; i >= 0; i--)
        {
            double sum = b[i];
            for (int c = i + 1; c < k; c++)
                sum -= a[i * k + c] * b[c];
            b[i] = sum / a[i * k + i];
        }
        return true;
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
            throw new InvalidOperationException("LARSSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var src = data.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int j = 0; j < k; j++)
                    dst[dRow + j] = src[sRow + _selectedIndices[j]];
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("LARSSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("LARSSelector has not been fitted.");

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
