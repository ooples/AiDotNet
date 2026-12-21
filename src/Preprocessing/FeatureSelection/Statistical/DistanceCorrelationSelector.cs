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

namespace AiDotNet.Preprocessing.FeatureSelection.Statistical;

/// <summary>
/// Distance Correlation Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses distance correlation to detect both linear and non-linear dependencies
/// between features and the target. Distance correlation is zero if and only
/// if the variables are independent.
/// </para>
/// <para><b>For Beginners:</b> Distance correlation is like regular correlation
/// but can detect any type of relationship, not just linear ones. Unlike regular
/// correlation, a distance correlation of 0 truly means no relationship exists.
/// It computes distances between all pairs of points and correlates those distances.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DistanceCorrelationSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _distanceCorrelations;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? DistanceCorrelations => _distanceCorrelations;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public DistanceCorrelationSelector(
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
            "DistanceCorrelationSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Szekely et al. (2007): dCor = sqrt(dCov^2 / sqrt(dVar_x^2 dVar_y^2)) from double-centred distance matrices.
        // dCor does not change when either matrix is scaled, so each is divided by its largest magnitude and the
        // averages are taken as row means then their mean: the n^2-term sums of squares and their product overflow
        // a narrow T such as Half (300 samples already pass 65504), while every term here stays at most 1.
        var x = Tensor<T>.FromMatrix(data);
        var dy = ScaledCenteredDistanceMatrix(Tensor<T>.FromVector(target), out T yScale);
        T dVarBSqScaled = TotalMean(Engine.TensorMultiply(dy, dy)).GetFlat(0);
        T dVarBSq = NumOps.Multiply(NumOps.Multiply(dVarBSqScaled, yScale), yScale);

        var crossMeans = new Tensor<T>[p];
        var squareMeans = new Tensor<T>[p];
        var scales = new T[p];
        for (int j = 0; j < p; j++)
        {
            var dx = ScaledCenteredDistanceMatrix(Engine.TensorSliceAxis(x, 1, j), out scales[j]);
            crossMeans[j] = TotalMean(Engine.TensorMultiply(dx, dy));
            squareMeans[j] = TotalMean(Engine.TensorMultiply(dx, dx));
        }

        var scores = PreprocessingTensorOps.Filled(new[] { p }, NumOps.Zero);
        T eps = PreprocessingTensorOps.Tolerance<T>(1e-10);
        if (p > 0 && !NumOps.LessThan(dVarBSq, eps))
        {
            var dCovSq = Engine.TensorConcatenate(crossMeans, 0);
            var dVarASq = Engine.TensorConcatenate(squareMeans, 0);
            var dCor = Engine.TensorSqrt(Engine.TensorDivide(dCovSq, Engine.TensorMultiplyScalar(
                Engine.TensorSqrt(dVarASq), NumOps.Sqrt(dVarBSqScaled))));

            // The guard compares the unscaled dVar_x^2 (an overflow to infinity still compares as above eps)
            var scale = new Tensor<T>(scales, new[] { p });
            var unscaledVarA = Engine.TensorMultiply(Engine.TensorMultiply(dVarASq, scale), scale);
            scores = SelectorTensorOps.ZeroUnless(PreprocessingTensorOps.AtLeast(unscaledVarA, eps), dCor);
        }

        _distanceCorrelations = scores.ToVector();
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, Math.Min(_nFeaturesToSelect, p));

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        int nn = n * n;
        var dy = ArrayPool<double>.Shared.Rent(nn);
        var dx = ArrayPool<double>.Shared.Rent(nn);
        var col = ArrayPool<double>.Shared.Rent(n);
        var rowMeans = ArrayPool<double>.Shared.Rent(n);
        var scores = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            bool isDouble = typeof(T) == typeof(double);
            double eps = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
            double invN = 1.0 / n;
            double invNN = invN * invN;

            var targetSpan = target.AsSpan();
            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    col[i] = Unsafe.Add(ref ySpan, i);
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int i = 0; i < n; i++)
                    col[i] = Unsafe.Add(ref ySpan, i);
            }

            double yScale = BuildScaledCenteredDistanceMatrix(col, n, dy, rowMeans);
            double dVarBSqScaled = 0.0;
            for (int i = 0; i < nn; i++)
            {
                double v = dy[i];
                dVarBSqScaled += v * v;
            }
            dVarBSqScaled *= invNN;
            double dVarBSq = dVarBSqScaled * yScale * yScale;

            Array.Clear(scores, 0, p);
            if (dVarBSq >= eps)
            {
                double sqrtDVarBSq = Math.Sqrt(dVarBSqScaled);
                var dataSpan = data.AsSpan();
                for (int j = 0; j < p; j++)
                {
                    if (isDouble)
                    {
                        ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                            col[i] = Unsafe.Add(ref dSpan, i * p + j);
                    }
                    else
                    {
                        ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++)
                            col[i] = Unsafe.Add(ref dSpan, i * p + j);
                    }

                    double xScale = BuildScaledCenteredDistanceMatrix(col, n, dx, rowMeans);
                    double sumCross = 0.0;
                    double sumSq = 0.0;
                    for (int i = 0; i < nn; i++)
                    {
                        double xv = dx[i];
                        sumCross += xv * dy[i];
                        sumSq += xv * xv;
                    }
                    double dCovSq = sumCross * invNN;
                    double dVarASq = sumSq * invNN;
                    double unscaledVarA = dVarASq * xScale * xScale;
                    if (unscaledVarA >= eps)
                    {
                        double denom = Math.Sqrt(dVarASq) * sqrtDVarBSq;
                        double ratio = dCovSq / denom;
                        scores[j] = ratio > 0.0 ? Math.Sqrt(ratio) : 0.0;
                    }
                }
            }

            var scoreVec = new Vector<T>(p);
            var svSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double svD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref svD, j) = scores[j];
            }
            else
            {
                ref float svF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref svF, j) = (float)scores[j];
            }
            _distanceCorrelations = scoreVec;

            int k = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++)
                idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            var selected = new int[k];
            Array.Copy(idxBuf, 0, selected, 0, k);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(dy);
            ArrayPool<double>.Shared.Return(dx);
            ArrayPool<double>.Shared.Return(col);
            ArrayPool<double>.Shared.Return(rowMeans);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    private static double BuildScaledCenteredDistanceMatrix(double[] values, int n, double[] matrix, double[] rowMeans)
    {
        double invN = 1.0 / n;
        for (int i = 0; i < n; i++)
        {
            double vi = values[i];
            int rowOff = i * n;
            matrix[rowOff + i] = 0.0;
            for (int k = i + 1; k < n; k++)
            {
                double d = Math.Abs(vi - values[k]);
                matrix[rowOff + k] = d;
                matrix[k * n + i] = d;
            }
        }

        double grandSum = 0.0;
        for (int i = 0; i < n; i++)
        {
            int rowOff = i * n;
            double rSum = 0.0;
            for (int k = 0; k < n; k++)
                rSum += matrix[rowOff + k];
            double rm = rSum * invN;
            rowMeans[i] = rm;
            grandSum += rm;
        }
        double grandMean = grandSum * invN;

        double largest = 0.0;
        for (int i = 0; i < n; i++)
        {
            int rowOff = i * n;
            double rmI = rowMeans[i];
            for (int k = 0; k < n; k++)
            {
                double c = matrix[rowOff + k] - rmI - rowMeans[k] + grandMean;
                matrix[rowOff + k] = c;
                double ac = Math.Abs(c);
                if (ac > largest) largest = ac;
            }
        }

        double scale = largest > 0.0 ? largest : 1.0;
        if (largest > 0.0)
        {
            double invScale = 1.0 / scale;
            int nn = n * n;
            for (int i = 0; i < nn; i++)
                matrix[i] *= invScale;
        }

        return scale;
    }

    /// <summary>
    /// The double-centred distance matrix divided by its largest magnitude <paramref name="scale"/> (1 when it is all
    /// zero), as [n, n].
    /// </summary>
    private Tensor<T> ScaledCenteredDistanceMatrix(Tensor<T> values, out T scale)
    {
        var centered = ComputeCenteredDistanceMatrix(values);
        T largest = Engine.TensorMaxValue(Engine.TensorAbs(centered));
        scale = NumOps.GreaterThan(largest, NumOps.Zero) ? largest : NumOps.One;
        return Engine.TensorDivideScalar(centered, scale);
    }

    /// <summary>The double-centred pairwise distance matrix <c>|v_i - v_k|</c> of a 1-D tensor, as [n, n].</summary>
    private Tensor<T> ComputeCenteredDistanceMatrix(Tensor<T> values)
    {
        int n = values.Length;
        var shape = new[] { n, n };
        var distances = Engine.TensorAbs(Engine.TensorSubtract(
            Engine.TensorBroadcastTo(Engine.Reshape(values, new[] { n, 1 }), shape),
            Engine.TensorBroadcastTo(Engine.Reshape(values, new[] { 1, n }), shape)));
        var rowMeans = Engine.TensorBroadcastTo(Engine.ReduceMean(distances, new[] { 1 }, true), shape);
        var colMeans = Engine.TensorBroadcastTo(Engine.ReduceMean(distances, new[] { 0 }, true), shape);
        // The grand mean is the mean of the row means: a single mean over all n^2 entries sums them (past Half's
        // 65504 from about 60 samples) and divides by n^2, which is itself infinite in Half from n = 256
        return Engine.TensorAddScalar(
            Engine.TensorSubtract(Engine.TensorSubtract(distances, rowMeans), colMeans), TotalMean(distances).GetFlat(0));
    }

    /// <summary>The mean of every element of an [n, n] tensor (the mean of its row means), as a [1] tensor.</summary>
    private Tensor<T> TotalMean(Tensor<T> values) =>
        Engine.ReduceMean(Engine.ReduceMean(values, new[] { 1 }, false), new[] { 0 }, true);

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
            throw new InvalidOperationException("DistanceCorrelationSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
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
        throw new NotSupportedException("DistanceCorrelationSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DistanceCorrelationSelector has not been fitted.");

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
