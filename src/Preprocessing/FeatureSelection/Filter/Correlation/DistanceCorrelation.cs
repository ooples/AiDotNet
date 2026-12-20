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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation;

/// <summary>
/// Distance Correlation-based feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Distance correlation measures the dependence between random variables, detecting
/// both linear and nonlinear relationships. Unlike Pearson correlation, it equals
/// zero if and only if the variables are independent.
/// </para>
/// <para><b>For Beginners:</b> Regular correlation only catches straight-line
/// relationships. Distance correlation can detect curved, U-shaped, or any type
/// of pattern between variables. A distance correlation of 0 means truly no
/// relationship at all.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class DistanceCorrelation<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _distCorrelations;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? DistCorrelations => _distCorrelations;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public DistanceCorrelation(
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
            "DistanceCorrelation requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        var engine = Engine;
        if (n > 0 && p > 0 &&
            engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        // Distance correlation dCor = sqrt(dCov^2 / sqrt(dVar^2(x) dVar^2(y))), 0 unless both variances exceed 1e-10
        var dcov2 = FeatureScoringTensorOps.SquaredDistanceCovariances(
            Tensor<T>.FromMatrix(data), Tensor<T>.FromVector(target), out var xVariances, out T yVariance);
        var zeros = new Tensor<T>(new[] { p });
        T epsilon = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var usable = NumOps.GreaterThan(yVariance, epsilon)
            ? engine.TensorGreaterThan(xVariances, epsilon)
            : zeros;
        // sqrt(a) sqrt(b) rather than sqrt(a b): the product of the two variances overflows Half's 65504 maximum
        var denominators = engine.TensorMultiplyScalar(engine.TensorSqrt(
            engine.TensorWhere(usable, xVariances, PreprocessingTensorOps.Filled(new[] { p }, NumOps.One))), NumOps.Sqrt(yVariance));
        var distCorrelations = engine.TensorWhere(usable,
            engine.TensorSqrt(engine.TensorDivide(dcov2, denominators)), zeros);
        _distCorrelations = distCorrelations.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(distCorrelations, numToSelect);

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
            throw new InvalidOperationException("DistanceCorrelation has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        double epsilon = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        // The n-by-n centred target matrix is indexed with int; reject a sample count whose square would wrap
        // before renting or doing any pairwise work, exactly as the reference CPU helper does.
        long cells = (long)n * n;
        if (cells > int.MaxValue)
        {
            throw new ArgumentException(
                $"The {n}x{n} distance matrix is too large to index ({cells} cells exceed {int.MaxValue}).", "x");
        }
        int nn = (int)cells;
        bool isFloat = typeof(T) == typeof(float);
        double invN = 1.0 / n;
        double invNN = 1.0 / ((double)n * n);

        double[] yVals = ArrayPool<double>.Shared.Rent(n);
        double[] rowMeans = ArrayPool<double>.Shared.Rent(n);
        double[] centeredY = ArrayPool<double>.Shared.Rent(nn);
        double[] xCol = ArrayPool<double>.Shared.Rent(n);
        double[] scores = ArrayPool<double>.Shared.Rent(p);

        try
        {
            var ySpan = target.AsSpan();
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref yRef, i);
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++) yVals[i] = Unsafe.Add(ref yRef, i);
            }

            Array.Clear(rowMeans, 0, n);
            double totalSum = 0.0;
            for (int i = 0; i < n; i++)
            {
                double yi = yVals[i];
                double acc = 0.0;
                for (int j = i + 1; j < n; j++)
                {
                    double d = Math.Abs(yi - yVals[j]);
                    acc += d;
                    rowMeans[j] += d;
                }
                rowMeans[i] += acc;
                totalSum += rowMeans[i];
            }

            for (int i = 0; i < n; i++) rowMeans[i] *= invN;
            double grandMeanY = totalSum * invNN;

            double yVarSum = 0.0;
            for (int i = 0; i < n; i++)
            {
                double rmi = rowMeans[i];
                double yi = yVals[i];
                int rowOff = i * n;
                double bii = -2.0 * rmi + grandMeanY;
                centeredY[rowOff + i] = bii;
                yVarSum += bii * bii;
                for (int j = i + 1; j < n; j++)
                {
                    double bij = Math.Abs(yi - yVals[j]) - rmi - rowMeans[j] + grandMeanY;
                    centeredY[rowOff + j] = bij;
                    yVarSum += 2.0 * bij * bij;
                }
            }

            double yVariance = yVarSum * invNN;
            // float: the reference rounds every variance and covariance to float before the strict checks and the
            // ratio, so a variance that only clears epsilon in double must not count as usable.
            if (isFloat) yVariance = (float)yVariance;
            Array.Clear(scores, 0, p);

            if (yVariance > epsilon)
            {
                double sqrtYVar = isFloat ? (float)Math.Sqrt(yVariance) : Math.Sqrt(yVariance);
                var dataSpan = data.AsSpan();
                bool isDouble = typeof(T) == typeof(double);

                for (int f = 0; f < p; f++)
                {
                    if (isDouble)
                    {
                        ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++) xCol[i] = Unsafe.Add(ref dRef, i * p + f);
                    }
                    else
                    {
                        ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                        for (int i = 0; i < n; i++) xCol[i] = Unsafe.Add(ref dRef, i * p + f);
                    }

                    Array.Clear(rowMeans, 0, n);
                    double sumX = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double xi = xCol[i];
                        double acc = 0.0;
                        for (int j = i + 1; j < n; j++)
                        {
                            double d = Math.Abs(xi - xCol[j]);
                            acc += d;
                            rowMeans[j] += d;
                        }
                        rowMeans[i] += acc;
                        sumX += rowMeans[i];
                    }

                    for (int i = 0; i < n; i++) rowMeans[i] *= invN;
                    double grandMeanX = sumX * invNN;

                    double xVarSum = 0.0;
                    double dcovSum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double rmi = rowMeans[i];
                        double xi = xCol[i];
                        int rowOff = i * n;
                        double aii = -2.0 * rmi + grandMeanX;
                        xVarSum += aii * aii;
                        dcovSum += aii * centeredY[rowOff + i];
                        for (int j = i + 1; j < n; j++)
                        {
                            double aij = Math.Abs(xi - xCol[j]) - rmi - rowMeans[j] + grandMeanX;
                            xVarSum += 2.0 * aij * aij;
                            dcovSum += 2.0 * aij * centeredY[rowOff + j];
                        }
                    }

                    double xVariance = xVarSum * invNN;
                    if (isFloat) xVariance = (float)xVariance;
                    if (xVariance > epsilon)
                    {
                        double dcov2 = dcovSum * invNN;
                        if (isFloat)
                        {
                            float denomF = (float)Math.Sqrt(xVariance) * (float)sqrtYVar;
                            scores[f] = (float)Math.Sqrt((float)((float)dcov2 / denomF));
                        }
                        else
                        {
                            double denom = Math.Sqrt(xVariance) * sqrtYVar;
                            scores[f] = Math.Sqrt(dcov2 / denom);
                        }
                    }
                }
            }

            var corrVec = new Vector<T>(p);
            var corrSpan = corrVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(corrSpan));
                for (int f = 0; f < p; f++)
                    Unsafe.Add(ref cRef, f) = scores[f];
            }
            else
            {
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(corrSpan));
                for (int f = 0; f < p; f++)
                    Unsafe.Add(ref cRef, f) = (float)scores[f];
            }

            _distCorrelations = corrVec;
            _selectedIndices = SelectTopKIndicesSorted(scores, p, Math.Min(_nFeaturesToSelect, p));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yVals);
            ArrayPool<double>.Shared.Return(rowMeans);
            ArrayPool<double>.Shared.Return(centeredY);
            ArrayPool<double>.Shared.Return(xCol);
            ArrayPool<double>.Shared.Return(scores);
        }
    }

    private static int[] SelectTopKIndicesSorted(double[] scores, int p, int k) =>
        FilterFastPathOps.TopKIndicesSorted<T>(scores, p, k);

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        FilterFastPathOps.ValidateSelectedColumns(selectedIndices, srcCols);
        int dstCols = selectedIndices.Length;
        var result = new Matrix<T>(rows, dstCols);
        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();

        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
            for (int r = 0; r < rows; r++)
            {
                int sOff = r * srcCols;
                int dOff = r * dstCols;
                for (int c = 0; c < dstCols; c++)
                    Unsafe.Add(ref dRef, dOff + c) = Unsafe.Add(ref sRef, sOff + selectedIndices[c]);
            }
        }

        return result;
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("DistanceCorrelation does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("DistanceCorrelation has not been fitted.");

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
