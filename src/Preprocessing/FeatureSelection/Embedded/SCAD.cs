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
/// Smoothly Clipped Absolute Deviation (SCAD) penalty for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// SCAD is a non-convex penalty that addresses the bias problem of LASSO.
/// It applies the same penalty as LASSO for small coefficients but reduces
/// the penalty for large coefficients, leading to nearly unbiased estimates.
/// </para>
/// <para><b>For Beginners:</b> LASSO tends to shrink large coefficients too much
/// (bias). SCAD fixes this by penalizing large coefficients less aggressively
/// while still shrinking small ones to zero. This gives you better estimates
/// of important feature effects.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SCAD<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _lambda;
    private readonly double _a; // SCAD parameter (typically 3.7)
    private readonly int _maxIterations;
    private readonly double _tolerance;

    private Vector<T>? _coefficients;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Lambda => _lambda;
    public double A => _a;
    public Vector<T>? Coefficients => _coefficients;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public SCAD(
        int nFeaturesToSelect = 10,
        double lambda = 0.1,
        double a = 3.7,
        int maxIterations = 100,
        double tolerance = 1e-6,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (lambda < 0)
            throw new ArgumentException("Lambda must be non-negative.", nameof(lambda));
        if (a <= 2)
            throw new ArgumentException("Parameter 'a' must be greater than 2.", nameof(a));

        _nFeaturesToSelect = nFeaturesToSelect;
        _lambda = lambda;
        _a = a;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "SCAD requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitDirectCpu(data, target, n, p);
            return;
        }

        var engine = Engine;

        // Standardize data (population std; a near-zero std is replaced by 1) and center the target
        var X = FeatureScoringTensorOps.Standardize(Tensor<T>.FromMatrix(data), out _);
        var y = FeatureScoringTensorOps.Center(Tensor<T>.FromVector(target));

        // Coordinate descent with SCAD penalty on the partial residual correlation rho = x_j . r_j / n
        T count = NumOps.FromDouble(n);
        var coefficients = FeatureScoringTensorOps.CoordinateDescent(X, y, _maxIterations, _tolerance,
            (rho, j) => FeatureScoringTensorOps.ScadThreshold(engine.TensorDivideScalar(rho, count), _lambda, _a), out _);
        _coefficients = coefficients.ToVector();

        // Select features with non-zero coefficients (largest first); fall back to the top correlations
        var magnitude = engine.TensorAbs(coefficients);
        var nonZero = new HashSet<int>(PreprocessingTensorOps.MaskPositions(
            engine.TensorGreaterThan(magnitude, PreprocessingTensorOps.Tolerance<T>(1e-10))));
        if (nonZero.Count == 0)
        {
            var correlations = engine.TensorAbs(PreprocessingTensorOps.TargetCorrelations(
                Tensor<T>.FromMatrix(data), Tensor<T>.FromVector(target)));
            _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(correlations, Math.Min(_nFeaturesToSelect, p));
        }
        else
        {
            _selectedIndices = PreprocessingTensorOps.StableOrder(magnitude, descending: true)
                .Where(j => nonZero.Contains(j))
                .Take(_nFeaturesToSelect)
                .OrderBy(x => x)
                .ToArray();
        }

        IsFitted = true;
    }

    private void FitDirectCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        ref double dData = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
        ref float fData = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
        ref double dTarget = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
        ref float fTarget = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));

        double[] xCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] sqNorms = ArrayPool<double>.Shared.Rent(p);
        double[] rawSqNorms = ArrayPool<double>.Shared.Rent(p);
        double[] residual = ArrayPool<double>.Shared.Rent(n);
        double[] yCentered = ArrayPool<double>.Shared.Rent(n);
        double[] beta = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(beta, 0, p);

            double yMean = 0.0;
            for (int i = 0; i < n; i++)
                yMean += isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
            yMean /= n;
            double ySqNorm = 0.0;
            for (int i = 0; i < n; i++)
            {
                double yc = (isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i)) - yMean;
                yCentered[i] = yc;
                residual[i] = yc;
                ySqNorm += yc * yc;
            }

            double invN = 1.0 / n;
            for (int j = 0; j < p; j++)
            {
                int colOff = j * n;
                double mean = 0.0;
                if (isDouble)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dData, i * p + j);
                        xCols[colOff + i] = v;
                        mean += v;
                    }
                }
                else
                {
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref fData, i * p + j);
                        xCols[colOff + i] = v;
                        mean += v;
                    }
                }
                mean *= invN;

                double varSum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double c = xCols[colOff + i] - mean;
                    xCols[colOff + i] = c;
                    varSum += c * c;
                }
                rawSqNorms[j] = varSum;
                double std = Math.Sqrt(varSum * invN);
                if (std < 1e-10)
                {
                    sqNorms[j] = varSum;
                }
                else
                {
                    double invStd = 1.0 / std;
                    double sn = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double sv = xCols[colOff + i] * invStd;
                        xCols[colOff + i] = sv;
                        sn += sv * sv;
                    }
                    sqNorms[j] = sn;
                }
            }

            double twoLambda = 2.0 * _lambda;
            double aLambda = _a * _lambda;
            double aMinus1 = _a - 1.0;
            double invAMinus2 = 1.0 / (_a - 2.0);

            for (int iter = 0; iter < _maxIterations; iter++)
            {
                double maxChange = 0.0;
                for (int j = 0; j < p; j++)
                {
                    double oldBeta = beta[j];
                    int colOff = j * n;
                    double dot = 0.0;
                    for (int i = 0; i < n; i++)
                        dot += xCols[colOff + i] * residual[i];

                    double z = (dot + oldBeta * sqNorms[j]) * invN;
                    double absZ = Math.Abs(z);
                    double newBeta;
                    if (absZ <= twoLambda)
                    {
                        if (absZ > _lambda)
                            newBeta = z > 0.0 ? (absZ - _lambda) : -(absZ - _lambda);
                        else
                            newBeta = 0.0;
                    }
                    else if (absZ <= aLambda)
                    {
                        double sgn = z > 0.0 ? 1.0 : (z < 0.0 ? -1.0 : 0.0);
                        newBeta = (aMinus1 * z - sgn * aLambda) * invAMinus2;
                    }
                    else
                    {
                        newBeta = z;
                    }

                    double delta = newBeta - oldBeta;
                    if (delta != 0.0)
                    {
                        for (int i = 0; i < n; i++)
                            residual[i] -= xCols[colOff + i] * delta;
                        beta[j] = newBeta;
                        double absDelta = Math.Abs(delta);
                        if (absDelta > maxChange) maxChange = absDelta;
                    }
                }

                if (maxChange < _tolerance)
                    break;
            }

            var coefVec = new Vector<T>(p);
            var coefSpan = coefVec.AsWritableSpan();
            if (isDouble)
            {
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(coefSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = beta[j];
            }
            else
            {
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coefSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref dst, j) = (float)beta[j];
            }
            _coefficients = coefVec;

            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                int nonZeroCount = 0;
                for (int j = 0; j < p; j++)
                {
                    if (Math.Abs(beta[j]) > 1e-10)
                        order[nonZeroCount++] = j;
                }

                if (nonZeroCount > 0)
                {
                    Array.Sort(order, 0, nonZeroCount, Comparer<int>.Create((aIdx, bIdx) =>
                    {
                        int cmp = Math.Abs(beta[bIdx]).CompareTo(Math.Abs(beta[aIdx]));
                        return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                    }));
                    int take = Math.Min(_nFeaturesToSelect, nonZeroCount);
                    var selected = new int[take];
                    Array.Copy(order, 0, selected, 0, take);
                    Array.Sort(selected);
                    _selectedIndices = selected;
                }
                else
                {
                    double[] corrs = ArrayPool<double>.Shared.Rent(p);
                    try
                    {
                        for (int j = 0; j < p; j++)
                        {
                            order[j] = j;
                            if (rawSqNorms[j] > 1e-10 && ySqNorm > 1e-10)
                            {
                                double denom = Math.Sqrt(sqNorms[j] * ySqNorm);
                                if (denom > 1e-10)
                                {
                                    int colOff = j * n;
                                    double dot = 0.0;
                                    for (int i = 0; i < n; i++)
                                        dot += xCols[colOff + i] * yCentered[i];
                                    corrs[j] = Math.Abs(dot / denom);
                                }
                                else
                                {
                                    corrs[j] = 0.0;
                                }
                            }
                            else
                            {
                                corrs[j] = 0.0;
                            }
                        }
                        Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                        {
                            int cmp = corrs[bIdx].CompareTo(corrs[aIdx]);
                            return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                        }));
                        int take = Math.Min(_nFeaturesToSelect, p);
                        var selected = new int[take];
                        Array.Copy(order, 0, selected, 0, take);
                        Array.Sort(selected);
                        _selectedIndices = selected;
                    }
                    finally
                    {
                        ArrayPool<double>.Shared.Return(corrs);
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(order);
            }

            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(sqNorms);
            ArrayPool<double>.Shared.Return(rawSqNorms);
            ArrayPool<double>.Shared.Return(residual);
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(beta);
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
            throw new InvalidOperationException("SCAD has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < n; i++)
                {
                    int sRow = i * p;
                    int dRow = i * k;
                    for (int c = 0; c < k; c++)
                        Unsafe.Add(ref dst, dRow + c) = Unsafe.Add(ref src, sRow + _selectedIndices[c]);
                }
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("SCAD does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("SCAD has not been fitted.");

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
