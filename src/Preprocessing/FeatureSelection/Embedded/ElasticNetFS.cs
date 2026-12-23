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
/// Elastic Net-based feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Elastic Net combines L1 (LASSO) and L2 (Ridge) regularization to select
/// features while handling correlated features better than pure LASSO.
/// Features with non-zero coefficients are selected.
/// </para>
/// <para><b>For Beginners:</b> Elastic Net is like LASSO but smarter about groups
/// of related features. Instead of picking just one from a correlated group (like
/// LASSO does), it can keep several if they're all useful. This is great when you
/// have features that measure similar things.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ElasticNetFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _alpha;
    private readonly double _l1Ratio;
    private readonly int _maxIterations;
    private readonly double _tolerance;

    private Vector<T>? _coefficients;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double Alpha => _alpha;
    public double L1Ratio => _l1Ratio;
    public int MaxIterations => _maxIterations;
    public double Tolerance => _tolerance;
    public Vector<T>? Coefficients => _coefficients;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ElasticNetFS(
        int nFeaturesToSelect = 10,
        double alpha = 1.0,
        double l1Ratio = 0.5,
        int maxIterations = 1000,
        double tolerance = 1e-4,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (alpha <= 0)
            throw new ArgumentException("Alpha must be positive.", nameof(alpha));
        if (l1Ratio < 0 || l1Ratio > 1)
            throw new ArgumentException("L1 ratio must be between 0 and 1.", nameof(l1Ratio));

        _nFeaturesToSelect = nFeaturesToSelect;
        _alpha = alpha;
        _l1Ratio = l1Ratio;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ElasticNetFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        // Standardize features (population std; a near-zero std is replaced by 1) and center the target
        var xStandardized = FeatureScoringTensorOps.Standardize(Tensor<T>.FromMatrix(data), out var xStds);
        var yCentered = FeatureScoringTensorOps.Center(Tensor<T>.FromVector(target));

        // Coordinate descent for Elastic Net on the 1/(2n)-scaled objective (as in sklearn ElasticNet):
        // beta_j = S(x_j . r / n, alpha * l1Ratio) / (1 + alpha * (1 - l1Ratio)) for standardized x_j
        T count = NumOps.FromDouble(n);
        T l1Penalty = NumOps.FromDouble(_alpha * _l1Ratio);
        T l2Scale = NumOps.FromDouble(1 + _alpha * (1 - _l1Ratio));
        var coefficients = FeatureScoringTensorOps.CoordinateDescent(xStandardized, yCentered, _maxIterations, _tolerance,
            (rho, j) => engine.TensorDivideScalar(
                FeatureScoringTensorOps.SoftThreshold(engine.TensorDivideScalar(rho, count), l1Penalty), l2Scale), out _);

        // Rescale coefficients back to original scale
        coefficients = engine.TensorDivide(coefficients, xStds);
        _coefficients = coefficients.ToVector();

        // Select features with largest absolute coefficients
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(engine.TensorAbs(coefficients), numToSelect);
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
        double[] stds = ArrayPool<double>.Shared.Rent(p);
        double[] sqNorms = ArrayPool<double>.Shared.Rent(p);
        double[] residual = ArrayPool<double>.Shared.Rent(n);
        double[] beta = ArrayPool<double>.Shared.Rent(p);

        try
        {
            Array.Clear(beta, 0, p);

            double yMean = 0.0;
            for (int i = 0; i < n; i++)
                yMean += isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i);
            yMean /= n;
            for (int i = 0; i < n; i++)
                residual[i] = (isDouble ? Unsafe.Add(ref dTarget, i) : Unsafe.Add(ref fTarget, i)) - yMean;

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
                mean /= n;

                double varSum = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double c = xCols[colOff + i] - mean;
                    xCols[colOff + i] = c;
                    varSum += c * c;
                }
                double std = Math.Sqrt(varSum * invN);
                if (std < 1e-10)
                {
                    stds[j] = 1.0;
                    sqNorms[j] = varSum;
                }
                else
                {
                    stds[j] = std;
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

            double l1Penalty = _alpha * _l1Ratio;
            double invL2Scale = 1.0 / (1.0 + _alpha * (1.0 - _l1Ratio));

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
                    double newBeta = absZ > l1Penalty
                        ? (z > 0.0 ? (absZ - l1Penalty) : -(absZ - l1Penalty)) * invL2Scale
                        : 0.0;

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

            for (int j = 0; j < p; j++)
                beta[j] /= stds[j];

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

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = Math.Abs(beta[bIdx]).CompareTo(Math.Abs(beta[aIdx]));
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                }));
                var selected = new int[numToSelect];
                Array.Copy(order, 0, selected, 0, numToSelect);
                Array.Sort(selected);
                _selectedIndices = selected;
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
            ArrayPool<double>.Shared.Return(stds);
            ArrayPool<double>.Shared.Return(sqNorms);
            ArrayPool<double>.Shared.Return(residual);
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
            throw new InvalidOperationException("ElasticNetFS has not been fitted.");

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
        throw new NotSupportedException("ElasticNetFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ElasticNetFS has not been fitted.");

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
