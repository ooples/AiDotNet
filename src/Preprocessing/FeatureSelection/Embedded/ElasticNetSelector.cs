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
/// Elastic Net (L1+L2) regularization-based feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Combines L1 (Lasso) and L2 (Ridge) penalties to perform feature selection
/// while handling correlated features better than pure Lasso. The l1_ratio
/// parameter controls the mix of L1 and L2 penalties.
/// </para>
/// <para><b>For Beginners:</b> Elastic Net is like having both a strict budget (L1)
/// and a preference for simpler solutions (L2). This combination works well when
/// features are correlated - pure Lasso might arbitrarily pick one from a group
/// of correlated features, but Elastic Net tends to select or exclude them together.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ElasticNetSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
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
    public Vector<T>? Coefficients => _coefficients;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ElasticNetSelector(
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
        if (alpha < 0)
            throw new ArgumentException("Alpha must be non-negative.", nameof(alpha));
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
            "ElasticNetSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
        var X = FeatureScoringTensorOps.Standardize(Tensor<T>.FromMatrix(data), out var stds);
        var y = FeatureScoringTensorOps.Center(Tensor<T>.FromVector(target));

        // Coordinate descent: beta_j = S(rho, l1) / (||x_j||^2 + l2) when that denominator is above 1e-10
        T l1Penalty = NumOps.FromDouble(_alpha * _l1Ratio * n);
        T l2Penalty = NumOps.FromDouble(_alpha * (1 - _l1Ratio) * n);
        T floor = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var none = new Tensor<T>(new[] { 1 });
        var denominators = engine.TensorAddScalar(engine.ReduceSum(engine.TensorSquare(X), new[] { 0 }, false), l2Penalty);
        var beta = FeatureScoringTensorOps.CoordinateDescent(X, y, _maxIterations, _tolerance, (rho, j) =>
        {
            var denom = engine.TensorSlice(denominators, new[] { j }, new[] { 1 });
            return engine.TensorWhere(engine.TensorGreaterThan(denom, floor),
                engine.TensorDivide(FeatureScoringTensorOps.SoftThreshold(rho, l1Penalty), denom), none);
        }, out _);

        // Un-standardize coefficients
        var coefficients = engine.TensorDivide(beta, stds);
        _coefficients = coefficients.ToVector();

        // Select top features
        int nToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(engine.TensorAbs(coefficients), nToSelect);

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

            double l1Penalty = _alpha * _l1Ratio * n;
            double l2Penalty = _alpha * (1.0 - _l1Ratio) * n;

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

                    double rho = dot + oldBeta * sqNorms[j];
                    double denom = sqNorms[j] + l2Penalty;
                    double newBeta = 0.0;
                    if (denom > 1e-10)
                    {
                        double absRho = Math.Abs(rho);
                        if (absRho > l1Penalty)
                            newBeta = (rho > 0.0 ? (absRho - l1Penalty) : -(absRho - l1Penalty)) / denom;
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

            int nToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = ArrayPool<int>.Shared.Rent(p);
            try
            {
                for (int j = 0; j < p; j++) order[j] = j;
                Array.Sort(order, 0, p, Comparer<int>.Create((aIdx, bIdx) =>
                {
                    int cmp = Math.Abs(beta[bIdx]).CompareTo(Math.Abs(beta[aIdx]));
                    return cmp != 0 ? cmp : aIdx.CompareTo(bIdx);
                }));
                var selected = new int[nToSelect];
                Array.Copy(order, 0, selected, 0, nToSelect);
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
            throw new InvalidOperationException("ElasticNetSelector has not been fitted.");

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
        throw new NotSupportedException("ElasticNetSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ElasticNetSelector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return Array.Empty<string>();

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
