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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter;

/// <summary>
/// Correlation-based Feature Selection (CFS).
/// </summary>
/// <remarks>
/// <para>
/// CFS evaluates feature subsets by considering both feature-target correlation
/// (relevance) and feature-feature correlation (redundancy). Good subsets have
/// high correlation with the target but low intercorrelation among features.
/// </para>
/// <para><b>For Beginners:</b> CFS looks for features that are strongly related
/// to what you want to predict but not too similar to each other. Having two
/// features that are almost identical doesn't help much - you want diverse
/// information sources that all point toward the target.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CorrelationBasedFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public CorrelationBasedFS(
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
            "CorrelationBasedFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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

        var X = Tensor<T>.FromMatrix(data);

        // Absolute feature-target and feature-feature correlations (0 when a sum of squares is not above 1e-10)
        var featureTargetCorr = engine.TensorAbs(PreprocessingTensorOps.TargetCorrelations(X, Tensor<T>.FromVector(target)));
        var featureCorr = engine.TensorAbs(FeatureScoringTensorOps.CorrelationMatrix(X));

        // Greedy forward selection using CFS merit k * r_cf / sqrt(k + k(k-1) r_ff). For a candidate c added to the
        // selected set S: k * r_cf = sum_S r_f + r_c and k + k(k-1) r_ff = 1 + sum_{S x S} r_ff + 2 sum_S r_fc.
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        var shape = new[] { p };
        var selectedMask = new Tensor<T>(shape);
        var remainingMask = PreprocessingTensorOps.Filled(shape, NumOps.One);
        var scores = new Tensor<T>(shape);
        var zeros = new Tensor<T>(shape);
        var ones = PreprocessingTensorOps.Filled(shape, NumOps.One);
        var excluded = PreprocessingTensorOps.Filled(shape, NumOps.FromDouble(double.NegativeInfinity));
        T one = NumOps.One;
        T two = NumOps.FromDouble(2);
        T epsilon = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var selected = new List<int>();

        while (selected.Count < numToSelect && selected.Count < p)
        {
            var pairSums = engine.Reshape(engine.TensorMatMul(featureCorr, engine.Reshape(selectedMask, new[] { p, 1 })), shape);
            T selectedTargetSum = engine.TensorSum(engine.TensorMultiply(featureTargetCorr, selectedMask));
            T selectedPairSum = engine.TensorSum(engine.TensorMultiply(pairSums, selectedMask));
            var numerators = engine.TensorAddScalar(featureTargetCorr, selectedTargetSum);
            var denominators = engine.TensorSqrt(engine.TensorAddScalar(engine.TensorAddScalar(
                engine.TensorMultiplyScalar(pairSums, two), selectedPairSum), one));
            var usable = engine.TensorGreaterThan(denominators, epsilon);
            var merits = engine.TensorWhere(usable,
                engine.TensorDivide(numerators, engine.TensorWhere(usable, denominators, ones)), zeros);

            // First remaining candidate with the highest merit
            int bestIdx = PreprocessingTensorOps.FirstArgMax(engine.TensorWhere(remainingMask, merits, excluded));
            var pick = engine.Reshape(engine.TensorOneHot<T>(new Tensor<int>(new[] { bestIdx }, new[] { 1 }), p), shape);
            selected.Add(bestIdx);
            scores = engine.TensorWhere(pick, merits, scores);
            selectedMask = engine.TensorAdd(selectedMask, pick);
            remainingMask = engine.TensorSubtract(remainingMask, pick);
        }

        _featureScores = scores.ToVector();
        _selectedIndices = [.. selected.OrderBy(x => x)];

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
            throw new InvalidOperationException("CorrelationBasedFS has not been fitted.");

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
        double tol = NumOps.ToDouble(PreprocessingTensorOps.Tolerance<T>(1e-10));
        double[] xCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] yCentered = ArrayPool<double>.Shared.Rent(n);
        double[] xSxx = ArrayPool<double>.Shared.Rent(p);
        double[] xInvNorm = ArrayPool<double>.Shared.Rent(p);
        double[] rTarget = ArrayPool<double>.Shared.Rent(p);
        double[] rFeat = ArrayPool<double>.Shared.Rent(p * p);
        double[] pairSums = ArrayPool<double>.Shared.Rent(p);
        double[] scores = ArrayPool<double>.Shared.Rent(p);
        byte[] isSelected = ArrayPool<byte>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;
            double meanY = 0.0;
            var ySpan = target.AsSpan();
            bool isDouble = typeof(T) == typeof(double);

            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++) meanY += Unsafe.Add(ref yRef, i);
                meanY *= invN;
                for (int i = 0; i < n; i++) yCentered[i] = Unsafe.Add(ref yRef, i) - meanY;
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++) meanY += Unsafe.Add(ref yRef, i);
                meanY *= invN;
                for (int i = 0; i < n; i++) yCentered[i] = Unsafe.Add(ref yRef, i) - meanY;
            }

            double syy = 0.0;
            for (int i = 0; i < n; i++) syy += yCentered[i] * yCentered[i];
            double yInvNorm = syy > tol ? 1.0 / Math.Sqrt(syy) : 0.0;

            var dataSpan = data.AsSpan();
            for (int f = 0; f < p; f++)
            {
                int colOff = f * n;
                double meanX = 0.0;
                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        xCols[colOff + i] = v;
                        meanX += v;
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        xCols[colOff + i] = v;
                        meanX += v;
                    }
                }

                meanX *= invN;
                double sxx = 0.0;
                double sxy = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dx = xCols[colOff + i] - meanX;
                    xCols[colOff + i] = dx;
                    sxx += dx * dx;
                    sxy += dx * yCentered[i];
                }

                xSxx[f] = sxx;
                if (sxx > tol)
                {
                    double invNx = 1.0 / Math.Sqrt(sxx);
                    xInvNorm[f] = invNx;
                    rTarget[f] = syy > tol ? Math.Abs(sxy * invNx * yInvNorm) : 0.0;
                    rFeat[f * p + f] = 1.0;
                }
                else
                {
                    xInvNorm[f] = 0.0;
                    rTarget[f] = 0.0;
                    rFeat[f * p + f] = 1.0;
                }
            }

            for (int a = 0; a < p; a++)
            {
                if (xSxx[a] <= tol)
                {
                    for (int b = a + 1; b < p; b++)
                    {
                        rFeat[a * p + b] = 0.0;
                        rFeat[b * p + a] = 0.0;
                    }
                    continue;
                }

                int aOff = a * n;
                double invA = xInvNorm[a];
                for (int b = a + 1; b < p; b++)
                {
                    if (xSxx[b] <= tol)
                    {
                        rFeat[a * p + b] = 0.0;
                        rFeat[b * p + a] = 0.0;
                        continue;
                    }

                    int bOff = b * n;
                    double dot = 0.0;
                    for (int i = 0; i < n; i++)
                        dot += xCols[aOff + i] * xCols[bOff + i];
                    double r = Math.Abs(dot * invA * xInvNorm[b]);
                    rFeat[a * p + b] = r;
                    rFeat[b * p + a] = r;
                }
            }

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            Array.Clear(pairSums, 0, p);
            Array.Clear(scores, 0, p);
            Array.Clear(isSelected, 0, p);
            var selected = new int[numToSelect];
            double selectedTargetSum = 0.0;
            double selectedPairSum = 0.0;

            for (int step = 0; step < numToSelect; step++)
            {
                int bestIdx = -1;
                double bestMerit = double.NegativeInfinity;
                for (int f = 0; f < p; f++)
                {
                    if (isSelected[f] != 0) continue;
                    double denom = Math.Sqrt(1.0 + selectedPairSum + 2.0 * pairSums[f]);
                    double merit = denom > tol ? (selectedTargetSum + rTarget[f]) / denom : 0.0;
                    if (bestIdx < 0 || (!double.IsNaN(merit) && (double.IsNaN(bestMerit) || merit > bestMerit)))
                    {
                        bestMerit = merit;
                        bestIdx = f;
                    }
                }

                selected[step] = bestIdx;
                isSelected[bestIdx] = 1;
                scores[bestIdx] = bestMerit;
                selectedTargetSum += rTarget[bestIdx];
                selectedPairSum += 2.0 * pairSums[bestIdx] + rFeat[bestIdx * p + bestIdx];
                int bestRow = bestIdx * p;
                for (int f = 0; f < p; f++)
                    pairSums[f] += rFeat[bestRow + f];
            }

            Array.Sort(selected);
            var sVec = new Vector<T>(p);
            var sSpan = sVec.AsWritableSpan();
            if (isDouble)
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref sRef, f) = scores[f];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref sRef, f) = (float)scores[f];
            }

            _featureScores = sVec;
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(xSxx);
            ArrayPool<double>.Shared.Return(xInvNorm);
            ArrayPool<double>.Shared.Return(rTarget);
            ArrayPool<double>.Shared.Return(rFeat);
            ArrayPool<double>.Shared.Return(pairSums);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<byte>.Shared.Return(isSelected);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = selectedIndices.Length;
        for (int c = 0; c < dstCols; c++)
        {
            if ((uint)selectedIndices[c] >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(data),
                    $"Selected column index {selectedIndices[c]} is out of range for input with {srcCols} columns.");
        }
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
        throw new NotSupportedException("CorrelationBasedFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CorrelationBasedFS has not been fitted.");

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
