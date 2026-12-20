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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate;

/// <summary>
/// Correlation-based Feature Selection (CFS) for selecting feature subsets.
/// </summary>
/// <remarks>
/// <para>
/// CFS evaluates feature subsets based on a heuristic: good feature sets contain
/// features highly correlated with the class but uncorrelated with each other.
/// Uses greedy forward selection with the CFS merit function.
/// </para>
/// <para><b>For Beginners:</b> CFS looks for features that are good at predicting
/// the target but aren't redundant with each other. If two features give the same
/// information, CFS keeps only one. This prevents selecting features that are
/// copies of each other while maximizing predictive power.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;

    private Vector<T>? _featureClassCorrelations;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public Vector<T>? FeatureClassCorrelations => _featureClassCorrelations;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public CFS(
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
            "CFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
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
            FitFastCpu(data, target, n, p);
            IsFitted = true;
            return;
        }

        var x = FilterStatisticTensorOps.AsTensor(data);
        // |r| with the target and between features, on columns scaled to unit largest deviation: the raw centred sums
        // of squares overflow Half once a deviation passes 256 (r came out NaN); 0 for a constant column
        var classCorrelation = FeatureScoringTensorOps.AbsoluteCorrelation(x, FilterStatisticTensorOps.AsTensor(target));
        var interCorrelation = Engine.TensorAbs(FeatureScoringTensorOps.UnitDeviationCorrelationMatrix(x));
        _featureClassCorrelations = classCorrelation.ToVector();

        // greedy forward selection; accumulators are broadcast over the [p] candidates
        T one = NumOps.One;
        T two = NumOps.FromDouble(2);
        var zero = FilterStatisticTensorOps.FilledLike(classCorrelation, NumOps.Zero);
        var count = FilterStatisticTensorOps.FilledLike(classCorrelation, one);
        var selectedClass = zero;
        var selectedPairs = zero;
        var withSelected = zero;
        var (selected, _) = DiscreteInformation<T>.Greedy(p, _nFeaturesToSelect, chosen =>
        {
            if (chosen.Count > 0)
            {
                int last = chosen[chosen.Count - 1];
                selectedClass = Engine.TensorAdd(selectedClass, Broadcast(classCorrelation, last, p));
                selectedPairs = Engine.TensorAdd(selectedPairs, Broadcast(withSelected, last, p));
                withSelected = Engine.TensorAdd(withSelected, PreprocessingTensorOps.ColumnVector(interCorrelation, last));
                count = Engine.TensorAddScalar(count, one);
            }

            var pairSum = Engine.TensorMultiplyScalar(Engine.TensorAdd(selectedPairs, withSelected), two);
            return FilterStatisticTensorOps.GuardedDivide(
                Engine.TensorAdd(selectedClass, classCorrelation),
                Engine.TensorSqrt(Engine.TensorAdd(count, pairSum)), 1e-10, NumOps.Zero);
        });

        _selectedIndices = selected;
        IsFitted = true;
    }

    // entry `index` of a [p] tensor repeated p times
    private Tensor<T> Broadcast(Tensor<T> values, int index, int p) =>
        Engine.TensorBroadcastTo(FeatureScoringTensorOps.Entries(values, new[] { index }), new[] { p });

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
            throw new InvalidOperationException("CFS has not been fitted.");

        if (data.Rows > 0 && _selectedIndices.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedIndices);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitFastCpu(Matrix<T> data, Vector<T> target, int n, int p)
    {
        double[] xCols = ArrayPool<double>.Shared.Rent(p * n);
        double[] yCentered = ArrayPool<double>.Shared.Rent(n);
        double[] xInvNorm = ArrayPool<double>.Shared.Rent(p);
        double[] rTarget = ArrayPool<double>.Shared.Rent(p);
        double[] rFeat = ArrayPool<double>.Shared.Rent(p * p);
        double[] withSelected = ArrayPool<double>.Shared.Rent(p);
        byte[] isSelected = ArrayPool<byte>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;
            double meanY = 0.0;
            var ySpan = target.AsSpan();
            bool isDouble = typeof(T) == typeof(double);

            double minY = double.PositiveInfinity;
            double maxY = double.NegativeInfinity;
            if (isDouble)
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    if (v < minY) minY = v;
                    if (v > maxY) maxY = v;
                    meanY += v;
                }
                meanY *= invN;
                for (int i = 0; i < n; i++) yCentered[i] = Unsafe.Add(ref yRef, i) - meanY;
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(ySpan));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref yRef, i);
                    if (v < minY) minY = v;
                    if (v > maxY) maxY = v;
                    meanY += v;
                }
                meanY *= invN;
                for (int i = 0; i < n; i++) yCentered[i] = Unsafe.Add(ref yRef, i) - meanY;
            }

            double yInvNorm = 0.0;
            if (minY != maxY)
            {
                double yScale = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double a = Math.Abs(yCentered[i]);
                    if (a > yScale) yScale = a;
                }
                if (yScale > 0.0)
                {
                    double syy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double u = yCentered[i] / yScale;
                        yCentered[i] = u;
                        syy += u * u;
                    }
                    if (syy > 0.0) yInvNorm = 1.0 / Math.Sqrt(syy);
                }
            }

            var dataSpan = data.AsSpan();
            for (int f = 0; f < p; f++)
            {
                int colOff = f * n;
                double meanX = 0.0;
                double minX = double.PositiveInfinity;
                double maxX = double.NegativeInfinity;
                if (isDouble)
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref dRef, i * p + f);
                        xCols[colOff + i] = v;
                        if (v < minX) minX = v;
                        if (v > maxX) maxX = v;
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
                        if (v < minX) minX = v;
                        if (v > maxX) maxX = v;
                        meanX += v;
                    }
                }

                if (minX == maxX)
                {
                    xInvNorm[f] = 0.0;
                    rTarget[f] = 0.0;
                    rFeat[f * p + f] = 0.0;
                    continue;
                }

                meanX *= invN;
                double xScale = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double dx = xCols[colOff + i] - meanX;
                    xCols[colOff + i] = dx;
                    double a = Math.Abs(dx);
                    if (a > xScale) xScale = a;
                }

                if (xScale > 0.0)
                {
                    double sxx = 0.0;
                    double sxy = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double u = xCols[colOff + i] / xScale;
                        xCols[colOff + i] = u;
                        sxx += u * u;
                        sxy += u * yCentered[i];
                    }
                    if (sxx > 0.0)
                    {
                        double invNx = 1.0 / Math.Sqrt(sxx);
                        xInvNorm[f] = invNx;
                        rTarget[f] = yInvNorm > 0.0 ? Math.Abs(sxy * invNx * yInvNorm) : 0.0;
                        rFeat[f * p + f] = 1.0;
                    }
                    else
                    {
                        xInvNorm[f] = 0.0;
                        rTarget[f] = 0.0;
                        rFeat[f * p + f] = 0.0;
                    }
                }
                else
                {
                    xInvNorm[f] = 0.0;
                    rTarget[f] = 0.0;
                    rFeat[f * p + f] = 0.0;
                }
            }

            for (int a = 0; a < p; a++)
            {
                double invA = xInvNorm[a];
                if (invA == 0.0)
                {
                    for (int b = a + 1; b < p; b++)
                    {
                        rFeat[a * p + b] = 0.0;
                        rFeat[b * p + a] = 0.0;
                    }
                    continue;
                }

                int aOff = a * n;
                for (int b = a + 1; b < p; b++)
                {
                    double invB = xInvNorm[b];
                    if (invB == 0.0)
                    {
                        rFeat[a * p + b] = 0.0;
                        rFeat[b * p + a] = 0.0;
                        continue;
                    }

                    int bOff = b * n;
                    double dot = 0.0;
                    for (int i = 0; i < n; i++)
                        dot += xCols[aOff + i] * xCols[bOff + i];
                    double r = Math.Abs(dot * invA * invB);
                    rFeat[a * p + b] = r;
                    rFeat[b * p + a] = r;
                }
            }

            var corrVec = new Vector<T>(p);
            var corrSpan = corrVec.AsWritableSpan();
            if (isDouble)
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(corrSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref cRef, f) = rTarget[f];
            }
            else
            {
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(corrSpan));
                for (int f = 0; f < p; f++) Unsafe.Add(ref cRef, f) = (float)rTarget[f];
            }
            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            Array.Clear(withSelected, 0, p);
            Array.Clear(isSelected, 0, p);
            var selected = new int[numToSelect];
            double selectedClass = 0.0;
            double selectedPairs = 0.0;

            for (int step = 0; step < numToSelect; step++)
            {
                double count = step + 1.0;
                int bestIdx = -1;
                double bestMerit = double.NegativeInfinity;
                bool bestValid = false;
                for (int f = 0; f < p; f++)
                {
                    if (isSelected[f] != 0) continue;
                    double denom = Math.Sqrt(count + 2.0 * (selectedPairs + withSelected[f]));
                    double merit = denom > 1e-10 ? (selectedClass + rTarget[f]) / denom : 0.0;
                    bool valid = !double.IsNaN(merit);
                    if (bestIdx < 0 || (!bestValid && valid) || (valid && merit > bestMerit))
                    {
                        bestMerit = merit;
                        bestIdx = f;
                        bestValid = valid;
                    }
                }

                selected[step] = bestIdx;
                isSelected[bestIdx] = 1;
                selectedClass += rTarget[bestIdx];
                selectedPairs += withSelected[bestIdx];
                int bestRow = bestIdx * p;
                for (int f = 0; f < p; f++)
                    withSelected[f] += rFeat[bestRow + f];
            }

            Array.Sort(selected);
            _featureClassCorrelations = corrVec;
            _selectedIndices = selected;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(xCols);
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(xInvNorm);
            ArrayPool<double>.Shared.Return(rTarget);
            ArrayPool<double>.Shared.Return(rFeat);
            ArrayPool<double>.Shared.Return(withSelected);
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
                throw new ArgumentOutOfRangeException(nameof(selectedIndices), $"Column index {selectedIndices[c]} is out of range [0, {srcCols}).");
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
        throw new NotSupportedException("CFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CFS has not been fitted.");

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
