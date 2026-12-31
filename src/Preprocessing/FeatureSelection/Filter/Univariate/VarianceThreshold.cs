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

namespace AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate;

/// <summary>
/// Feature selector that removes features with variance below a threshold.
/// </summary>
/// <remarks>
/// <para>
/// VarianceThreshold removes all features whose variance doesn't meet a minimum threshold.
/// Features with low variance are often not informative because they don't vary enough
/// across samples to be useful for prediction.
/// </para>
/// <para><b>For Beginners:</b> If a feature has the same value (or nearly the same value)
/// for all samples, it won't help your model distinguish between different outcomes.
/// This transformer automatically removes such features:
/// - Constant features (all same value) have variance = 0
/// - Near-constant features have very low variance
///
/// Example: A "Country" column that is "USA" for 99.9% of rows provides little information.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class VarianceThreshold<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly double _threshold;

    // Fitted parameters
    private Vector<T>? _variances;
    private int[]? _selectedFeatures;
    private int _nInputFeatures;

    /// <summary>
    /// Gets the variance threshold.
    /// </summary>
    public double Threshold => _threshold;

    /// <summary>
    /// Gets the computed variances for each feature.
    /// </summary>
    public Vector<T>? Variances => _variances;

    /// <summary>
    /// Gets the indices of selected features.
    /// </summary>
    public int[]? SelectedFeatures => _selectedFeatures;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="VarianceThreshold{T}"/>.
    /// </summary>
    /// <param name="threshold">Features with variance below this are removed. Defaults to 0.0.</param>
    /// <param name="columnIndices">The column indices to consider, or null for all columns.</param>
    public VarianceThreshold(
        double threshold = 0.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (threshold < 0)
        {
            throw new ArgumentException("Threshold must be non-negative.", nameof(threshold));
        }

        _threshold = threshold;
    }

    /// <summary>
    /// Computes the variance of each feature.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        if (data.Rows > 0 && _nInputFeatures > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitFastCpu(data);
            return;
        }

        var columnsToProcess = GetColumnsToProcess(_nInputFeatures);
        var processed = new bool[_nInputFeatures];
        foreach (int col in columnsToProcess)
            processed[col] = true;

        // Population variance of every feature; pass-through columns report the largest value
        var computed = FilterStatisticTensorOps.ColumnPopulationVariance(FilterStatisticTensorOps.AsTensor(data));
        var variances = Engine.TensorWhere(
            processed, computed, FilterStatisticTensorOps.FilledLike(computed, NumOps.MaxValue));
        _variances = variances.ToVector();

        // Pass-through columns are always selected; processed ones when their variance is above the threshold
        var aboveThreshold = new bool[_nInputFeatures];
        foreach (int col in FilterStatisticTensorOps.MaskPositions(Engine.TensorGreaterThan(computed, NumOps.FromDouble(_threshold))))
            aboveThreshold[col] = true;

        var selectedList = new List<int>();
        for (int col = 0; col < _nInputFeatures; col++)
        {
            if (!processed[col] || aboveThreshold[col])
                selectedList.Add(col);
        }

        _selectedFeatures = selectedList.ToArray();

        if (_selectedFeatures.Length == 0)
        {
            throw new InvalidOperationException(
                $"No features meet the variance threshold of {_threshold}. " +
                "Consider lowering the threshold or checking your data for constant features.");
        }
    }

    /// <summary>
    /// Removes features with variance below the threshold.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The data with low-variance features removed.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedFeatures is null)
        {
            throw new InvalidOperationException("Selector has not been fitted.");
        }

        if (data.Rows > 0 && _selectedFeatures.Length > 0 &&
            Engine.GetType() == typeof(CpuEngine) &&
            !GraphMode.IsActive &&
            GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsFastCpu(data, _selectedFeatures);
        }

        return FilterStatisticTensorOps.SelectColumns(data, _selectedFeatures);
    }

    private void FitFastCpu(Matrix<T> data)
    {
        int n = data.Rows;
        int p = _nInputFeatures;
        var columnsToProcess = GetColumnsToProcess(p);
        byte[] processed = ArrayPool<byte>.Shared.Rent(p);
        int[] selectedBuf = ArrayPool<int>.Shared.Rent(p);

        try
        {
            Array.Clear(processed, 0, p);
            for (int i = 0; i < columnsToProcess.Length; i++)
                processed[columnsToProcess[i]] = 1;

            var dataSpan = data.AsSpan();
            bool isDouble = typeof(T) == typeof(double);
            var varVec = new Vector<T>(p);
            int selCount = 0;

            if (isDouble)
            {
                double[] means = ArrayPool<double>.Shared.Rent(p);
                double[] variances = ArrayPool<double>.Shared.Rent(p);
                try
                {
                    Array.Clear(means, 0, p);
                    Array.Clear(variances, 0, p);
                    double invN = 1.0 / n;
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                    ref double mRef = ref MemoryMarshal.GetReference(means.AsSpan());
                    ref double varRef = ref MemoryMarshal.GetReference(variances.AsSpan());
                    int simdWidth = System.Numerics.Vector<double>.Count;
                    int vecLimit = p - simdWidth;

                    for (int r = 0; r < n; r++)
                    {
                        int rowOff = r * p;
                        int c = 0;
                        if (p >= simdWidth)
                        {
                            for (; c <= vecLimit; c += simdWidth)
                            {
                                var vSrc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, rowOff + c)));
                                var vAcc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, c)));
                                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, c)), vAcc + vSrc);
                            }
                        }
                        for (; c < p; c++)
                            Unsafe.Add(ref mRef, c) += Unsafe.Add(ref dRef, rowOff + c);
                    }

                    {
                        int c = 0;
                        if (p >= simdWidth)
                        {
                            var vInvN = new System.Numerics.Vector<double>(invN);
                            for (; c <= vecLimit; c += simdWidth)
                            {
                                var vAcc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, c)));
                                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, c)), vAcc * vInvN);
                            }
                        }
                        for (; c < p; c++)
                            Unsafe.Add(ref mRef, c) *= invN;
                    }

                    for (int r = 0; r < n; r++)
                    {
                        int rowOff = r * p;
                        int c = 0;
                        if (p >= simdWidth)
                        {
                            for (; c <= vecLimit; c += simdWidth)
                            {
                                var vSrc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, rowOff + c)));
                                var vMean = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, c)));
                                var vDiff = vSrc - vMean;
                                var vSqAcc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref varRef, c)));
                                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref varRef, c)), vSqAcc + vDiff * vDiff);
                            }
                        }
                        for (; c < p; c++)
                        {
                            double diff = Unsafe.Add(ref dRef, rowOff + c) - Unsafe.Add(ref mRef, c);
                            Unsafe.Add(ref varRef, c) += diff * diff;
                        }
                    }

                    ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(varVec.AsWritableSpan()));
                    for (int c = 0; c < p; c++)
                    {
                        double v = Unsafe.Add(ref varRef, c) * invN;
                        if (processed[c] != 0)
                        {
                            Unsafe.Add(ref vRef, c) = v;
                            if (v > _threshold) selectedBuf[selCount++] = c;
                        }
                        else
                        {
                            Unsafe.Add(ref vRef, c) = double.MaxValue;
                            selectedBuf[selCount++] = c;
                        }
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(means);
                    ArrayPool<double>.Shared.Return(variances);
                }
            }
            else
            {
                float[] meansF = ArrayPool<float>.Shared.Rent(p);
                float[] variancesF = ArrayPool<float>.Shared.Rent(p);
                try
                {
                    Array.Clear(meansF, 0, p);
                    Array.Clear(variancesF, 0, p);
                    float nF = n;
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                    ref float mRef = ref MemoryMarshal.GetReference(meansF.AsSpan());
                    ref float varRef = ref MemoryMarshal.GetReference(variancesF.AsSpan());
                    int simdWidth = System.Numerics.Vector<float>.Count;
                    int vecLimit = p - simdWidth;

                    for (int r = 0; r < n; r++)
                    {
                        int rowOff = r * p;
                        int c = 0;
                        if (p >= simdWidth)
                        {
                            for (; c <= vecLimit; c += simdWidth)
                            {
                                var vSrc = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, rowOff + c)));
                                var vAcc = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref mRef, c)));
                                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref mRef, c)), vAcc + vSrc);
                            }
                        }
                        for (; c < p; c++)
                            Unsafe.Add(ref mRef, c) += Unsafe.Add(ref dRef, rowOff + c);
                    }

                    for (int c = 0; c < p; c++) Unsafe.Add(ref mRef, c) /= nF;

                    for (int r = 0; r < n; r++)
                    {
                        int rowOff = r * p;
                        int c = 0;
                        if (p >= simdWidth)
                        {
                            for (; c <= vecLimit; c += simdWidth)
                            {
                                var vSrc = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, rowOff + c)));
                                var vMean = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref mRef, c)));
                                var vDiff = vSrc - vMean;
                                var vSqAcc = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref varRef, c)));
                                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref varRef, c)), vSqAcc + vDiff * vDiff);
                            }
                        }
                        for (; c < p; c++)
                        {
                            float diff = Unsafe.Add(ref dRef, rowOff + c) - Unsafe.Add(ref mRef, c);
                            Unsafe.Add(ref varRef, c) += diff * diff;
                        }
                    }

                    float threshF = (float)_threshold;
                    ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(varVec.AsWritableSpan()));
                    for (int c = 0; c < p; c++)
                    {
                        float v = Unsafe.Add(ref varRef, c) / nF;
                        if (processed[c] != 0)
                        {
                            Unsafe.Add(ref vRef, c) = v;
                            if (v > threshF) selectedBuf[selCount++] = c;
                        }
                        else
                        {
                            Unsafe.Add(ref vRef, c) = float.MaxValue;
                            selectedBuf[selCount++] = c;
                        }
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(meansF);
                    ArrayPool<float>.Shared.Return(variancesF);
                }
            }

            _variances = varVec;
            var selected = new int[selCount];
            Array.Copy(selectedBuf, 0, selected, 0, selCount);
            _selectedFeatures = selected;

            if (_selectedFeatures.Length == 0)
            {
                throw new InvalidOperationException(
                    $"No features meet the variance threshold of {_threshold}. " +
                    "Consider lowering the threshold or checking your data for constant features.");
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(processed);
            ArrayPool<int>.Shared.Return(selectedBuf);
        }
    }

    private static Matrix<T> SelectColumnsFastCpu(Matrix<T> data, int[] selectedIndices)
    {
        int rows = data.Rows;
        int srcCols = data.Columns;
        int dstCols = selectedIndices.Length;
        bool isIdentity = dstCols == srcCols;
        for (int c = 0; c < dstCols; c++)
        {
            int col = selectedIndices[c];
            if ((uint)col >= (uint)srcCols)
                throw new ArgumentOutOfRangeException(nameof(selectedIndices),
                    $"Selected column index {col} is out of range for matrix with {srcCols} columns.");
            if (isIdentity && col != c)
                isIdentity = false;
        }
        var result = new Matrix<T>(rows, dstCols);
        var srcSpan = data.AsSpan();
        var dstSpan = result.AsWritableSpan();
        if (isIdentity)
        {
            srcSpan.CopyTo(dstSpan);
            return result;
        }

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

    /// <summary>
    /// Inverse transformation is not supported.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("VarianceThreshold does not support inverse transformation.");
    }

    /// <summary>
    /// Gets a boolean mask indicating which features are selected.
    /// </summary>
    /// <returns>Array where true indicates the feature is selected.</returns>
    public bool[] GetSupportMask()
    {
        if (_selectedFeatures is null || _variances is null)
        {
            throw new InvalidOperationException("Selector has not been fitted.");
        }

        var mask = new bool[_nInputFeatures];
        var selectedSet = new HashSet<int>(_selectedFeatures);

        for (int i = 0; i < _nInputFeatures; i++)
        {
            mask[i] = selectedSet.Contains(i);
        }

        return mask;
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedFeatures is null)
        {
            return Array.Empty<string>();
        }

        var names = new string[_selectedFeatures.Length];
        for (int i = 0; i < _selectedFeatures.Length; i++)
        {
            int col = _selectedFeatures[i];
            names[i] = inputFeatureNames is not null && col < inputFeatureNames.Length
                ? inputFeatureNames[col]
                : $"x{col}";
        }

        return names;
    }
}
