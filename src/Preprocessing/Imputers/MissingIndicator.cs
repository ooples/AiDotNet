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
using AiDotNet.Preprocessing.Scalers;

namespace AiDotNet.Preprocessing.Imputers;

/// <summary>
/// Creates binary indicator features for missing values.
/// </summary>
/// <remarks>
/// <para>
/// MissingIndicator transforms a dataset by adding binary columns that indicate
/// where values were missing. This is useful when the fact that a value is missing
/// is itself informative for the model.
/// </para>
/// <para><b>For Beginners:</b> Sometimes knowing that data is missing is important:
/// - A missing income might mean someone declined to answer (high income?)
/// - A missing medical test might mean the doctor didn't think it was necessary
///
/// This transformer adds new columns (one per feature) with 1 where data was missing
/// and 0 where it was present.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class MissingIndicator<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly MissingIndicatorFeatures _features;
    private readonly double _missingValue;

    // Fitted parameters
    private int[]? _featuresWithMissing;
    private int _nInputFeatures;

    /// <summary>
    /// Gets which features to create indicators for.
    /// </summary>
    public MissingIndicatorFeatures Features => _features;

    /// <summary>
    /// Gets the indices of features that had missing values during fit.
    /// </summary>
    public int[]? FeaturesWithMissing => _featuresWithMissing;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="MissingIndicator{T}"/>.
    /// </summary>
    /// <param name="features">Which features to create indicators for. Defaults to MissingOnly.</param>
    /// <param name="missingValue">The value to treat as missing. Defaults to NaN.</param>
    /// <param name="columnIndices">The column indices to check, or null for all columns.</param>
    public MissingIndicator(
        MissingIndicatorFeatures features = MissingIndicatorFeatures.MissingOnly,
        double missingValue = double.NaN,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _features = features;
        _missingValue = missingValue;
    }

    /// <summary>
    /// Identifies which features have missing values.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
        var columnsToProcess = GetColumnsToProcess(_nInputFeatures);

        if (_features == MissingIndicatorFeatures.All)
        {
            _featuresWithMissing = columnsToProcess;
        }
        else if (data.Rows == 0 || _nInputFeatures == 0)
        {
            _featuresWithMissing = Array.Empty<int>();
        }
        else
        {
            if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
            {
                if (typeof(T) == typeof(double))
                {
                    _featuresWithMissing = FindMissingColumnsDouble(data, columnsToProcess, _missingValue);
                    return;
                }
                if (typeof(T) == typeof(float))
                {
                    _featuresWithMissing = FindMissingColumnsFloat(data, columnsToProcess, (float)_missingValue);
                    return;
                }
            }

            // Find columns that actually have missing values (kept in the columnsToProcess order)
            var hasMissing = Engine.ReduceMax(MissingMask(Tensor<T>.FromMatrix(data)), new[] { 0 }, false);
            var flags = hasMissing.Cast<int>().AsSpan().ToArray();
            _featuresWithMissing = columnsToProcess.Where(col => flags[col] != 0).ToArray();
        }
    }

    /// <summary>
    /// Creates binary indicator features for missing values.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>Binary indicators for missing values.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_featuresWithMissing is null)
        {
            throw new InvalidOperationException("Indicator has not been fitted.");
        }

        int numRows = data.Rows;
        int numOutputCols = _featuresWithMissing.Length;
        if (numRows == 0 || numOutputCols == 0)
        {
            return new Matrix<T>(numRows, numOutputCols);
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            // The typed gathers index rows unchecked, so they run on a private copy of the (publicly mutable)
            // fitted indices whose every entry was validated against this input's width. Any out-of-range
            // index takes the reference path, which raises its managed exception as before.
            int[] features = (int[])_featuresWithMissing.Clone();
            bool inRange = true;
            for (int j = 0; j < features.Length; j++)
            {
                if ((uint)features[j] >= (uint)data.Columns)
                {
                    inRange = false;
                    break;
                }
            }

            if (inRange)
            {
                return typeof(T) == typeof(double)
                    ? TransformCoreDouble(data, features, _missingValue)
                    : TransformCoreFloat(data, features, (float)_missingValue);
            }
        }

        var indicators = MissingMask(Tensor<T>.FromMatrix(data)).ToMatrix();
        return PreprocessingTensorOps.SelectColumns(indicators, _featuresWithMissing);
    }

    private static int[] FindMissingColumnsDouble(Matrix<T> data, int[] columnsToProcess, double missingValue)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        bool isNaN = double.IsNaN(missingValue);
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));

        int[] found = ArrayPool<int>.Shared.Rent(columnsToProcess.Length);
        int foundCount = 0;
        try
        {
            for (int i = 0; i < columnsToProcess.Length; i++)
            {
                int col = columnsToProcess[i];
                for (int r = 0; r < rows; r++)
                {
                    double v = Unsafe.Add(ref src, r * cols + col);
                    if (isNaN ? double.IsNaN(v) : v == missingValue)
                    {
                        found[foundCount++] = col;
                        break;
                    }
                }
            }

            if (foundCount == 0) return Array.Empty<int>();
            var result = new int[foundCount];
            Array.Copy(found, 0, result, 0, foundCount);
            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(found);
        }
    }

    private static int[] FindMissingColumnsFloat(Matrix<T> data, int[] columnsToProcess, float missingValue)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        bool isNaN = float.IsNaN(missingValue);
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));

        int[] found = ArrayPool<int>.Shared.Rent(columnsToProcess.Length);
        int foundCount = 0;
        try
        {
            for (int i = 0; i < columnsToProcess.Length; i++)
            {
                int col = columnsToProcess[i];
                for (int r = 0; r < rows; r++)
                {
                    float v = Unsafe.Add(ref src, r * cols + col);
                    if (isNaN ? float.IsNaN(v) : v == missingValue)
                    {
                        found[foundCount++] = col;
                        break;
                    }
                }
            }

            if (foundCount == 0) return Array.Empty<int>();
            var result = new int[foundCount];
            Array.Copy(found, 0, result, 0, foundCount);
            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(found);
        }
    }

    private static Matrix<T> TransformCoreDouble(Matrix<T> data, int[] featuresWithMissing, double missingValue)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        int outCols = featuresWithMissing.Length;
        var result = new Matrix<T>(rows, outCols);
        bool isNaN = double.IsNaN(missingValue);

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        for (int r = 0; r < rows; r++)
        {
            int srcRow = r * cols;
            int dstRow = r * outCols;
            for (int j = 0; j < outCols; j++)
            {
                double v = Unsafe.Add(ref src, srcRow + featuresWithMissing[j]);
                Unsafe.Add(ref dst, dstRow + j) = (isNaN ? double.IsNaN(v) : v == missingValue) ? 1.0 : 0.0;
            }
        }

        return result;
    }

    private static Matrix<T> TransformCoreFloat(Matrix<T> data, int[] featuresWithMissing, float missingValue)
    {
        int rows = data.Rows;
        int cols = data.Columns;
        int outCols = featuresWithMissing.Length;
        var result = new Matrix<T>(rows, outCols);
        bool isNaN = float.IsNaN(missingValue);

        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

        for (int r = 0; r < rows; r++)
        {
            int srcRow = r * cols;
            int dstRow = r * outCols;
            for (int j = 0; j < outCols; j++)
            {
                float v = Unsafe.Add(ref src, srcRow + featuresWithMissing[j]);
                Unsafe.Add(ref dst, dstRow + j) = (isNaN ? float.IsNaN(v) : v == missingValue) ? 1f : 0f;
            }
        }

        return result;
    }

    /// <summary>
    /// 1 where an entry is missing: NaN when the missing value is NaN, otherwise an entry exactly equal to it
    /// (scikit-learn compares with <c>X == missing_values</c>, no tolerance).
    /// </summary>
    private Tensor<T> MissingMask(Tensor<T> x)
    {
        if (double.IsNaN(_missingValue))
        {
            return ScalerTensorOps.NanMask(x);
        }

        return Engine.TensorEquals(x, NumOps.FromDouble(_missingValue));
    }

    /// <summary>
    /// Inverse transformation is not supported.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("MissingIndicator does not support inverse transformation.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_featuresWithMissing is null)
        {
            return Array.Empty<string>();
        }

        var names = new string[_featuresWithMissing.Length];
        for (int i = 0; i < _featuresWithMissing.Length; i++)
        {
            int col = _featuresWithMissing[i];
            string baseName = inputFeatureNames is not null && col < inputFeatureNames.Length
                ? inputFeatureNames[col]
                : $"x{col}";
            names[i] = $"{baseName}_missing";
        }

        return names;
    }
}

/// <summary>
/// Specifies which features to create missing indicators for.
/// </summary>
public enum MissingIndicatorFeatures
{
    /// <summary>
    /// Create indicators only for features that have missing values in the training data.
    /// </summary>
    MissingOnly,

    /// <summary>
    /// Create indicators for all specified features.
    /// </summary>
    All
}
