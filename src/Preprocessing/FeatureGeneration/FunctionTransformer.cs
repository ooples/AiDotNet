using System.Buffers;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureGeneration;

/// <summary>
/// Applies a custom function to transform data.
/// </summary>
/// <remarks>
/// <para>
/// FunctionTransformer allows you to apply arbitrary functions to your data as part
/// of a preprocessing pipeline. This is useful for applying domain-specific transformations
/// or wrapping legacy code into the transformer API.
/// </para>
/// <para><b>For Beginners:</b> Sometimes you need a custom transformation that doesn't
/// fit standard transformers. FunctionTransformer lets you plug in your own function:
/// - Apply a mathematical formula to all values
/// - Perform domain-specific feature engineering
/// - Wrap existing transformation code
///
/// Example: Apply a custom normalization formula or domain-specific scaling.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.FeatureGenerator)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FunctionTransformer<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly Func<Matrix<T>, Matrix<T>>? _func;
    private readonly Func<Matrix<T>, Matrix<T>>? _inverseFunc;
    private readonly Func<T, T>? _elementFunc;
    private readonly Func<T, T>? _inverseElementFunc;
    private readonly bool _validate;

    private int _nInputFeatures;

    /// <summary>
    /// Gets whether this transformer validates input/output shapes.
    /// </summary>
    public bool Validate => _validate;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => _inverseFunc is not null || _inverseElementFunc is not null;

    /// <summary>
    /// Creates a new instance of <see cref="FunctionTransformer{T}"/> with matrix-level functions.
    /// </summary>
    /// <param name="func">The function to apply to the entire matrix. If null, acts as identity.</param>
    /// <param name="inverseFunc">The inverse function (optional).</param>
    /// <param name="validate">If true, validates that output has same number of rows as input.</param>
    /// <param name="columnIndices">The column indices to transform, or null for all columns.</param>
    public FunctionTransformer(
        Func<Matrix<T>, Matrix<T>>? func = null,
        Func<Matrix<T>, Matrix<T>>? inverseFunc = null,
        bool validate = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _func = func;
        _inverseFunc = inverseFunc;
        _validate = validate;
    }

    /// <summary>
    /// Creates a new instance of <see cref="FunctionTransformer{T}"/> with element-wise functions.
    /// </summary>
    /// <param name="elementFunc">The function to apply to each element.</param>
    /// <param name="inverseElementFunc">The inverse function for each element (optional).</param>
    /// <param name="validate">If true, validates shapes.</param>
    /// <param name="columnIndices">The column indices to transform, or null for all columns.</param>
    public static FunctionTransformer<T> FromElementFunction(
        Func<T, T> elementFunc,
        Func<T, T>? inverseElementFunc = null,
        bool validate = true,
        int[]? columnIndices = null)
    {
        return new FunctionTransformer<T>(elementFunc, inverseElementFunc, validate, columnIndices);
    }

    // Private constructor for element-wise functions
    private FunctionTransformer(
        Func<T, T> elementFunc,
        Func<T, T>? inverseElementFunc,
        bool validate,
        int[]? columnIndices)
        : base(columnIndices)
    {
        _elementFunc = elementFunc;
        _inverseElementFunc = inverseElementFunc;
        _validate = validate;
    }

    /// <summary>
    /// Stores the input dimensions for validation.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    protected override void FitCore(Matrix<T> data)
    {
        _nInputFeatures = data.Columns;
    }

    /// <summary>
    /// Applies the transformation function to the data.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The transformed data.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        Matrix<T> result;

        if (_elementFunc is not null)
        {
            // Element-wise transformation
            result = ApplyElementWise(data, _elementFunc);
        }
        else if (_func is not null)
        {
            // Matrix-level transformation
            var columnsToProcess = GetColumnsToProcess(data.Columns);

            if (columnsToProcess.Length == data.Columns && ColumnIndices is null)
            {
                // Apply to entire matrix
                result = _func(data);
            }
            else
            {
                // Apply only to specified columns
                result = ApplyToColumns(data, columnsToProcess, _func);
            }
        }
        else
        {
            // Identity function - return copy
            result = CopyMatrix(data);
        }

        if (_validate && result.Rows != data.Rows)
        {
            throw new InvalidOperationException(
                $"Function changed number of rows from {data.Rows} to {result.Rows}. " +
                "Set validate=false if this is intentional.");
        }

        return result;
    }

    /// <summary>
    /// Applies the inverse transformation function to the data.
    /// </summary>
    /// <param name="data">The transformed data.</param>
    /// <returns>The original-scale data.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_inverseElementFunc is not null)
        {
            return ApplyElementWise(data, _inverseElementFunc);
        }

        if (_inverseFunc is not null)
        {
            var columnsToProcess = GetColumnsToProcess(data.Columns);

            if (columnsToProcess.Length == data.Columns && ColumnIndices is null)
            {
                return _inverseFunc(data);
            }

            return ApplyToColumns(data, columnsToProcess, _inverseFunc);
        }

        throw new NotSupportedException("FunctionTransformer was not configured with an inverse function.");
    }

    private Matrix<T> ApplyElementWise(Matrix<T> data, Func<T, T> func)
    {
        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int n = data.Rows;
            int p = data.Columns;
            var result = new Matrix<T>(n, p);
            var src = data.AsSpan();
            var dst = result.AsWritableSpan();

            if (ColumnIndices is null)
            {
                int total = src.Length;
                for (int i = 0; i < total; i++)
                    dst[i] = func(src[i]);
                return result;
            }

            src.CopyTo(dst);
            var columnsToProcess = GetColumnsToProcess(p);
            var active = ArrayPool<bool>.Shared.Rent(p);
            try
            {
                Array.Clear(active, 0, p);
                for (int k = 0; k < columnsToProcess.Length; k++)
                {
                    int col = columnsToProcess[k];
                    if ((uint)col < (uint)p) active[col] = true;
                }
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        if (active[j])
                            dst[rowOff + j] = func(src[rowOff + j]);
                    }
                }
            }
            finally
            {
                ArrayPool<bool>.Shared.Return(active);
            }
            return result;
        }

        var engine = Engine;
        return ApplyToColumns(data, GetColumnsToProcess(data.Columns),
            subset => engine.TensorMap(Tensor<T>.FromMatrix(subset), func).ToMatrix());
    }

    private Matrix<T> ApplyToColumns(Matrix<T> data, int[] columnsToProcess, Func<Matrix<T>, Matrix<T>> func)
    {
        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            int numRowsCpu = data.Rows;
            int numColsCpu = data.Columns;
            int kCols = columnsToProcess.Length;
            foreach (int index in columnsToProcess)
            {
                if ((uint)index >= (uint)numColsCpu)
                    throw new ArgumentOutOfRangeException(nameof(data), "A selected column is outside the input matrix.");
            }
            var subset = new Matrix<T>(numRowsCpu, kCols);
            var src = data.AsSpan();
            var subDst = subset.AsWritableSpan();
            for (int i = 0; i < numRowsCpu; i++)
            {
                int sRow = i * numColsCpu;
                int dRow = i * kCols;
                for (int k = 0; k < kCols; k++)
                    subDst[dRow + k] = src[sRow + columnsToProcess[k]];
            }

            var transformed = func(subset);
            int outRows = transformed.Rows;
            int outSubCols = transformed.Columns;
            var result = new Matrix<T>(outRows, numColsCpu);
            var resDst = result.AsWritableSpan();
            var transSrc = transformed.AsSpan();

            var colMap = ArrayPool<int>.Shared.Rent(numColsCpu);
            try
            {
                for (int j = 0; j < numColsCpu; j++) colMap[j] = -1;
                for (int k = 0; k < kCols; k++)
                {
                    int c = columnsToProcess[k];
                    if ((uint)c < (uint)numColsCpu && colMap[c] < 0)
                        colMap[c] = k;
                }

                for (int i = 0; i < outRows; i++)
                {
                    int sRow = i * numColsCpu;
                    int tRow = i * outSubCols;
                    for (int j = 0; j < numColsCpu; j++)
                    {
                        int subCol = colMap[j];
                        resDst[sRow + j] = subCol >= 0 ? transSrc[tRow + subCol] : src[sRow + j];
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(colMap);
            }
            return result;
        }

        // Extract columns to process and apply the function to the subset
        int numRows = data.Rows;
        var transformedSubset = func(PreprocessingTensorOps.SelectColumns(data, columnsToProcess));

        // Reconstruct full matrix: transformed column k goes back to its source column columnsToProcess[k] (the
        // selection need not be sorted; a repeated index keeps its first transformed column), the others are kept
        var subsetColumnOf = new Dictionary<int, int>(columnsToProcess.Length);
        for (int k = 0; k < columnsToProcess.Length; k++)
        {
            if (!subsetColumnOf.ContainsKey(columnsToProcess[k]))
                subsetColumnOf[columnsToProcess[k]] = k;
        }

        var columns = new List<Tensor<T>>(data.Columns);
        for (int j = 0; j < data.Columns; j++)
        {
            columns.Add(subsetColumnOf.TryGetValue(j, out int subsetCol)
                ? PreprocessingTensorOps.Column(transformedSubset, subsetCol)
                : PreprocessingTensorOps.Column(data, j));
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    private static Matrix<T> CopyMatrix(Matrix<T> data) => data.Clone();

    // Lifts a whole-tensor engine operation to the matrix-level function the transformer applies.
    private static Func<Matrix<T>, Matrix<T>> MapMatrix(Func<Tensor<T>, Tensor<T>> operation) =>
        matrix => operation(Tensor<T>.FromMatrix(matrix)).ToMatrix();

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }

    /// <summary>
    /// Creates a FunctionTransformer that applies the natural logarithm.
    /// </summary>
    public static FunctionTransformer<T> Log()
    {
        return new FunctionTransformer<T>(
            MapMatrix(t => AiDotNetEngine.Current.TensorLog(t)),
            MapMatrix(t => AiDotNetEngine.Current.TensorExp(t)));
    }

    /// <summary>
    /// Creates a FunctionTransformer that applies log(1 + x).
    /// </summary>
    public static FunctionTransformer<T> Log1p()
    {
        return new FunctionTransformer<T>(
            MapMatrix(t => AiDotNetEngine.Current.TensorLog1p(t)),
            MapMatrix(t => AiDotNetEngine.Current.TensorExpm1(t)));
    }

    /// <summary>
    /// Creates a FunctionTransformer that applies the square root.
    /// </summary>
    public static FunctionTransformer<T> Sqrt()
    {
        return new FunctionTransformer<T>(
            MapMatrix(t => AiDotNetEngine.Current.TensorSqrt(t)),
            MapMatrix(t => AiDotNetEngine.Current.TensorSquare(t)));
    }

    /// <summary>
    /// Creates a FunctionTransformer that applies the exponential function.
    /// </summary>
    public static FunctionTransformer<T> Exp()
    {
        return new FunctionTransformer<T>(
            MapMatrix(t => AiDotNetEngine.Current.TensorExp(t)),
            MapMatrix(t => AiDotNetEngine.Current.TensorLog(t)));
    }

    /// <summary>
    /// Creates a FunctionTransformer that raises to a power.
    /// </summary>
    /// <param name="power">The power to raise values to.</param>
    public static FunctionTransformer<T> Power(double power)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        T exponent = numOps.FromDouble(power);
        T inverseExponent = numOps.FromDouble(1.0 / power);
        return new FunctionTransformer<T>(
            MapMatrix(t => AiDotNetEngine.Current.TensorPower(t, exponent)),
            MapMatrix(t => AiDotNetEngine.Current.TensorPower(t, inverseExponent)));
    }

    /// <summary>
    /// Creates a FunctionTransformer that applies the absolute value.
    /// </summary>
    public static FunctionTransformer<T> Abs()
    {
        return new FunctionTransformer<T>(
            MapMatrix(t => AiDotNetEngine.Current.TensorAbs(t)),
            null); // No unique inverse for absolute value
    }

    /// <summary>
    /// Creates a FunctionTransformer that applies the sign function.
    /// </summary>
    public static FunctionTransformer<T> Sign()
    {
        return new FunctionTransformer<T>(
            MapMatrix(t =>
            {
                // Math.Sign throws on NaN; keep that contract (NaN is the only value not equal to itself).
                var engine = AiDotNetEngine.Current;
                var ops = MathHelper.GetNumericOperations<T>();
                if (t.Length > 0 && ops.LessThan(engine.TensorMinValue(engine.TensorEquals(t, t)), ops.One))
                    throw new ArithmeticException("Function does not accept floating point Not-a-Number values.");
                return engine.TensorSign(t);
            }),
            null); // No inverse for sign function
    }

    /// <summary>
    /// Creates a FunctionTransformer that clips values to a range.
    /// </summary>
    /// <param name="min">Minimum value.</param>
    /// <param name="max">Maximum value.</param>
    public static FunctionTransformer<T> Clip(double min, double max)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        T lower = numOps.FromDouble(min);
        T upper = numOps.FromDouble(max);
        return new FunctionTransformer<T>(
            MapMatrix(t => AiDotNetEngine.Current.TensorClampMin(AiDotNetEngine.Current.TensorClampMax(t, upper), lower)),
            null); // No inverse for clipping
    }
}
