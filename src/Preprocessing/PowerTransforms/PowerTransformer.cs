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

namespace AiDotNet.Preprocessing.PowerTransforms;

/// <summary>
/// Specifies the power transformation method.
/// </summary>
public enum PowerTransformMethod
{
    /// <summary>
    /// Box-Cox transformation. Requires strictly positive data.
    /// </summary>
    BoxCox,

    /// <summary>
    /// Yeo-Johnson transformation. Works with positive, negative, and zero values.
    /// </summary>
    YeoJohnson
}

/// <summary>
/// Applies power transformations (Box-Cox or Yeo-Johnson) to make data more Gaussian-like.
/// </summary>
/// <remarks>
/// <para>
/// PowerTransformer applies a power transformation to each feature to make it more Gaussian-like.
/// Box-Cox requires strictly positive data, while Yeo-Johnson works with any values.
/// The transformation can help stabilize variance and improve the fit of models that assume normality.
/// </para>
/// <para><b>For Beginners:</b> This transformer makes your data more "bell-curve shaped":
/// - Box-Cox: For strictly positive data (prices, counts)
/// - Yeo-Johnson: Works with any data including negatives and zeros
///
/// After transformation, features will have more normal (Gaussian) distributions,
/// which helps many machine learning algorithms perform better.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PowerTransformer<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly PowerTransformMethod _method;
    private readonly bool _standardize;

    // Fitted parameters
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _lambdas;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _mean;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _stdDev;

    /// <summary>
    /// Gets the power transformation method used.
    /// </summary>
    public PowerTransformMethod Method => _method;

    /// <summary>
    /// Gets whether standardization is applied after transformation.
    /// </summary>
    public bool Standardize => _standardize;

    /// <summary>
    /// Gets the optimal lambda parameters for each feature.
    /// </summary>
    public Vector<T>? Lambdas => _lambdas;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="PowerTransformer{T}"/>.
    /// </summary>
    /// <param name="method">The transformation method. Defaults to YeoJohnson.</param>
    /// <param name="standardize">Whether to standardize after transformation. Defaults to true.</param>
    /// <param name="columnIndices">The column indices to transform, or null for all columns.</param>
    public PowerTransformer(
        PowerTransformMethod method = PowerTransformMethod.YeoJohnson,
        bool standardize = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        _method = method;
        _standardize = standardize;
    }

    /// <summary>
    /// Learns the optimal lambda parameters for each feature.
    /// </summary>
    /// <param name="data">The training data matrix where each column is a feature.</param>
    protected override void FitCore(Matrix<T> data)
    {
        int numColumns = data.Columns;
        var columnsToProcess = GetColumnsToProcess(numColumns);

        // Columns not processed keep lambda 1, mean 0 and standard deviation 1
        var lambdas = PreprocessingTensorOps.Filled(new[] { numColumns }, NumOps.One);
        var means = new Tensor<T>(new[] { numColumns });
        var stdDevs = PreprocessingTensorOps.Filled(new[] { numColumns }, NumOps.One);

        if (data.Rows > 0 && columnsToProcess.Length > 0)
        {
            var x = Tensor<T>.FromMatrix(data);
            var transformedColumns = new List<Tensor<T>>(numColumns);
            for (int col = 0; col < numColumns; col++)
            {
                var column = PreprocessingTensorOps.ColumnVector(x, col);
                if (!columnsToProcess.Contains(col))
                {
                    transformedColumns.Add(column);
                    continue;
                }

                var (lambda, transformed) = FitColumn(column, col);
                lambdas = Engine.TensorSetSlice(lambdas, lambda, new[] { col });
                transformedColumns.Add(transformed);
            }

            if (_standardize)
            {
                // scikit-learn standardizes with StandardScaler: NaN-ignoring mean and population standard
                // deviation, with (near-)zero scales left at 1.
                var transformedData = Tensor<T>.FromMatrix(PreprocessingTensorOps.StackColumns(transformedColumns, data.Rows));
                var (mean, std, constant) = ScalerTensorOps.NanColumnMoments(transformedData);
                var scale = ScalerTensorOps.HandleZerosInScale(std, constant);
                var mask = ScalerTensorOps.ColumnMask<T>(numColumns, columnsToProcess);
                means = Tensor<T>.FromVector(ScalerTensorOps.MaskedParameters(mask, mean, NumOps.Zero));
                stdDevs = Tensor<T>.FromVector(ScalerTensorOps.MaskedParameters(mask, scale, NumOps.One));
            }
        }

        _lambdas = lambdas.ToVector();
        _mean = means.ToVector();
        _stdDev = stdDevs.ToVector();
    }

    /// <summary>
    /// Fits the power parameter of one column (over its non-NaN values) and returns it as a [1] tensor with the
    /// transformed column.
    /// </summary>
    private (Tensor<T> Lambda, Tensor<T> Transformed) FitColumn(Tensor<T> column, int col)
    {
        var observed = PreprocessingTensorOps.MaskPositions(PreprocessingTensorOps.Not(ScalerTensorOps.NanMask(column)));
        var values = Engine.TensorIndexSelect(column, new Tensor<int>(observed, new[] { observed.Length }), 0);

        // Check for Box-Cox constraint
        if (_method == PowerTransformMethod.BoxCox
            && PreprocessingTensorOps.CountNonZero(Engine.TensorGreaterThan(values, NumOps.Zero)) < values.Length)
        {
            throw new ArgumentException(
                $"Box-Cox transformation requires strictly positive data. " +
                $"Found non-positive value in column {col}. Use YeoJohnson instead.");
        }

        // scikit-learn's _fit keeps lambda 1 for a constant Yeo-Johnson feature (its likelihood has no maximum),
        // and scipy.stats.boxcox raises "Data must not be constant." for Box-Cox.
        bool constant = IsConstantFeature(values);
        if (constant && _method == PowerTransformMethod.BoxCox)
        {
            throw new ArgumentException($"Box-Cox transformation requires non-constant data. Column {col} is constant.");
        }

        double bestLambda = values.Length == 0 || constant ? 1.0 : FindOptimalLambda(values);
        T lambda = NumOps.FromDouble(bestLambda);
        return (PreprocessingTensorOps.Filled(new[] { 1 }, lambda), TransformColumn(column, lambda));
    }

    /// <summary>
    /// The maximum-likelihood power parameter, found like scikit-learn / SciPy with
    /// <c>scipy.optimize.brent(-loglike, brack=(-2, 2))</c>. The profile log-likelihood (up to constants) is
    /// <c>-n/2 log(var(y)) + (lambda - 1) J</c> with <c>J = sum log(x)</c> (Box-Cox) or
    /// <c>J = sum sign(x) log1p(|x|)</c> (Yeo-Johnson).
    /// </summary>
    private double FindOptimalLambda(Tensor<T> values)
    {
        // Evaluated in float64 like scipy / scikit-learn: evaluating TransformColumn in Half quantized Brent's
        // lambda probes to 10-bit steps and overflowed powers (x + 1)^lambda past 65504 on values near 300.
        var wideValues = values.Cast<double>();
        var jacobianTerms = _method == PowerTransformMethod.BoxCox
            ? Engine.TensorLog(wideValues)
            : Engine.TensorMultiply(Engine.TensorSign(wideValues), Engine.TensorLog1p(Engine.TensorAbs(wideValues)));
        double jacobian = ScalerTensorOps.Sum(jacobianTerms);
        double n = wideValues.Length;
        return BrentMinimizer.Minimize(lambda => -ComputeLogLikelihood(wideValues, lambda, n, jacobian), -2.0, 2.0);
    }

    /// <summary>
    /// scikit-learn's <c>_is_constant_feature</c> on the float64 mean and variance of the observed values:
    /// <c>var &lt;= n eps var + (n mean eps)^2</c>.
    /// </summary>
    private static bool IsConstantFeature(Tensor<T> values)
    {
        int n = values.Length;
        if (n == 0)
        {
            return false;
        }

        double mean = ScalerTensorOps.Sum(values) / n;
        double variance = ScalerTensorOps.Variance(values);
        double eps = ScalerTensorOps.Float64Epsilon;
        return variance <= n * eps * variance + (n * mean * eps) * (n * mean * eps);
    }

    /// <summary>
    /// The profile log-likelihood of <paramref name="lambda"/>; transformed data whose variance is below the
    /// smallest normal double gives negative infinity (scikit-learn returns +inf for the negated value).
    /// </summary>
    private double ComputeLogLikelihood(Tensor<double> values, double lambda, double n, double jacobian)
    {
        var transformed = TransformColumnCore(values, lambda, _method);
        double variance = ScalerTensorOps.Variance(transformed);
        if (variance < Float64Tiny || double.IsNaN(variance))
        {
            return double.NegativeInfinity;
        }

        return -n / 2 * Math.Log(variance) + (lambda - 1) * jacobian;
    }

    /// <summary>The Box-Cox or Yeo-Johnson transform of a column (NaN passes through).</summary>
    private Tensor<T> TransformColumn(Tensor<T> column, T lambda)
    {
        double lambdaValue = NumOps.ToDouble(lambda);
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
        {
            return TransformColumnCore(column.Cast<double>(), lambdaValue, _method).Cast<T>();
        }

        return TransformColumnCore(column, lambdaValue, _method);
    }

    private Tensor<T> InverseTransformColumn(Tensor<T> y, T lambda)
    {
        double lambdaValue = NumOps.ToDouble(lambda);
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
        {
            return InverseTransformColumnCore(y.Cast<double>(), lambdaValue, _method).Cast<T>();
        }

        return InverseTransformColumnCore(y, lambdaValue, _method);
    }

    private static Tensor<TW> TransformColumnCore<TW>(Tensor<TW> column, double lambdaValue, PowerTransformMethod method) =>
        method == PowerTransformMethod.BoxCox
            ? BoxCoxTransformCore(column, lambdaValue)
            : YeoJohnsonTransformCore(column, lambdaValue);

    private static Tensor<TW> InverseTransformColumnCore<TW>(Tensor<TW> y, double lambdaValue, PowerTransformMethod method) =>
        method == PowerTransformMethod.BoxCox
            ? InverseBoxCoxTransformCore(y, lambdaValue)
            : InverseYeoJohnsonTransformCore(y, lambdaValue);

    /// <summary>scikit-learn's <c>_box_cox</c> (SciPy <c>special.boxcox</c>): <c>expm1(lambda log x) / lambda</c>, or <c>log x</c> at lambda 0.</summary>
    private static Tensor<TW> BoxCoxTransformCore<TW>(Tensor<TW> x, double lambdaValue)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TW>();
        var logX = engine.TensorLog(x);
        if (Math.Abs(lambdaValue) < BoxCoxZero)
        {
            return logX;
        }

        TW lambda = ops.FromDouble(lambdaValue);
        return engine.TensorDivideScalar(engine.TensorExpm1(engine.TensorMultiplyScalar(logX, lambda)), lambda);
    }

    /// <summary>
    /// scikit-learn's <c>_yeo_johnson_transform</c>: for x &gt;= 0, <c>((x + 1)^lambda - 1) / lambda</c> (or
    /// <c>log1p(x)</c> when |lambda| &lt; eps); for x &lt; 0, <c>-((1 - x)^(2 - lambda) - 1) / (2 - lambda)</c> (or
    /// <c>-log1p(-x)</c> when |lambda - 2| &lt;= eps).
    /// </summary>
    private static Tensor<TW> YeoJohnsonTransformCore<TW>(Tensor<TW> x, double lambdaValue)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TW>();
        var negative = engine.TensorLessThan(x, ops.Zero);
        var zeros = new Tensor<TW>(x.Shape.ToArray());
        var positivePart = engine.TensorWhere(negative, zeros, x);
        var negativePart = engine.TensorWhere(negative, x, zeros);

        TW lambda = ops.FromDouble(lambdaValue);
        Tensor<TW> positive = Math.Abs(lambdaValue) < Float64Spacing
            ? engine.TensorLog1p(positivePart)
            : engine.TensorDivideScalar(
                engine.TensorSubtractScalar(engine.TensorPower(engine.TensorAddScalar(positivePart, ops.One), lambda), ops.One),
                lambda);

        TW twoMinusLambda = ops.FromDouble(2 - lambdaValue);
        Tensor<TW> negativeValues = Math.Abs(lambdaValue - 2) > Float64Spacing
            ? engine.TensorNegate(engine.TensorDivideScalar(
                engine.TensorSubtractScalar(
                    engine.TensorPower(engine.TensorAddScalar(engine.TensorNegate(negativePart), ops.One), twoMinusLambda), ops.One),
                twoMinusLambda))
            : engine.TensorNegate(engine.TensorLog1p(engine.TensorNegate(negativePart)));

        return engine.TensorWhere(negative, negativeValues, positive);
    }

    /// <summary>scikit-learn's inverse Yeo-Johnson transform.</summary>
    private static Tensor<TW> InverseYeoJohnsonTransformCore<TW>(Tensor<TW> y, double lambdaValue)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TW>();
        var negative = engine.TensorLessThan(y, ops.Zero);
        var zeros = new Tensor<TW>(y.Shape.ToArray());
        var positivePart = engine.TensorWhere(negative, zeros, y);
        var negativePart = engine.TensorWhere(negative, y, zeros);

        TW lambda = ops.FromDouble(lambdaValue);
        Tensor<TW> positive = Math.Abs(lambdaValue) < Float64Spacing
            ? engine.TensorExpm1(positivePart)
            : engine.TensorSubtractScalar(
                engine.TensorPower(
                    engine.TensorAddScalar(engine.TensorMultiplyScalar(positivePart, lambda), ops.One),
                    ops.FromDouble(1 / lambdaValue)),
                ops.One);

        Tensor<TW> negativeValues;
        if (Math.Abs(lambdaValue - 2) > Float64Spacing)
        {
            var bases = engine.TensorAddScalar(
                engine.TensorMultiplyScalar(negativePart, ops.FromDouble(-(2 - lambdaValue))), ops.One);
            negativeValues = PreprocessingTensorOps.OneMinus(engine.TensorPower(bases, ops.FromDouble(1 / (2 - lambdaValue))));
        }
        else
        {
            negativeValues = PreprocessingTensorOps.OneMinus(engine.TensorExp(engine.TensorNegate(negativePart)));
        }

        return engine.TensorWhere(negative, negativeValues, positive);
    }

    /// <summary>SciPy's <c>special.inv_boxcox</c>: <c>exp(log1p(lambda y) / lambda)</c>, or <c>exp(y)</c> at lambda 0.</summary>
    private static Tensor<TW> InverseBoxCoxTransformCore<TW>(Tensor<TW> y, double lambdaValue)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TW>();
        if (Math.Abs(lambdaValue) < BoxCoxZero)
        {
            return engine.TensorExp(y);
        }

        TW lambda = ops.FromDouble(lambdaValue);
        return engine.TensorExp(engine.TensorDivideScalar(engine.TensorLog1p(engine.TensorMultiplyScalar(y, lambda)), lambda));
    }

    /// <summary>numpy's <c>spacing(1.0)</c>, the threshold scikit-learn uses for lambda 0 / 2 in Yeo-Johnson.</summary>
    private const double Float64Spacing = 2.220446049250313e-16;

    /// <summary>SciPy's threshold for lambda 0 in <c>boxcox</c> / <c>inv_boxcox</c>.</summary>
    private const double BoxCoxZero = 1e-19;

    /// <summary>numpy's <c>finfo(float64).tiny</c>.</summary>
    private const double Float64Tiny = 2.2250738585072014e-308;

    /// <summary>
    /// Applies (or inverts) the fitted transform to every processed column; the other columns pass through.
    /// </summary>
    private Matrix<T> MapColumns(Matrix<T> data, bool inverse)
    {
        var lambdaVector = _lambdas ?? new Vector<T>(0);
        int numRows = data.Rows;
        int numColumns = data.Columns;
        if (numRows == 0 || numColumns == 0)
        {
            return new Matrix<T>(numRows, numColumns);
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
                return MapColumnsDouble(data, lambdaVector, inverse);
            if (typeof(T) == typeof(float))
                return MapColumnsFloat(data, lambdaVector, inverse);
        }

        var x = Tensor<T>.FromMatrix(data);
        var lambdas = lambdaVector.ToArray();
        var processSet = new HashSet<int>(GetColumnsToProcess(numColumns));
        var columns = new List<Tensor<T>>(numColumns);
        for (int col = 0; col < numColumns; col++)
        {
            var column = PreprocessingTensorOps.ColumnVector(x, col);
            columns.Add(processSet.Contains(col) && col < lambdas.Length ? MapColumn(column, col, lambdas[col], inverse) : column);
        }

        return PreprocessingTensorOps.StackColumns(columns, numRows);
    }

    private Matrix<T> MapColumnsDouble(Matrix<T> data, Vector<T> lambdaVector, bool inverse)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        var selectedCols = GetColumnsToProcess(numCols);
        bool[] processMask = ArrayPool<bool>.Shared.Rent(numCols);
        try
        {
            Array.Clear(processMask, 0, numCols);
            for (int i = 0; i < selectedCols.Length; i++)
                processMask[selectedCols[i]] = true;

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            ref double lamRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(lambdaVector.AsSpan()));
            int lamLen = lambdaVector.Length;

            bool standardize = _standardize && _mean is not null && _stdDev is not null;
            ref double meanRef = ref (standardize && _mean is not null
                ? ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(_mean.AsSpan()))
                : ref lamRef);
            ref double stdRef = ref (standardize && _stdDev is not null
                ? ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(_stdDev.AsSpan()))
                : ref lamRef);
            bool isBoxCox = _method == PowerTransformMethod.BoxCox;

            for (int col = 0; col < numCols; col++)
            {
                if (!processMask[col] || col >= lamLen)
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + col;
                        Unsafe.Add(ref dst, pos) = Unsafe.Add(ref src, pos);
                    }
                    continue;
                }

                double lam = Unsafe.Add(ref lamRef, col);
                double mean = standardize ? Unsafe.Add(ref meanRef, col) : 0.0;
                double std = standardize ? Unsafe.Add(ref stdRef, col) : 1.0;

                if (!inverse)
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + col;
                        double v = Unsafe.Add(ref src, pos);
                        if (!double.IsNaN(v))
                        {
                            v = isBoxCox ? BoxCoxScalar(v, lam) : YeoJohnsonScalar(v, lam);
                            // Divide (not multiply by a reciprocal) as the tensor path's TensorDivideScalar does.
                            if (standardize) v = (v - mean) / std;
                        }
                        Unsafe.Add(ref dst, pos) = v;
                    }
                }
                else
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + col;
                        double v = Unsafe.Add(ref src, pos);
                        if (!double.IsNaN(v))
                        {
                            if (standardize) v = v * std + mean;
                            v = isBoxCox ? InverseBoxCoxScalar(v, lam) : InverseYeoJohnsonScalar(v, lam);
                        }
                        Unsafe.Add(ref dst, pos) = v;
                    }
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(processMask);
        }
        return result;
    }

    private Matrix<T> MapColumnsFloat(Matrix<T> data, Vector<T> lambdaVector, bool inverse)
    {
        int numRows = data.Rows;
        int numCols = data.Columns;
        var result = new Matrix<T>(numRows, numCols);
        var selectedCols = GetColumnsToProcess(numCols);
        bool[] processMask = ArrayPool<bool>.Shared.Rent(numCols);
        try
        {
            Array.Clear(processMask, 0, numCols);
            for (int i = 0; i < selectedCols.Length; i++)
                processMask[selectedCols[i]] = true;

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            ref float lamRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(lambdaVector.AsSpan()));
            int lamLen = lambdaVector.Length;

            bool standardize = _standardize && _mean is not null && _stdDev is not null;
            ref float meanRef = ref (standardize && _mean is not null
                ? ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(_mean.AsSpan()))
                : ref lamRef);
            ref float stdRef = ref (standardize && _stdDev is not null
                ? ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(_stdDev.AsSpan()))
                : ref lamRef);
            bool isBoxCox = _method == PowerTransformMethod.BoxCox;

            for (int col = 0; col < numCols; col++)
            {
                if (!processMask[col] || col >= lamLen)
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + col;
                        Unsafe.Add(ref dst, pos) = Unsafe.Add(ref src, pos);
                    }
                    continue;
                }

                // The tensor path runs every stage in float (lambda and the derived exponents rounded by
                // NumOps.FromDouble, then each add / multiply / divide and each elementary function rounded to float),
                // so the scalar kernels below round at the same stages; widening them to double changed results near
                // float rounding boundaries (e.g. 1 + 2^-25 is 1f there).
                double lam = Unsafe.Add(ref lamRef, col);
                float mean = standardize ? Unsafe.Add(ref meanRef, col) : 0f;
                float std = standardize ? Unsafe.Add(ref stdRef, col) : 1f;

                if (!inverse)
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + col;
                        float fv = Unsafe.Add(ref src, pos);
                        if (float.IsNaN(fv))
                        {
                            Unsafe.Add(ref dst, pos) = fv;
                            continue;
                        }
                        float v = isBoxCox ? BoxCoxScalarF(fv, lam) : YeoJohnsonScalarF(fv, lam);
                        if (standardize) v = (v - mean) / std;
                        Unsafe.Add(ref dst, pos) = v;
                    }
                }
                else
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        int pos = r * numCols + col;
                        float fv = Unsafe.Add(ref src, pos);
                        if (float.IsNaN(fv))
                        {
                            Unsafe.Add(ref dst, pos) = fv;
                            continue;
                        }
                        float v = standardize ? fv * std + mean : fv;
                        Unsafe.Add(ref dst, pos) = isBoxCox ? InverseBoxCoxScalarF(v, lam) : InverseYeoJohnsonScalarF(v, lam);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(processMask);
        }
        return result;
    }

    // Float kernels: same branches (chosen on the double lambda) as the tensor path, rounding to float after each
    // operation the tensor path performs on float tensors.
    private static float BoxCoxScalarF(float x, double lam)
    {
        float logX = (float)Math.Log(x);
        if (Math.Abs(lam) < BoxCoxZero) return logX;
        float lamF = (float)lam;
        float t = logX * lamF;
        return (float)Expm1Scalar(t) / lamF;
    }

    private static float InverseBoxCoxScalarF(float y, double lam)
    {
        if (Math.Abs(lam) < BoxCoxZero) return (float)Math.Exp(y);
        float lamF = (float)lam;
        float t = y * lamF;
        float l = (float)Log1pScalar(t);
        float q = l / lamF;
        return (float)Math.Exp(q);
    }

    private static float YeoJohnsonScalarF(float x, double lam)
    {
        if (!(x < 0f))
        {
            if (Math.Abs(lam) < Float64Spacing) return (float)Log1pScalar(x);
            float lamF = (float)lam;
            float b = x + 1f;
            float p = (float)Math.Pow(b, lamF);
            return (p - 1f) / lamF;
        }

        if (Math.Abs(lam - 2) > Float64Spacing)
        {
            float twoMinusLamF = (float)(2 - lam);
            float b = -x + 1f;
            float p = (float)Math.Pow(b, twoMinusLamF);
            return -((p - 1f) / twoMinusLamF);
        }
        return -(float)Log1pScalar(-x);
    }

    private static float InverseYeoJohnsonScalarF(float y, double lam)
    {
        if (!(y < 0f))
        {
            if (Math.Abs(lam) < Float64Spacing) return (float)Expm1Scalar(y);
            float lamF = (float)lam;
            float b = y * lamF + 1f;
            float p = (float)Math.Pow(b, (float)(1 / lam));
            return p - 1f;
        }

        if (Math.Abs(lam - 2) > Float64Spacing)
        {
            float b = y * (float)(-(2 - lam)) + 1f;
            float p = (float)Math.Pow(b, (float)(1 / (2 - lam)));
            return 1f - p;
        }
        return 1f - (float)Math.Exp(-y);
    }

    private static double Log1pScalar(double x)
    {
        if (Math.Abs(x) < 1e-4)
        {
            return x * (1.0 - x * (0.5 - x * ((1.0 / 3.0) - 0.25 * x)));
        }
        return Math.Log(1.0 + x);
    }

    private static double Expm1Scalar(double x)
    {
        if (Math.Abs(x) < 1e-4)
        {
            return x * (1.0 + x * (0.5 + x * ((1.0 / 6.0) + (1.0 / 24.0) * x)));
        }
        return Math.Exp(x) - 1.0;
    }

    private static double BoxCoxScalar(double x, double lam)
    {
        double logX = Math.Log(x);
        if (Math.Abs(lam) < BoxCoxZero) return logX;
        return Expm1Scalar(lam * logX) / lam;
    }

    private static double InverseBoxCoxScalar(double y, double lam)
    {
        if (Math.Abs(lam) < BoxCoxZero) return Math.Exp(y);
        return Math.Exp(Log1pScalar(lam * y) / lam);
    }

    private static double YeoJohnsonScalar(double x, double lam)
    {
        if (x >= 0.0)
        {
            return Math.Abs(lam) < Float64Spacing
                ? Log1pScalar(x)
                : (Math.Pow(x + 1.0, lam) - 1.0) / lam;
        }
        double twoMinusLam = 2.0 - lam;
        return Math.Abs(lam - 2.0) > Float64Spacing
            ? -(Math.Pow(1.0 - x, twoMinusLam) - 1.0) / twoMinusLam
            : -Log1pScalar(-x);
    }

    private static double InverseYeoJohnsonScalar(double y, double lam)
    {
        if (y >= 0.0)
        {
            return Math.Abs(lam) < Float64Spacing
                ? Expm1Scalar(y)
                : Math.Pow(y * lam + 1.0, 1.0 / lam) - 1.0;
        }
        double twoMinusLam = 2.0 - lam;
        return Math.Abs(lam - 2.0) > Float64Spacing
            ? 1.0 - Math.Pow(1.0 - twoMinusLam * y, 1.0 / twoMinusLam)
            : 1.0 - Math.Exp(-y);
    }

    /// <summary>Transforms then standardizes one column, or un-standardizes then inverts it.</summary>
    private Tensor<T> MapColumn(Tensor<T> column, int col, T lambda, bool inverse)
    {
        bool standardize = _standardize && _mean is not null && _stdDev is not null;
        T mean = standardize && _mean is not null ? _mean[col] : NumOps.Zero;
        T std = standardize && _stdDev is not null ? _stdDev[col] : NumOps.One;

        if (!inverse)
        {
            var transformed = TransformColumn(column, lambda);
            return standardize
                ? Engine.TensorDivideScalar(Engine.TensorSubtractScalar(transformed, mean), std)
                : transformed;
        }

        // Undo standardization first
        var y = standardize ? Engine.TensorAddScalar(Engine.TensorMultiplyScalar(column, std), mean) : column;
        return InverseTransformColumn(y, lambda);
    }

    /// <summary>
    /// Transforms the data by applying the power transformation.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The transformed data.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_lambdas is null)
        {
            throw new InvalidOperationException("Transformer has not been fitted.");
        }

        return MapColumns(data, inverse: false);
    }

    /// <summary>
    /// Reverses the power transformation.
    /// </summary>
    /// <param name="data">The transformed data.</param>
    /// <returns>The original-scale data.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        if (_lambdas is null)
        {
            throw new InvalidOperationException("Transformer has not been fitted.");
        }

        return MapColumns(data, inverse: true);
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    /// <param name="inputFeatureNames">The input feature names.</param>
    /// <returns>The same feature names (PowerTransformer doesn't change number of features).</returns>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        return inputFeatureNames ?? Array.Empty<string>();
    }
}
