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

namespace AiDotNet.Preprocessing.FeatureGeneration;

/// <summary>
/// Generates B-spline basis functions for features.
/// </summary>
/// <remarks>
/// <para>
/// SplineTransformer creates B-spline basis functions from input features. B-splines
/// are piecewise polynomials that provide a flexible way to model non-linear relationships
/// while maintaining smoothness.
/// </para>
/// <para>
/// The knots can be placed uniformly across the feature range or at quantile positions
/// to ensure roughly equal numbers of samples between knots.
/// </para>
/// <para><b>For Beginners:</b> B-splines let your model capture curved (non-linear) patterns:
/// - Linear models only find straight-line relationships
/// - Splines create multiple smooth curves that join at "knots"
/// - Each input feature becomes multiple features representing different curve segments
///
/// Example: Age effect on income might be curved (rises until 50, then plateaus).
/// Splines capture this without needing polynomial features.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.FeatureGenerator)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SplineTransformer<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly int _nKnots;
    private readonly int _degree;
    private readonly SplineKnotStrategy _knotStrategy;
    private readonly bool _includeIntercept;
    private readonly SplineExtrapolation _extrapolation;

    // Fitted parameters
    private Tensor<T>[]? _knots; // Knots for each feature
    private int _nInputFeatures;
    private int _nOutputFeatures;
    private int _nSplineFeatures; // Features per input column

    /// <summary>
    /// Gets the number of internal knots.
    /// </summary>
    public int NKnots => _nKnots;

    /// <summary>
    /// Gets the degree of the spline.
    /// </summary>
    public int Degree => _degree;

    /// <summary>
    /// Gets the knot placement strategy.
    /// </summary>
    public SplineKnotStrategy KnotStrategy => _knotStrategy;

    /// <summary>
    /// Gets whether the intercept term is included.
    /// </summary>
    public bool IncludeIntercept => _includeIntercept;

    /// <summary>
    /// Gets the extrapolation strategy.
    /// </summary>
    public SplineExtrapolation Extrapolation => _extrapolation;

    /// <summary>
    /// Gets the fitted knots for each feature.
    /// </summary>
    public Vector<T>[]? Knots => _knots?.Select(k => k.ToVector()).ToArray();

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => false;

    /// <summary>
    /// Creates a new instance of <see cref="SplineTransformer{T}"/>.
    /// </summary>
    /// <param name="nKnots">Number of internal knots. Defaults to 5.</param>
    /// <param name="degree">Degree of the spline (1=linear, 2=quadratic, 3=cubic). Defaults to 3.</param>
    /// <param name="knotStrategy">Strategy for placing knots. Defaults to Uniform.</param>
    /// <param name="includeIntercept">Whether to include the intercept (first basis function). Defaults to true.</param>
    /// <param name="extrapolation">How to handle values outside the knot range. Defaults to Constant.</param>
    /// <param name="columnIndices">The column indices to transform, or null for all columns.</param>
    public SplineTransformer(
        int nKnots = 5,
        int degree = 3,
        SplineKnotStrategy knotStrategy = SplineKnotStrategy.Uniform,
        bool includeIntercept = true,
        SplineExtrapolation extrapolation = SplineExtrapolation.Constant,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nKnots < 2)
        {
            throw new ArgumentException("Number of knots must be at least 2.", nameof(nKnots));
        }

        if (degree < 0 || degree > 5)
        {
            throw new ArgumentException("Degree must be between 0 and 5.", nameof(degree));
        }

        _nKnots = nKnots;
        _degree = degree;
        _knotStrategy = knotStrategy;
        _includeIntercept = includeIntercept;
        _extrapolation = extrapolation;
    }

    /// <summary>
    /// Computes the knot positions for each feature.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    protected override void FitCore(Matrix<T> data)
    {
        if (data.Rows == 0)
        {
            throw new ArgumentException(
                "Input data must have at least one sample to fit spline knots.",
                nameof(data));
        }

        _nInputFeatures = data.Columns;
        var columnsToProcess = GetColumnsToProcess(_nInputFeatures);

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                FitCoreDouble(data, columnsToProcess);
                return;
            }
            if (typeof(T) == typeof(float))
            {
                FitCoreFloat(data, columnsToProcess);
                return;
            }
        }

        var processSet = new HashSet<int>(columnsToProcess);

        _knots = new Tensor<T>[_nInputFeatures];

        // Number of spline basis functions per feature
        // For B-splines with m knots and degree d: number of basis = m - d - 1
        // Our knot vector has: (degree+1) lower + nKnots internal + (degree+1) upper = nKnots + 2*(degree+1) knots
        // So: nBasis = nKnots + 2*(degree+1) - degree - 1 = nKnots + degree + 1
        // Without intercept (drop first basis): nKnots + degree
        _nSplineFeatures = _nKnots + _degree + 1;
        if (!_includeIntercept)
        {
            _nSplineFeatures -= 1;
        }

        int numOutputCols = 0;

        for (int col = 0; col < _nInputFeatures; col++)
        {
            if (!processSet.Contains(col))
            {
                // Pass-through columns
                _knots[col] = new Tensor<T>(new[] { 0 });
                numOutputCols += 1;
                continue;
            }

            // Sorted values of this column
            var values = Engine.TensorSort(PreprocessingTensorOps.Column(data, col)).Item1;

            // Create knots based on strategy
            // Fitted state: copy the engine result out of any tensor arena that would hand its buffer out again
            // Half and BFloat16 are placed in float: max - min of finite Half values overflows past 65504
            var knots = PreprocessingTensorOps.IsNarrowFloat<T>()
                ? CreateKnots(values.Cast<float>()).Cast<T>()
                : CreateKnots(values);
            _knots[col] = new Tensor<T>(knots.Shape.ToArray(), knots.ToVector());
            numOutputCols += _nSplineFeatures;
        }

        _nOutputFeatures = numOutputCols;
    }

    /// <summary>
    /// Builds the full knot vector of a column from its ascending values: (degree + 1) repeated boundary
    /// knots at each end around the uniform or quantile internal knots.
    /// </summary>
    private Tensor<TC> CreateKnots<TC>(Tensor<TC> sortedValues)
    {
        var engine = Engine;
        var ops = MathHelper.GetNumericOperations<TC>();
        int count = sortedValues.Length;
        TC minVal = sortedValues.GetFlat(0);
        TC maxVal = sortedValues.GetFlat(count - 1);
        var positions = engine.TensorAddScalar(PreprocessingTensorOps.Range<TC>(_nKnots), ops.One); // i + 1

        // Create internal knots
        Tensor<TC> internalKnots;
        if (_knotStrategy == SplineKnotStrategy.Uniform)
        {
            // Evenly spaced knots: min + (i + 1) / (nKnots + 1) * (max - min). The position fraction is formed
            // first so the product never exceeds the range (Half overflows at 65504 when (i + 1) * range does).
            internalKnots = engine.TensorAddScalar(
                engine.TensorMultiplyScalar(
                    engine.TensorDivideScalar(positions, ops.FromDouble(_nKnots + 1)),
                    ops.Subtract(maxVal, minVal)),
                minVal);
        }
        else // Quantile
        {
            // Knots at quantile positions, linearly interpolated between the neighbouring order statistics.
            // Knot i sits at row position (i + 1) * (count - 1) / (nKnots + 1). The positions are row indices,
            // so they are split exactly in integers (not in T, where Half cannot represent indices past 2048)
            // into a whole part and a remainder; the fraction remainder / (nKnots + 1) is formed in T by one
            // engine divide, and an exact position (zero remainder) takes its order statistic unchanged.
            int denominator = _nKnots + 1;
            var lowerIndex = new int[_nKnots];
            var upperIndex = new int[_nKnots];
            var remainders = new int[_nKnots];
            var exact = new bool[_nKnots];
            for (int i = 0; i < _nKnots; i++)
            {
                long position = (long)(i + 1) * (count - 1);
                lowerIndex[i] = (int)(position / denominator);
                remainders[i] = (int)(position % denominator);
                exact[i] = remainders[i] == 0;
                upperIndex[i] = exact[i] ? lowerIndex[i] : lowerIndex[i] + 1;
            }

            var knotShape = new[] { _nKnots };
            var fractions = engine.TensorDivideScalar(
                new Tensor<int>(remainders, knotShape).Cast<TC>(), ops.FromDouble(denominator));
            var lowerValues = engine.TensorIndexSelect(sortedValues, new Tensor<int>(lowerIndex, knotShape), 0);
            var upperValues = engine.TensorIndexSelect(sortedValues, new Tensor<int>(upperIndex, knotShape), 0);
            var interpolated = engine.TensorAdd(lowerValues, engine.TensorMultiply(
                fractions, engine.TensorSubtract(upperValues, lowerValues)));
            internalKnots = engine.TensorWhere(exact, lowerValues, interpolated);
        }

        // Create full knot vector with boundary knots
        // For B-splines, we need (degree + 1) repeated knots at boundaries
        return engine.TensorConcatenate(new[]
        {
            PreprocessingTensorOps.Filled(new[] { _degree + 1 }, minVal),
            internalKnots,
            PreprocessingTensorOps.Filled(new[] { _degree + 1 }, maxVal),
        }, 0);
    }

    /// <summary>
    /// Transforms the data by computing B-spline basis values.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The B-spline basis features.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_knots is null)
        {
            throw new InvalidOperationException("Transformer has not been fitted.");
        }

        if (data.Columns != _nInputFeatures)
        {
            throw new ArgumentException(
                $"Input has {data.Columns} features, but SplineTransformer was fitted with {_nInputFeatures} features.",
                nameof(data));
        }

        var engine = Engine;
        int numRows = data.Rows;
        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null)
        {
            if (typeof(T) == typeof(double))
            {
                return TransformCoreDouble(data, GetColumnsToProcess(data.Columns));
            }
            if (typeof(T) == typeof(float))
            {
                return TransformCoreFloat(data, GetColumnsToProcess(data.Columns));
            }
        }

        var processSet = new HashSet<int>(GetColumnsToProcess(data.Columns));
        var blocks = new List<Tensor<T>>(data.Columns);
        int startIdx = _includeIntercept ? 0 : 1;

        for (int col = 0; col < data.Columns; col++)
        {
            var column = PreprocessingTensorOps.Column(data, col);
            if (!processSet.Contains(col) || _knots[col].Length == 0)
            {
                // Pass-through column
                blocks.Add(engine.Reshape(column, new[] { numRows, 1 }));
                continue;
            }

            // Compute B-spline basis for this column
            // Half and BFloat16 are evaluated in float: x - knot overflows past 65504 (inf * a zero basis is NaN),
            // and the 1e-10 interval guard, raised to 2^-14 in Half, would drop valid small intervals
            var basis = PreprocessingTensorOps.IsNarrowFloat<T>()
                ? ComputeBSplineBasis(column.Cast<float>(), _knots[col].Cast<float>()).Cast<T>()
                : ComputeBSplineBasis(column, _knots[col]);
            int nBasis = basis.Shape[1];
            blocks.Add(engine.TensorSlice(basis, new[] { 0, startIdx }, new[] { numRows, nBasis - startIdx }));
        }

        if (blocks.Count == 0)
            return new Matrix<T>(numRows, 0);
        return engine.TensorConcatenate(blocks.ToArray(), 1).ToMatrix();
    }

    /// <summary>
    /// The <c>[rows, basis]</c> B-spline basis values of every entry of <paramref name="x"/> (Cox-de Boor recursion).
    /// </summary>
    private Tensor<TC> ComputeBSplineBasis<TC>(Tensor<TC> x, Tensor<TC> knots)
    {
        var engine = Engine;
        var ops = MathHelper.GetNumericOperations<TC>();
        int rows = x.Length;
        int nKnotValues = knots.Length;
        int n = nKnotValues - _degree - 1; // Number of basis functions
        var shape = new[] { rows, n };

        // Handle extrapolation: Constant clamps to the boundary knots, Linear leaves x as is
        if (_extrapolation == SplineExtrapolation.Constant)
            x = engine.TensorClamp(x, knots.GetFlat(_degree), knots.GetFlat(nKnotValues - _degree - 1));

        var xs = engine.TensorBroadcastTo(engine.Reshape(x, new[] { rows, 1 }), shape);
        Tensor<TC> KnotRow(int offset) =>
            engine.TensorBroadcastTo(engine.Reshape(engine.TensorSlice(knots, new[] { offset }, new[] { n }), new[] { 1, n }), shape);

        // Start with degree 0 (step functions): knots[i] <= x < knots[i + 1]
        var basis = engine.TensorMultiply(
            PreprocessingTensorOps.Not(engine.TensorLessThan(xs, KnotRow(0))),
            engine.TensorLessThan(xs, KnotRow(1)));

        // Handle the last interval (include right endpoint)
        var atEnd = engine.TensorEquals(x, knots.GetFlat(nKnotValues - 1));
        var lastColumn = new Tensor<TC>(new[] { 1, n });
        lastColumn.SetFlat(n - 1, ops.One);
        var setLast = engine.TensorMultiply(
            engine.TensorBroadcastTo(engine.Reshape(atEnd, new[] { rows, 1 }), shape),
            engine.TensorBroadcastTo(lastColumn, shape));
        basis = engine.TensorAdd(basis, engine.TensorMultiply(setLast, PreprocessingTensorOps.OneMinus(basis)));

        // Recursively build higher degree basis functions
        TC epsilon = PreprocessingTensorOps.Tolerance<TC>(1e-10);
        TC one = ops.One;
        var hasNext = engine.TensorBroadcastTo(engine.TensorSubtract(PreprocessingTensorOps.Filled(new[] { 1, n }, one), lastColumn), shape);
        for (int d = 1; d <= _degree; d++)
        {
            var left = KnotRow(0);
            var leftNext = KnotRow(1);
            var right = KnotRow(d);
            var rightNext = KnotRow(d + 1);
            var denom1 = engine.TensorSubtract(right, left);
            var denom2 = engine.TensorSubtract(rightNext, leftNext);
            var valid1 = engine.TensorGreaterThan(denom1, epsilon);
            var valid2 = engine.TensorMultiply(engine.TensorGreaterThan(denom2, epsilon), hasNext);

            // term1 = (x - knots[i]) / denom1 * N[i]; term2 = (knots[i + d + 1] - x) / denom2 * N[i + 1]
            var safe1 = engine.TensorWhere(valid1, denom1, PreprocessingTensorOps.Filled(shape, one));
            var safe2 = engine.TensorWhere(valid2, denom2, PreprocessingTensorOps.Filled(shape, one));
            var nextBasis = n > 1
                ? engine.TensorConcatenate(new[]
                {
                    engine.TensorSlice(basis, new[] { 0, 1 }, new[] { rows, n - 1 }),
                    new Tensor<TC>(new[] { rows, 1 }),
                }, 1)
                : new Tensor<TC>(shape);
            var term1 = engine.TensorMultiply(
                engine.TensorMultiply(engine.TensorDivide(engine.TensorSubtract(xs, left), safe1), basis), valid1);
            var term2 = engine.TensorMultiply(
                engine.TensorMultiply(engine.TensorDivide(engine.TensorSubtract(rightNext, xs), safe2), nextBasis), valid2);
            basis = engine.TensorAdd(term1, term2);
        }

        return basis;
    }

    private void FitCoreDouble(Matrix<T> data, int[] columnsToProcess)
    {
        int rows = data.Rows;
        int cols = _nInputFeatures;
        _knots = new Tensor<T>[cols];
        _nSplineFeatures = _nKnots + _degree + 1 - (_includeIntercept ? 0 : 1);

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        double[]? colBuf = _knotStrategy == SplineKnotStrategy.Quantile ? ArrayPool<double>.Shared.Rent(rows) : null;
        try
        {
            Array.Clear(selected, 0, cols);
            for (int i = 0; i < columnsToProcess.Length; i++)
            {
                selected[columnsToProcess[i]] = true;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            int fullLen = _nKnots + 2 * (_degree + 1);
            int numOutputCols = 0;

            for (int col = 0; col < cols; col++)
            {
                if (!selected[col])
                {
                    _knots[col] = new Tensor<T>(new[] { 0 });
                    numOutputCols += 1;
                    continue;
                }

                var knotVec = new Vector<T>(fullLen);
                ref double kDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(knotVec.AsWritableSpan()));

                if (_knotStrategy == SplineKnotStrategy.Uniform)
                {
                    double minVal = Unsafe.Add(ref src, col);
                    double maxVal = minVal;
                    for (int r = 1; r < rows; r++)
                    {
                        double v = Unsafe.Add(ref src, r * cols + col);
                        if (double.IsNaN(v))
                        {
                            minVal = double.NaN;
                            maxVal = double.NaN;
                            break;
                        }
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }

                    double range = maxVal - minVal;
                    double denom = _nKnots + 1;
                    int b = _degree + 1;
                    for (int i = 0; i < b; i++) Unsafe.Add(ref kDst, i) = minVal;
                    for (int i = 0; i < _nKnots; i++)
                    {
                        Unsafe.Add(ref kDst, b + i) = minVal + ((i + 1) / denom) * range;
                    }
                    for (int i = 0; i < b; i++) Unsafe.Add(ref kDst, b + _nKnots + i) = maxVal;
                }
                else
                {
                    double[] buf = colBuf ?? ArrayPool<double>.Shared.Rent(rows);
                    for (int r = 0; r < rows; r++)
                    {
                        buf[r] = Unsafe.Add(ref src, r * cols + col);
                    }
                    Array.Sort(buf, 0, rows);

                    double minVal = buf[0];
                    double maxVal = buf[rows - 1];
                    int b = _degree + 1;
                    int denom = _nKnots + 1;
                    for (int i = 0; i < b; i++) Unsafe.Add(ref kDst, i) = minVal;
                    for (int i = 0; i < _nKnots; i++)
                    {
                        long position = (long)(i + 1) * (rows - 1);
                        int lo = (int)(position / denom);
                        int rem = (int)(position % denom);
                        if (rem == 0)
                        {
                            Unsafe.Add(ref kDst, b + i) = buf[lo];
                        }
                        else
                        {
                            double frac = (double)rem / denom;
                            Unsafe.Add(ref kDst, b + i) = buf[lo] + frac * (buf[lo + 1] - buf[lo]);
                        }
                    }
                    for (int i = 0; i < b; i++) Unsafe.Add(ref kDst, b + _nKnots + i) = maxVal;
                }

                _knots[col] = new Tensor<T>(new[] { fullLen }, knotVec);
                numOutputCols += _nSplineFeatures;
            }

            _nOutputFeatures = numOutputCols;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            if (colBuf is not null) ArrayPool<double>.Shared.Return(colBuf);
        }
    }

    private void FitCoreFloat(Matrix<T> data, int[] columnsToProcess)
    {
        int rows = data.Rows;
        int cols = _nInputFeatures;
        _knots = new Tensor<T>[cols];
        _nSplineFeatures = _nKnots + _degree + 1 - (_includeIntercept ? 0 : 1);

        bool[] selected = ArrayPool<bool>.Shared.Rent(cols);
        float[]? colBuf = _knotStrategy == SplineKnotStrategy.Quantile ? ArrayPool<float>.Shared.Rent(rows) : null;
        try
        {
            Array.Clear(selected, 0, cols);
            for (int i = 0; i < columnsToProcess.Length; i++)
            {
                selected[columnsToProcess[i]] = true;
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            int fullLen = _nKnots + 2 * (_degree + 1);
            int numOutputCols = 0;

            for (int col = 0; col < cols; col++)
            {
                if (!selected[col])
                {
                    _knots[col] = new Tensor<T>(new[] { 0 });
                    numOutputCols += 1;
                    continue;
                }

                var knotVec = new Vector<T>(fullLen);
                ref float kDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(knotVec.AsWritableSpan()));

                if (_knotStrategy == SplineKnotStrategy.Uniform)
                {
                    float minVal = Unsafe.Add(ref src, col);
                    float maxVal = minVal;
                    for (int r = 1; r < rows; r++)
                    {
                        float v = Unsafe.Add(ref src, r * cols + col);
                        if (v < minVal) minVal = v;
                        if (v > maxVal) maxVal = v;
                    }

                    float range = maxVal - minVal;
                    float denom = _nKnots + 1;
                    int b = _degree + 1;
                    for (int i = 0; i < b; i++) Unsafe.Add(ref kDst, i) = minVal;
                    for (int i = 0; i < _nKnots; i++)
                    {
                        Unsafe.Add(ref kDst, b + i) = minVal + ((i + 1) / denom) * range;
                    }
                    for (int i = 0; i < b; i++) Unsafe.Add(ref kDst, b + _nKnots + i) = maxVal;
                }
                else
                {
                    float[] buf = colBuf ?? ArrayPool<float>.Shared.Rent(rows);
                    for (int r = 0; r < rows; r++)
                    {
                        buf[r] = Unsafe.Add(ref src, r * cols + col);
                    }
                    Array.Sort(buf, 0, rows);

                    float minVal = buf[0];
                    float maxVal = buf[rows - 1];
                    int b = _degree + 1;
                    int denom = _nKnots + 1;
                    for (int i = 0; i < b; i++) Unsafe.Add(ref kDst, i) = minVal;
                    for (int i = 0; i < _nKnots; i++)
                    {
                        long position = (long)(i + 1) * (rows - 1);
                        int lo = (int)(position / denom);
                        int rem = (int)(position % denom);
                        if (rem == 0)
                        {
                            Unsafe.Add(ref kDst, b + i) = buf[lo];
                        }
                        else
                        {
                            float frac = (float)rem / denom;
                            Unsafe.Add(ref kDst, b + i) = buf[lo] + frac * (buf[lo + 1] - buf[lo]);
                        }
                    }
                    for (int i = 0; i < b; i++) Unsafe.Add(ref kDst, b + _nKnots + i) = maxVal;
                }

                _knots[col] = new Tensor<T>(new[] { fullLen }, knotVec);
                numOutputCols += _nSplineFeatures;
            }

            _nOutputFeatures = numOutputCols;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            if (colBuf is not null) ArrayPool<float>.Shared.Return(colBuf);
        }
    }

    private Matrix<T> TransformCoreDouble(Matrix<T> data, int[] columnsToProcess)
    {
        int numRows = data.Rows;
        int inCols = data.Columns;
        var knotsArr = _knots;
        if (knotsArr is null || numRows == 0)
        {
            return new Matrix<T>(numRows, _nOutputFeatures);
        }

        int startIdx = _includeIntercept ? 0 : 1;
        int degree = _degree;
        bool clamp = _extrapolation == SplineExtrapolation.Constant;
        const double eps = 1e-10;

        bool[] selected = ArrayPool<bool>.Shared.Rent(inCols);
        int[] outOffsets = ArrayPool<int>.Shared.Rent(inCols);
        int maxBasis = _nKnots + degree + 1;
        double[] basisBuf = ArrayPool<double>.Shared.Rent(maxBasis);
        Matrix<T> result;
        try
        {
            Array.Clear(selected, 0, inCols);
            for (int i = 0; i < columnsToProcess.Length; i++)
            {
                selected[columnsToProcess[i]] = true;
            }

            int off = 0;
            for (int col = 0; col < inCols; col++)
            {
                outOffsets[col] = off;
                if (!selected[col] || knotsArr[col].Length == 0)
                {
                    off += 1;
                }
                else
                {
                    off += (knotsArr[col].Length - degree - 1) - startIdx;
                }
            }

            int outCols = off;
            result = new Matrix<T>(numRows, outCols);
            if (outCols == 0)
            {
                return result;
            }

            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int col = 0; col < inCols; col++)
            {
                int outOff = outOffsets[col];
                if (!selected[col] || knotsArr[col].Length == 0)
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        Unsafe.Add(ref dst, r * outCols + outOff) = Unsafe.Add(ref src, r * inCols + col);
                    }
                    continue;
                }

                var knotSpan = knotsArr[col].AsSpan();
                int nKnotValues = knotSpan.Length;
                int nBasis = nKnotValues - degree - 1;
                int nOut = nBasis - startIdx;
                ref double kRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(knotSpan));
                double lowBound = Unsafe.Add(ref kRef, degree);
                double highBound = Unsafe.Add(ref kRef, nKnotValues - degree - 1);
                double lastKnot = Unsafe.Add(ref kRef, nKnotValues - 1);

                for (int r = 0; r < numRows; r++)
                {
                    double x = Unsafe.Add(ref src, r * inCols + col);
                    if (clamp)
                    {
                        if (x < lowBound) x = lowBound;
                        else if (x > highBound) x = highBound;
                    }

                    for (int i = 0; i < nBasis; i++)
                    {
                        basisBuf[i] = (x >= Unsafe.Add(ref kRef, i) && x < Unsafe.Add(ref kRef, i + 1)) ? 1.0 : 0.0;
                    }
                    if (x == lastKnot)
                    {
                        basisBuf[nBasis - 1] = 1.0;
                    }

                    for (int d = 1; d <= degree; d++)
                    {
                        for (int i = 0; i < nBasis; i++)
                        {
                            double left = Unsafe.Add(ref kRef, i);
                            double denom1 = Unsafe.Add(ref kRef, i + d) - left;
                            double term1 = denom1 > eps ? ((x - left) / denom1) * basisBuf[i] : 0.0;
                            double term2 = 0.0;
                            if (i + 1 < nBasis)
                            {
                                double rightNext = Unsafe.Add(ref kRef, i + d + 1);
                                double denom2 = rightNext - Unsafe.Add(ref kRef, i + 1);
                                if (denom2 > eps)
                                {
                                    term2 = ((rightNext - x) / denom2) * basisBuf[i + 1];
                                }
                            }
                            basisBuf[i] = term1 + term2;
                        }
                    }

                    int dstBase = r * outCols + outOff;
                    for (int i = 0; i < nOut; i++)
                    {
                        Unsafe.Add(ref dst, dstBase + i) = basisBuf[startIdx + i];
                    }
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            ArrayPool<int>.Shared.Return(outOffsets);
            ArrayPool<double>.Shared.Return(basisBuf);
        }

        return result;
    }

    private Matrix<T> TransformCoreFloat(Matrix<T> data, int[] columnsToProcess)
    {
        int numRows = data.Rows;
        int inCols = data.Columns;
        var knotsArr = _knots;
        if (knotsArr is null || numRows == 0 || _nOutputFeatures == 0)
        {
            return new Matrix<T>(numRows, _nOutputFeatures);
        }

        var result = new Matrix<T>(numRows, _nOutputFeatures);
        int outCols = _nOutputFeatures;
        int startIdx = _includeIntercept ? 0 : 1;
        int degree = _degree;
        bool clamp = _extrapolation == SplineExtrapolation.Constant;
        const float eps = 1e-10f;

        bool[] selected = ArrayPool<bool>.Shared.Rent(inCols);
        int[] outOffsets = ArrayPool<int>.Shared.Rent(inCols);
        int maxBasis = _nKnots + degree + 1;
        float[] basisBuf = ArrayPool<float>.Shared.Rent(maxBasis);
        try
        {
            Array.Clear(selected, 0, inCols);
            for (int i = 0; i < columnsToProcess.Length; i++)
            {
                selected[columnsToProcess[i]] = true;
            }

            int off = 0;
            for (int col = 0; col < inCols; col++)
            {
                outOffsets[col] = off;
                if (!selected[col] || knotsArr[col].Length == 0)
                {
                    off += 1;
                }
                else
                {
                    off += (knotsArr[col].Length - degree - 1) - startIdx;
                }
            }

            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));

            for (int col = 0; col < inCols; col++)
            {
                int outOff = outOffsets[col];
                if (!selected[col] || knotsArr[col].Length == 0)
                {
                    for (int r = 0; r < numRows; r++)
                    {
                        Unsafe.Add(ref dst, r * outCols + outOff) = Unsafe.Add(ref src, r * inCols + col);
                    }
                    continue;
                }

                var knotSpan = knotsArr[col].AsSpan();
                int nKnotValues = knotSpan.Length;
                int nBasis = nKnotValues - degree - 1;
                int nOut = nBasis - startIdx;
                ref float kRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(knotSpan));
                float lowBound = Unsafe.Add(ref kRef, degree);
                float highBound = Unsafe.Add(ref kRef, nKnotValues - degree - 1);
                float lastKnot = Unsafe.Add(ref kRef, nKnotValues - 1);

                for (int r = 0; r < numRows; r++)
                {
                    float x = Unsafe.Add(ref src, r * inCols + col);
                    if (clamp)
                    {
                        if (x < lowBound) x = lowBound;
                        else if (x > highBound) x = highBound;
                    }

                    for (int i = 0; i < nBasis; i++)
                    {
                        basisBuf[i] = (x >= Unsafe.Add(ref kRef, i) && x < Unsafe.Add(ref kRef, i + 1)) ? 1f : 0f;
                    }
                    if (x == lastKnot)
                    {
                        basisBuf[nBasis - 1] = 1f;
                    }

                    for (int d = 1; d <= degree; d++)
                    {
                        for (int i = 0; i < nBasis; i++)
                        {
                            float left = Unsafe.Add(ref kRef, i);
                            float denom1 = Unsafe.Add(ref kRef, i + d) - left;
                            float term1 = denom1 > eps ? ((x - left) / denom1) * basisBuf[i] : 0f;
                            float term2 = 0f;
                            if (i + 1 < nBasis)
                            {
                                float rightNext = Unsafe.Add(ref kRef, i + d + 1);
                                float denom2 = rightNext - Unsafe.Add(ref kRef, i + 1);
                                if (denom2 > eps)
                                {
                                    term2 = ((rightNext - x) / denom2) * basisBuf[i + 1];
                                }
                            }
                            basisBuf[i] = term1 + term2;
                        }
                    }

                    int dstBase = r * outCols + outOff;
                    for (int i = 0; i < nOut; i++)
                    {
                        Unsafe.Add(ref dst, dstBase + i) = basisBuf[startIdx + i];
                    }
                }
            }
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(selected);
            ArrayPool<int>.Shared.Return(outOffsets);
            ArrayPool<float>.Shared.Return(basisBuf);
        }

        return result;
    }

    /// <summary>
    /// Inverse transformation is not supported for spline basis functions.
    /// </summary>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("SplineTransformer does not support inverse transformation.");
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_knots is null)
        {
            return Array.Empty<string>();
        }

        var columnsToProcess = GetColumnsToProcess(_nInputFeatures);
        var processSet = new HashSet<int>(columnsToProcess);

        var names = new List<string>();

        for (int col = 0; col < _nInputFeatures; col++)
        {
            string baseName = inputFeatureNames is not null && col < inputFeatureNames.Length
                ? inputFeatureNames[col]
                : $"x{col}";

            if (!processSet.Contains(col) || _knots[col].Length == 0)
            {
                names.Add(baseName);
                continue;
            }

            int startIdx = _includeIntercept ? 0 : 1;
            for (int i = startIdx; i < _nSplineFeatures + startIdx; i++)
            {
                names.Add($"{baseName}_spline{i}");
            }
        }

        return names.ToArray();
    }
}

/// <summary>
/// Strategy for placing spline knots.
/// </summary>
public enum SplineKnotStrategy
{
    /// <summary>
    /// Place knots uniformly across the feature range.
    /// </summary>
    Uniform,

    /// <summary>
    /// Place knots at quantile positions (equal number of samples between knots).
    /// </summary>
    Quantile
}

/// <summary>
/// How to handle values outside the knot range.
/// </summary>
public enum SplineExtrapolation
{
    /// <summary>
    /// Use the boundary value (clip to knot range).
    /// </summary>
    Constant,

    /// <summary>
    /// Linearly extrapolate beyond the knots.
    /// </summary>
    Linear
}
