namespace AiDotNet.Interpolation;

/// <summary>
/// Implements the Not-a-Knot cubic spline interpolation method, which creates a smooth curve through a set of data points.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double, decimal).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Spline interpolation creates a smooth curve that passes through all your data points.
/// Unlike simpler methods, it ensures the curve is not just continuous but also has continuous first and 
/// second derivatives, making it appear very smooth and natural.
/// </para>
/// <para>
/// The "Not-a-Knot" condition is a specific way to handle the endpoints of the curve. In simple terms,
/// it makes the curve extra smooth at the first and last interior points by ensuring the third derivative
/// is continuous there.
/// </para>
/// <para>
/// Think of it like drawing a smooth curve through points with a flexible ruler (spline) that has special
/// properties at the ends to make the transition particularly smooth.
/// </para>
/// <para>
/// This method is excellent for creating natural-looking curves through data points, such as in animation,
/// graphics, or when modeling physical phenomena.
/// </para>
/// </remarks>
public class NotAKnotSplineInterpolation<T> : IInterpolation<T>
{
    /// <summary>
    /// The x-coordinates of the known data points.
    /// </summary>
    private readonly Vector<T> _x;

    /// <summary>
    /// The y-coordinates (values) of the known data points.
    /// </summary>
    private readonly Vector<T> _y;

    /// <summary>
    /// Optional matrix decomposition method used to solve the linear system of equations.
    /// </summary>
    private readonly IMatrixDecomposition<T>? _decomposition;

    /// <summary>
    /// The coefficients of the cubic spline polynomials for each segment.
    /// </summary>
    /// <remarks>
    /// This array contains 4 vectors, each representing a set of coefficients:
    /// - _coefficients[0]: Constant terms (a)
    /// - _coefficients[1]: Linear terms (b)
    /// - _coefficients[2]: Quadratic terms (c)
    /// - _coefficients[3]: Cubic terms (d)
    /// </remarks>
    private readonly Vector<T>[] _coefficients;

    /// <summary>
    /// Operations for performing numeric calculations with generic type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes a new instance of the <see cref="NotAKnotSplineInterpolation{T}"/> class.
    /// </summary>
    /// <param name="x">The x-coordinates of the known data points.</param>
    /// <param name="y">The y-coordinates (values) of the known data points.</param>
    /// <param name="decomposition">Optional matrix decomposition method to use for solving the system of equations.</param>
    /// <exception cref="ArgumentException">
    /// Thrown when input vectors have different lengths or when fewer than 4 points are provided.
    /// </exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor takes two vectors (arrays) of equal length:
    /// - The x vector contains the input values (like time points, positions, etc.)
    /// - The y vector contains the corresponding output values
    /// </para>
    /// <para>
    /// For example, if you're tracking temperature over time, x might be the hours [1,2,3,4]
    /// and y might be the temperatures [68,72,75,73].
    /// </para>
    /// <para>
    /// When you create this object, it automatically calculates the mathematical formula
    /// needed to create a smooth curve through all your points.
    /// </para>
    /// <para>
    /// The optional decomposition parameter is for advanced users who want to specify a particular
    /// method for solving the internal mathematical equations.
    /// </para>
    /// </remarks>
    public NotAKnotSplineInterpolation(Vector<T> x, Vector<T> y, IMatrixDecomposition<T>? decomposition = null)
    {
        if (x.Length != y.Length)
            throw new ArgumentException("Input vectors must have the same length.");
        if (x.Length < 4)
            throw new ArgumentException("Not-a-knot spline interpolation requires at least 4 points.");

        _x = x;
        _y = y;
        _decomposition = decomposition;
        _numOps = MathHelper.GetNumericOperations<T>();

        _coefficients = new Vector<T>[4];
        for (int i = 0; i < 4; i++)
        {
            _coefficients[i] = new Vector<T>(x.Length - 1);
        }

        CalculateCoefficients();
    }

    /// <summary>
    /// Performs cubic spline interpolation to estimate a y-value for the given x-value.
    /// </summary>
    /// <param name="x">The x-value for which to estimate the corresponding y-value.</param>
    /// <returns>The interpolated y-value at the specified x-value.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes an x-value and returns the estimated y-value based on the smooth curve
    /// that was created from your data points.
    /// </para>
    /// <para>
    /// For example, if we have data points at x = [1, 3, 5, 7] with values y = [10, 30, 50, 40],
    /// and we ask for x = 4, the method will return a value around 40, which lies on the smooth curve
    /// passing through all four original points.
    /// </para>
    /// <para>
    /// The cubic spline creates a very smooth and natural-looking curve between your points, which is
    /// often more realistic than simpler interpolation methods.
    /// </para>
    /// </remarks>
    public T Interpolate(T x)
    {
        int i = FindInterval(x);
        T dx = _numOps.Subtract(x, _x[i]);
        T dx2 = _numOps.Multiply(dx, dx);
        T dx3 = _numOps.Multiply(dx2, dx);

        // y[i] + b*dx + c*dx^2 + d*dx^3, accumulated in that order
        T result = _y[i];
        result = _numOps.Add(result, _numOps.Multiply(_coefficients[1][i], dx));
        result = _numOps.Add(result, _numOps.Multiply(_coefficients[2][i], dx2));
        result = _numOps.Add(result, _numOps.Multiply(_coefficients[3][i], dx3));

        return result;
    }

    /// <summary>
    /// Calculates the coefficients for the cubic spline polynomials.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method sets up and solves a system of equations to find the coefficients for the cubic spline.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is the "behind the scenes" math that makes the interpolation work. It calculates
    /// the formula for the smooth curve that will pass through all your data points.
    /// </para>
    /// <para>
    /// The method creates a set of cubic polynomials (one for each segment between data points) that together
    /// form a smooth curve. The "Not-a-Knot" condition is a special way to handle the endpoints to make the
    /// curve extra smooth.
    /// </para>
    /// <para>
    /// Each cubic polynomial has the form: a + b(x-xi) + c(x-xi)² + d(x-xi)³, where a, b, c, and d are the
    /// coefficients stored in the _coefficients array.
    /// </para>
    /// </remarks>
    private void CalculateCoefficients()
    {
        var engine = AiDotNetEngine.Current;
        int n = _x.Length;
        Tensor<T> xs = _x.AsTensor();
        Tensor<T> ys = _y.AsTensor();
        T two = _numOps.FromDouble(2);
        T six = _numOps.FromDouble(6);

        // Interval widths h[i] = x[i+1] - x[i] and secant slopes (y[i+1] - y[i]) / h[i]
        Tensor<T> h = engine.TensorSubtract(Slice(xs, 1, n - 1), Slice(xs, 0, n - 1));
        Tensor<T> slope = engine.TensorDivide(engine.TensorSubtract(Slice(ys, 1, n - 1), Slice(ys, 0, n - 1)), h);

        // Set up the interior equations (rows 1..n-2):
        // h[i-1]*m[i-1] + 2*(h[i-1]+h[i])*m[i] + h[i]*m[i+1] = 6*(slope[i] - slope[i-1])
        Tensor<T> interior = Tensor<T>.CreateDefault(new[] { n }, _numOps.One);
        interior[0] = _numOps.Zero;
        interior[n - 1] = _numOps.Zero;
        Tensor<T> zero = Tensor<T>.FromScalar(_numOps.Zero);
        Tensor<T> zerosN = new Tensor<T>(new[] { n });
        Tensor<T> zerosSegments = new Tensor<T>(new[] { n - 1 });

        Tensor<T> hPrev = engine.TensorConcatenate(new[] { zero, h }, 0);
        Tensor<T> hNext = engine.TensorConcatenate(new[] { h, zero }, 0);
        Tensor<T> diagonal = engine.TensorWhere(
            interior,
            engine.TensorMultiplyScalar(engine.TensorAdd(hPrev, hNext), two),
            zerosN);
        Tensor<T> lower = engine.TensorWhere(Slice(interior, 1, n - 1), h, zerosSegments);
        Tensor<T> upper = engine.TensorWhere(Slice(interior, 0, n - 1), h, zerosSegments);
        Matrix<T> A = engine.TensorAdd(
            engine.TensorAdd(engine.TensorDiagEmbed(lower, -1), engine.TensorDiagEmbed(diagonal, 0)),
            engine.TensorDiagEmbed(upper, 1)).ToMatrix();

        Tensor<T> slopePrev = engine.TensorConcatenate(new[] { zero, slope }, 0);
        Tensor<T> slopeNext = engine.TensorConcatenate(new[] { slope, zero }, 0);
        Vector<T> b = engine.TensorWhere(
            interior,
            engine.TensorMultiplyScalar(engine.TensorSubtract(slopeNext, slopePrev), six),
            zerosN).ToVector();

        // Apply not-a-knot conditions
        T h0 = _numOps.Subtract(_x[1], _x[0]);
        T h1 = _numOps.Subtract(_x[2], _x[1]);
        T hn_2 = _numOps.Subtract(_x[n - 2], _x[n - 3]);
        T hn_1 = _numOps.Subtract(_x[n - 1], _x[n - 2]);

        // Third derivative continuous at x1: (m1 - m0)/h0 = (m2 - m1)/h1, i.e. h1*m0 - (h0+h1)*m1 + h0*m2 = 0,
        // and the same at x_{n-2} (scipy CubicSpline bc_type='not-a-knot'). The right-hand side stays 0.
        A[0, 0] = h1;
        A[0, 1] = _numOps.Negate(_numOps.Add(h0, h1));
        A[0, 2] = h0;

        A[n - 1, n - 3] = hn_1;
        A[n - 1, n - 2] = _numOps.Negate(_numOps.Add(hn_2, hn_1));
        A[n - 1, n - 1] = hn_2;

        // Solve the system
        var decomposition = _decomposition ?? new LuDecomposition<T>(A);
        Tensor<T> m = MatrixSolutionHelper.SolveLinearSystem(b, decomposition).AsTensor();
        Tensor<T> mLeft = Slice(m, 0, n - 1);
        Tensor<T> mRight = Slice(m, 1, n - 1);

        // Calculate the coefficients
        _coefficients[0] = Slice(ys, 0, n - 1).ToVector();
        _coefficients[1] = engine.TensorSubtract(
            slope,
            engine.TensorMultiply(
                engine.TensorDivideScalar(h, six),
                engine.TensorAdd(engine.TensorMultiplyScalar(mLeft, two), mRight))).ToVector();
        _coefficients[2] = engine.TensorDivideScalar(mLeft, two).ToVector();
        _coefficients[3] = engine.TensorDivide(
            engine.TensorSubtract(mRight, mLeft),
            engine.TensorMultiplyScalar(h, six)).ToVector();
    }

    /// <summary>
    /// Finds the appropriate interval in the data points for the given x-value.
    /// </summary>
    /// <param name="x">The x-value for which to find the corresponding interval.</param>
    /// <returns>The index of the interval where the x-value belongs.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method determines which segment of the curve should be used for interpolation.
    /// </para>
    /// <para>
    /// Think of it like this: if you have data points at x = [1, 3, 5, 7], and you want to find the y-value
    /// at x = 4, this method will tell you that x = 4 falls between the second and third points (index 1).
    /// </para>
    /// <para>
    /// The method searches through the x-coordinates to find where your input value fits. If the input value
    /// is beyond the last data point, it uses the last interval for extrapolation.
    /// </para>
    /// </remarks>
    private int FindInterval(T x)
    {
        return InterpolationSearch.FirstSegmentReaching(_x, x, 0, _x.Length - 2);
    }

    /// <summary>
    /// Returns <paramref name="length"/> consecutive elements of a vector tensor starting at <paramref name="start"/>.
    /// </summary>
    private static Tensor<T> Slice(Tensor<T> values, int start, int length)
    {
        return AiDotNetEngine.Current.TensorSlice(values, new[] { start }, new[] { length });
    }
}
