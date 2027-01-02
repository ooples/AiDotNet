using System.Runtime.CompilerServices;

namespace AiDotNet.Interpolation;

/// <summary>
/// Implements cubic spline interpolation for one-dimensional data points.
/// </summary>
/// <remarks>
/// Cubic spline interpolation creates a smooth curve that passes through all given data points.
/// The curve consists of piecewise cubic polynomials with continuous first and second derivatives.
/// 
/// <b>For Beginners:</b> This class helps you estimate values between known data points.
/// Imagine you have measurements at specific times (like temperature readings every hour),
/// and you want to estimate what happened between those measurements. Cubic spline
/// interpolation creates a smooth curve that passes through all your known points and
/// provides natural-looking estimates for the points in between. It's like connecting
/// dots with a flexible curve rather than straight lines.
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
public partial class CubicSplineInterpolation<T> : IInterpolation<T>
{
    /// <summary>
    /// The x-coordinates of the data points (independent variable).
    /// </summary>
    private readonly Vector<T> _x;

    /// <summary>
    /// The y-coordinates of the data points (dependent variable).
    /// </summary>
    private readonly Vector<T> _y;

    /// <summary>
    /// The constant coefficients of the cubic polynomials (equal to the y values).
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Vector<T> _a;

    /// <summary>
    /// The coefficients of the linear terms in the cubic polynomials.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Vector<T> _b;

    /// <summary>
    /// The coefficients of the quadratic terms in the cubic polynomials.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Vector<T> _c;

    /// <summary>
    /// The coefficients of the cubic terms in the cubic polynomials.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Vector<T> _d;

    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Creates a new cubic spline interpolation from the given data points.
    /// </summary>
    /// <remarks>
    /// The constructor initializes the spline by calculating all the coefficients
    /// needed for interpolation.
    /// 
    /// <b>For Beginners:</b> When you create a new CubicSplineInterpolation object with your data points,
    /// it automatically does all the complex math needed to set up the smooth curve.
    /// You just need to provide the x and y coordinates of your known points, and the
    /// constructor handles the rest.
    /// </remarks>
    /// <param name="x">The x-coordinates of the data points (must be in ascending order).</param>
    /// <param name="y">The y-coordinates of the data points.</param>
    public CubicSplineInterpolation(Vector<T> x, Vector<T> y)
    {
        _x = x;
        _y = y;
        _numOps = MathHelper.GetNumericOperations<T>();

        int n = x.Length - 1;
        _a = y.Clone();
        _b = new Vector<T>(n);
        _c = new Vector<T>(n + 1);
        _d = new Vector<T>(n);

        CalculateCoefficients();
    }

    /// <summary>
    /// Calculates the interpolated y-value for a given x-value using cubic spline interpolation.
    /// </summary>
    /// <remarks>
    /// This method finds the interval containing the x-value and evaluates the corresponding
    /// cubic polynomial at that point.
    /// 
    /// <b>For Beginners:</b> This is the main method you'll use after creating the interpolation.
    /// Give it any x-value within your data range, and it will return the estimated y-value
    /// at that point. It's like asking "if I have this x-value, what would the y-value be
    /// on the smooth curve that passes through all my known points?"
    /// </remarks>
    /// <param name="x">The x-value at which to interpolate.</param>
    /// <returns>The interpolated y-value at the given x-value.</returns>
    public T Interpolate(T x)
    {
        // Find which interval contains the x-value
        int i = FindInterval(x);

        // Calculate the distance from the left endpoint of the interval
        T dx = _numOps.Subtract(x, _x[i]);

        // Evaluate the cubic polynomial: a + b*dx + c*dx² + d*dx³
        return _numOps.Add(
            _numOps.Add(
                _numOps.Add(
                    _a[i],
                    _numOps.Multiply(_b[i], dx)
                ),
                _numOps.Multiply(_c[i], _numOps.Multiply(dx, dx))
            ),
            _numOps.Multiply(_d[i], _numOps.Multiply(_numOps.Multiply(dx, dx), dx))
        );
    }

    internal Tensor<T> EvaluateMidpoints()
    {
        int n = _x.Length - 1;
        if (n <= 0)
        {
            return new Tensor<T>(new[] { 0 });
        }

        var engine = AiDotNetEngine.Current;
        var xTensor = Tensor<T>.FromVector(_x);
        var xLeft = engine.TensorSlice(xTensor, new[] { 0 }, new[] { n });
        var xRight = engine.TensorSlice(xTensor, new[] { 1 }, new[] { n });
        var dx = engine.TensorMultiplyScalar(engine.TensorSubtract(xRight, xLeft), _numOps.FromDouble(0.5));
        var dx2 = engine.TensorMultiply(dx, dx);
        var dx3 = engine.TensorMultiply(dx2, dx);

        var a = engine.TensorSlice(Tensor<T>.FromVector(_a), new[] { 0 }, new[] { n });
        var b = Tensor<T>.FromVector(_b);
        var c = engine.TensorSlice(Tensor<T>.FromVector(_c), new[] { 0 }, new[] { n });
        var d = Tensor<T>.FromVector(_d);

        return engine.TensorAdd(
            engine.TensorAdd(
                engine.TensorAdd(a, engine.TensorMultiply(b, dx)),
                engine.TensorMultiply(c, dx2)),
            engine.TensorMultiply(d, dx3));
    }

    /// <summary>
    /// Calculates the coefficients of the cubic spline polynomials.
    /// </summary>
    /// <remarks>
    /// This method implements the tridiagonal algorithm to solve for the coefficients
    /// of the cubic spline. It ensures that the resulting curve is continuous and has
    /// continuous first and second derivatives at all data points.
    /// 
    /// <b>For Beginners:</b> This method does the complex math needed to create a smooth curve.
    /// It calculates the coefficients (a, b, c, d) that define the shape of the curve
    /// between each pair of data points. These coefficients ensure that the curve not only
    /// passes through all points but also transitions smoothly between segments.
    /// </remarks>
    private void CalculateCoefficients()
    {
        int n = _x.Length - 1;
        if (n <= 0)
        {
            return;
        }

        if (typeof(T) == typeof(double))
        {
            var xVec = _x;
            var yVec = _y;
            var bVec = _b;
            var cVec = _c;
            var dVec = _d;
            CalculateCoefficientsDouble(
                Unsafe.As<Vector<T>, Vector<double>>(ref xVec).AsSpan(),
                Unsafe.As<Vector<T>, Vector<double>>(ref yVec).AsSpan(),
                Unsafe.As<Vector<T>, Vector<double>>(ref bVec).AsWritableSpan(),
                Unsafe.As<Vector<T>, Vector<double>>(ref cVec).AsWritableSpan(),
                Unsafe.As<Vector<T>, Vector<double>>(ref dVec).AsWritableSpan(),
                n);
            return;
        }

        var xDouble = Tensor<T>.FromVector(_x).Contiguous().Cast<double>().Data.Span;
        var yDouble = Tensor<T>.FromVector(_y).Contiguous().Cast<double>().Data.Span;
        var bArr = new double[n];
        var cArr = new double[n + 1];
        var dArr = new double[n];
        CalculateCoefficientsDouble(xDouble, yDouble, bArr, cArr, dArr, n);

        new Tensor<double>(bArr, new[] { n }).Cast<T>().Data.Span.CopyTo(_b.AsWritableSpan());
        new Tensor<double>(cArr, new[] { n + 1 }).Cast<T>().Data.Span.CopyTo(_c.AsWritableSpan());
        new Tensor<double>(dArr, new[] { n }).Cast<T>().Data.Span.CopyTo(_d.AsWritableSpan());
    }

    private static void CalculateCoefficientsDouble(
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> y,
        Span<double> b,
        Span<double> c,
        Span<double> d,
        int n)
    {
        var h = new double[n];
        for (int i = 0; i < n; i++)
        {
            h[i] = x[i + 1] - x[i];
        }

        var alpha = new double[n];
        for (int i = 1; i < n; i++)
        {
            alpha[i] = 3.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]);
        }

        var l = new double[n + 1];
        var mu = new double[n + 1];
        var z = new double[n + 1];

        l[0] = 1.0;
        mu[0] = 0.0;
        z[0] = 0.0;

        for (int i = 1; i < n; i++)
        {
            l[i] = 2.0 * (x[i + 1] - x[i - 1]) - mu[i - 1] * h[i - 1];
            mu[i] = h[i] / l[i];
            z[i] = (alpha[i] - z[i - 1] * h[i - 1]) / l[i];
        }

        l[n] = 1.0;
        z[n] = 0.0;
        c[n] = 0.0;

        for (int j = n - 1; j >= 0; j--)
        {
            c[j] = z[j] - mu[j] * c[j + 1];
            b[j] = (y[j + 1] - y[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0;
            d[j] = (c[j + 1] - c[j]) / (3.0 * h[j]);
        }
    }

    /// <summary>
    /// Finds the index of the interval in the x-array that contains the given x-value.
    /// </summary>
    /// <remarks>
    /// This method uses binary search to efficiently find which interval contains the x-value.
    /// 
    /// <b>For Beginners:</b> This method finds which segment of your data the x-value falls into.
    /// It's like finding which chapter of a book contains a specific page number.
    /// Binary search makes this process very efficient, even with large datasets.
    /// </remarks>
    /// <param name="x">The x-value to locate within the intervals.</param>
    /// <returns>The index of the interval containing the x-value.</returns>
    private int FindInterval(T x)
    {
        return InterpolationSearch.LastKnotAtOrBelow(_x, x, 0, _x.Length - 2);
    }
}
