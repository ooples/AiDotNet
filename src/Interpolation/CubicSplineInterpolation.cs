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

        var engine = AiDotNetEngine.Current;
        Tensor<T> xs = _x.AsTensor();
        Tensor<T> ys = _y.AsTensor();

        // Calculate interval widths h[i] = x[i+1] - x[i] and secant slopes (y[i+1] - y[i]) / h[i]
        Tensor<T> h = engine.TensorSubtract(
            engine.TensorSlice(xs, new[] { 1 }, new[] { n }),
            engine.TensorSlice(xs, new[] { 0 }, new[] { n }));
        Tensor<T> slopes = engine.TensorDivide(
            engine.TensorSubtract(
                engine.TensorSlice(ys, new[] { 1 }, new[] { n }),
                engine.TensorSlice(ys, new[] { 0 }, new[] { n })),
            h);

        if (n == 1)
        {
            _c[0] = _numOps.Zero;
            _c[1] = _numOps.Zero;
        }
        else
        {
            // Right-hand side of the tridiagonal system for interior knots i = 1..n-1
            Tensor<T> alpha = engine.TensorMultiplyScalar(
                engine.TensorSubtract(
                    engine.TensorSlice(slopes, new[] { 1 }, new[] { n - 1 }),
                    engine.TensorSlice(slopes, new[] { 0 }, new[] { n - 1 })),
                _numOps.FromDouble(3));

            if (typeof(T) == typeof(double))
            {
                SolveNaturalSplineDouble(h, alpha, n);
            }
            else if (typeof(T) == typeof(float))
            {
                SolveNaturalSplineFloat(h, alpha, n);
            }
            else
            {
                double[] xDoubles = ConversionsHelper.ToDoubles(_x.AsSpan());
                double[] hDoubles = ConversionsHelper.ToDoubles(h.AsSpan());
                double[] alphaDoubles = ConversionsHelper.ToDoubles(alpha.AsSpan());
                double[] cDoubles = new double[n + 1];
                SolveNaturalSplineDoubleSpan(xDoubles, hDoubles, alphaDoubles, cDoubles, n);
                ConversionsHelper.FromDoubles(cDoubles, _c.AsWritableSpan());
            }
        }

        // Calculate b and d coefficients from c coefficients:
        // b[j] = slopes[j] - h[j] * (c[j+1] + 2 * c[j]) / 3
        // d[j] = (c[j+1] - c[j]) / (3 * h[j])
        Tensor<T> cTensor = _c.AsTensor();
        Tensor<T> cLeft = engine.TensorSlice(cTensor, new[] { 0 }, new[] { n });
        Tensor<T> cRight = engine.TensorSlice(cTensor, new[] { 1 }, new[] { n });
        T two = _numOps.FromDouble(2);
        T three = _numOps.FromDouble(3);

        Tensor<T> bTensor = engine.TensorSubtract(
            slopes,
            engine.TensorDivideScalar(
                engine.TensorMultiply(h, engine.TensorAdd(cRight, engine.TensorMultiplyScalar(cLeft, two))),
                three));
        Tensor<T> dTensor = engine.TensorDivide(
            engine.TensorSubtract(cRight, cLeft),
            engine.TensorMultiplyScalar(h, three));

        var bSrc = bTensor.AsSpan();
        var bDst = _b.AsWritableSpan();
        if (bSrc.Length == bDst.Length)
        {
            bSrc.CopyTo(bDst);
        }

        var dSrc = dTensor.AsSpan();
        var dDst = _d.AsWritableSpan();
        if (dSrc.Length == dDst.Length)
        {
            dSrc.CopyTo(dDst);
        }
    }

    private void SolveNaturalSplineDouble(Tensor<T> h, Tensor<T> alpha, int n)
    {
        var xVec = _x;
        var cVec = _c;
        var xSpan = Unsafe.As<Vector<T>, Vector<double>>(ref xVec).AsSpan();
        var hSpan = Unsafe.As<Tensor<T>, Tensor<double>>(ref h).AsSpan();
        var alphaSpan = Unsafe.As<Tensor<T>, Tensor<double>>(ref alpha).AsSpan();
        var cSpan = Unsafe.As<Vector<T>, Vector<double>>(ref cVec).AsWritableSpan();
        SolveNaturalSplineDoubleSpan(xSpan, hSpan, alphaSpan, cSpan, n);
    }

    private static void SolveNaturalSplineDoubleSpan(
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> h,
        ReadOnlySpan<double> alpha,
        Span<double> c,
        int n)
    {
        const int maxStackAllocSize = 256;
        double[]? muArr = n + 1 > maxStackAllocSize ? new double[n + 1] : null;
        double[]? zArr = n + 1 > maxStackAllocSize ? new double[n + 1] : null;
        Span<double> mu = muArr is not null ? muArr : stackalloc double[n + 1];
        Span<double> z = zArr is not null ? zArr : stackalloc double[n + 1];

        mu[0] = 0.0;
        z[0] = 0.0;

        for (int i = 1; i < n; i++)
        {
            double li = 2.0 * (x[i + 1] - x[i - 1]) - mu[i - 1] * h[i - 1];
            mu[i] = h[i] / li;
            z[i] = (alpha[i - 1] - z[i - 1] * h[i - 1]) / li;
        }

        z[n] = 0.0;
        c[n] = 0.0;

        for (int j = n - 1; j >= 0; j--)
        {
            c[j] = z[j] - mu[j] * c[j + 1];
        }
    }

    private void SolveNaturalSplineFloat(Tensor<T> h, Tensor<T> alpha, int n)
    {
        var xVec = _x;
        var cVec = _c;
        var xSpan = Unsafe.As<Vector<T>, Vector<float>>(ref xVec).AsSpan();
        var hSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref h).AsSpan();
        var alphaSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref alpha).AsSpan();
        var cSpan = Unsafe.As<Vector<T>, Vector<float>>(ref cVec).AsWritableSpan();

        const int maxStackAllocSize = 256;
        float[]? muArr = n + 1 > maxStackAllocSize ? new float[n + 1] : null;
        float[]? zArr = n + 1 > maxStackAllocSize ? new float[n + 1] : null;
        Span<float> mu = muArr is not null ? muArr : stackalloc float[n + 1];
        Span<float> z = zArr is not null ? zArr : stackalloc float[n + 1];

        mu[0] = 0.0f;
        z[0] = 0.0f;

        for (int i = 1; i < n; i++)
        {
            float li = 2.0f * (xSpan[i + 1] - xSpan[i - 1]) - mu[i - 1] * hSpan[i - 1];
            mu[i] = hSpan[i] / li;
            z[i] = (alphaSpan[i - 1] - z[i - 1] * hSpan[i - 1]) / li;
        }

        z[n] = 0.0f;
        cSpan[n] = 0.0f;

        for (int j = n - 1; j >= 0; j--)
        {
            cSpan[j] = z[j] - mu[j] * cSpan[j + 1];
        }
    }

    /// <summary>
    /// Evaluates each segment i at the corresponding point <paramref name="queryX"/>[i] in one vectorized pass.
    /// </summary>
    internal Tensor<T> EvaluateAtIntervalPoints(Tensor<T> queryX)
    {
        var engine = AiDotNetEngine.Current;
        int n = _x.Length - 1;
        Tensor<T> xLeft = engine.TensorSlice(_x.AsTensor(), new[] { 0 }, new[] { n });
        Tensor<T> aSeg = engine.TensorSlice(_a.AsTensor(), new[] { 0 }, new[] { n });
        Tensor<T> bSeg = _b.AsTensor();
        Tensor<T> cSeg = engine.TensorSlice(_c.AsTensor(), new[] { 0 }, new[] { n });
        Tensor<T> dSeg = _d.AsTensor();

        Tensor<T> dx = engine.TensorSubtract(queryX, xLeft);
        Tensor<T> dx2 = engine.TensorMultiply(dx, dx);
        Tensor<T> dx3 = engine.TensorMultiply(dx2, dx);

        return engine.TensorAdd(
            engine.TensorAdd(
                engine.TensorAdd(aSeg, engine.TensorMultiply(bSeg, dx)),
                engine.TensorMultiply(cSeg, dx2)),
            engine.TensorMultiply(dSeg, dx3));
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
