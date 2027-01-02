using System.Runtime.CompilerServices;

namespace AiDotNet.Interpolation;

/// <summary>
/// Implements monotone cubic interpolation for one-dimensional data points.
/// </summary>
/// <remarks>
/// Monotone cubic interpolation creates a smooth curve through data points while preserving
/// the monotonicity of the data (meaning if your data is increasing, the interpolation will also
/// be increasing, and similarly for decreasing data).
/// 
/// <b>For Beginners:</b> Monotone cubic interpolation is like drawing a smooth curve through points
/// on a graph, but with a special property: if your original data is always going up (or always going down)
/// between certain points, the curve will also always go up (or down) between those points. This avoids
/// unwanted "wiggles" or oscillations that can happen with other smooth interpolation methods.
/// It's particularly useful when you know your data should never "change direction" between points.
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public partial class MonotoneCubicInterpolation<T> : IInterpolation<T>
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
    /// The slopes at each data point, calculated to ensure monotonicity.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> The slope at each point tells us the direction and steepness of the curve
    /// at that exact point. These slopes are carefully calculated to make sure our curve remains
    /// smooth but doesn't create unwanted oscillations.
    /// </remarks>
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Vector<T> _m;

    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Creates a new instance of the monotone cubic interpolation algorithm.
    /// </summary>
    /// <remarks>
    /// This constructor initializes the interpolator with your data points and calculates
    /// the necessary slopes to ensure monotonicity.
    /// 
    /// <b>For Beginners:</b> When you create a monotone cubic interpolator, you provide the x-coordinates
    /// and corresponding y-values of your known data points. The interpolator then calculates
    /// special values (slopes) at each point to ensure the resulting curve is both smooth and
    /// preserves the "always increasing" or "always decreasing" property of your original data.
    /// </remarks>
    /// <param name="x">The x-coordinates of the known data points.</param>
    /// <param name="y">The y-values of the known data points.</param>
    /// <exception cref="ArgumentException">Thrown when input vectors have different lengths or fewer than 2 points.</exception>
    public MonotoneCubicInterpolation(Vector<T> x, Vector<T> y)
    {
        if (x.Length != y.Length)
        {
            throw new ArgumentException("Input vectors must have the same length.");
        }

        if (x.Length < 2)
        {
            throw new ArgumentException("Monotone cubic interpolation requires at least 2 points.");
        }

        _x = x;
        _y = y;
        _numOps = MathHelper.GetNumericOperations<T>();
        _m = new Vector<T>(x.Length);

        CalculateSlopes();
    }

    /// <summary>
    /// Interpolates the y-value at a given x-coordinate using monotone cubic interpolation.
    /// </summary>
    /// <remarks>
    /// This method calculates the y-value at any x-coordinate using cubic Hermite splines
    /// with slopes that ensure monotonicity.
    /// 
    /// <b>For Beginners:</b> Once you've set up the interpolator with your known points, this method
    /// lets you ask "What would the y-value be at this specific x-coordinate?" It finds the two
    /// known points that are closest to your target x-coordinate (one on each side), and then
    /// creates a smooth curve between them that respects the overall shape of your data.
    /// 
    /// The formula used is based on cubic Hermite polynomials, which are mathematical functions
    /// that create smooth transitions between points while respecting the slopes at those points.
    /// </remarks>
    /// <param name="x">The x-coordinate at which to interpolate.</param>
    /// <returns>The interpolated y-value at the specified x-coordinate.</returns>
    public T Interpolate(T x)
    {
        int i = FindInterval(x);

        T h = _numOps.Subtract(_x[i + 1], _x[i]);
        T t = _numOps.Divide(_numOps.Subtract(x, _x[i]), h);

        T t2 = _numOps.Multiply(t, t);
        T t3 = _numOps.Multiply(t2, t);

        // Hermite basis functions (correct formulas):
        // h00(t) = 2t³ - 3t² + 1
        // h10(t) = t³ - 2t² + t
        // h01(t) = -2t³ + 3t²
        // h11(t) = t³ - t²
        T h00 = _numOps.Add(_numOps.Add(_numOps.Multiply(_numOps.FromDouble(2), t3), _numOps.Multiply(_numOps.FromDouble(-3), t2)), _numOps.One);
        T h10 = _numOps.Add(_numOps.Add(t3, _numOps.Multiply(_numOps.FromDouble(-2), t2)), t);
        T h01 = _numOps.Add(_numOps.Multiply(_numOps.FromDouble(-2), t3), _numOps.Multiply(_numOps.FromDouble(3), t2));
        T h11 = _numOps.Add(t3, _numOps.Multiply(_numOps.FromDouble(-1), t2));

        return _numOps.Add(
            _numOps.Add(
                _numOps.Multiply(h00, _y[i]),
                _numOps.Multiply(h10, _numOps.Multiply(h, _m[i]))
            ),
            _numOps.Add(
                _numOps.Multiply(h01, _y[i + 1]),
                _numOps.Multiply(h11, _numOps.Multiply(h, _m[i + 1]))
            )
        );
    }

    /// <summary>
    /// Calculates the slopes at each data point to ensure monotonicity.
    /// </summary>
    /// <remarks>
    /// This method computes the slopes at each data point using a technique that ensures
    /// the resulting interpolation preserves monotonicity.
    /// 
    /// <b>For Beginners:</b> This method does the important work of figuring out how steep the curve
    /// should be at each of your known points. It first calculates the simple slope between each
    /// pair of adjacent points (rise divided by run). Then, for points in the middle, it adjusts
    /// these slopes to ensure the resulting curve doesn't create unwanted wiggles or oscillations.
    /// 
    /// The algorithm specifically ensures that if your data is always increasing (or decreasing)
    /// between certain points, the interpolated curve will also always increase (or decrease)
    /// between those points.
    /// </remarks>
    private void CalculateSlopes()
    {
        int n = _x.Length;
        if (n < 2)
        {
            return;
        }

        var engine = AiDotNetEngine.Current;
        Tensor<T> xs = _x.AsTensor();
        Tensor<T> ys = _y.AsTensor();

        // Calculate secant slopes: delta[k] = (y[k+1] - y[k]) / (x[k+1] - x[k])
        Tensor<T> dx = engine.TensorSubtract(
            engine.TensorSlice(xs, new[] { 1 }, new[] { n - 1 }),
            engine.TensorSlice(xs, new[] { 0 }, new[] { n - 1 }));
        Tensor<T> dy = engine.TensorSubtract(
            engine.TensorSlice(ys, new[] { 1 }, new[] { n - 1 }),
            engine.TensorSlice(ys, new[] { 0 }, new[] { n - 1 }));
        Tensor<T> delta = engine.TensorDivide(dy, dx);

        // Step 1: Initialize slopes using central differences or one-sided differences
        Tensor<T> mInit;
        if (n == 2)
        {
            mInit = engine.TensorConcatenate(new[] { delta, delta }, 0);
        }
        else
        {
            Tensor<T> dLeft = engine.TensorSlice(delta, new[] { 0 }, new[] { n - 2 });
            Tensor<T> dRight = engine.TensorSlice(delta, new[] { 1 }, new[] { n - 2 });
            Tensor<T> product = engine.TensorMultiply(dLeft, dRight);
            Tensor<T> sameSign = engine.TensorGreaterThan(product, _numOps.Zero);
            Tensor<T> mean = engine.TensorDivideScalar(engine.TensorAdd(dLeft, dRight), _numOps.FromDouble(2));
            Tensor<T> interior = engine.TensorWhere(sameSign, mean, engine.TensorZerosLike(mean));
            mInit = engine.TensorConcatenate(new[]
            {
                engine.TensorSlice(delta, new[] { 0 }, new[] { 1 }),
                interior,
                engine.TensorSlice(delta, new[] { n - 2 }, new[] { 1 })
            }, 0);
        }

        var mSrc = mInit.AsSpan();
        var mDst = _m.AsWritableSpan();
        if (mSrc.Length == mDst.Length)
        {
            mSrc.CopyTo(mDst);
        }

        // Step 2: Apply Fritsch-Carlson monotonicity constraint sequentially over intervals
        if (typeof(T) == typeof(double))
        {
            var mVec = _m;
            var deltaSpan = Unsafe.As<Tensor<T>, Tensor<double>>(ref delta).AsSpan();
            var mSpan = Unsafe.As<Vector<T>, Vector<double>>(ref mVec).AsWritableSpan();
            ApplyFritschCarlsonDoubleSpan(deltaSpan, mSpan);
        }
        else if (typeof(T) == typeof(float))
        {
            var mVec = _m;
            var deltaSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref delta).AsSpan();
            var mSpan = Unsafe.As<Vector<T>, Vector<float>>(ref mVec).AsWritableSpan();
            ApplyFritschCarlsonFloatSpan(deltaSpan, mSpan);
        }
        else
        {
            double[] deltaDoubles = ConversionsHelper.ToDoubles(delta.AsSpan());
            double[] mDoubles = ConversionsHelper.ToDoubles(_m.AsSpan());
            ApplyFritschCarlsonDoubleSpan(deltaDoubles, mDoubles);
            ConversionsHelper.FromDoubles(mDoubles, _m.AsWritableSpan());
        }
    }

    private static void ApplyFritschCarlsonDoubleSpan(ReadOnlySpan<double> delta, Span<double> m)
    {
        for (int i = 0; i < delta.Length; i++)
        {
            double d = delta[i];
            if (d == 0.0)
            {
                m[i] = 0.0;
                m[i + 1] = 0.0;
                continue;
            }

            double alpha = m[i] / d;
            double beta = m[i + 1] / d;
            double sum = alpha * alpha + beta * beta;

            if (sum > 9.0)
            {
                double tau = 3.0 / Math.Sqrt(sum);
                m[i] = tau * alpha * d;
                m[i + 1] = tau * beta * d;
            }
        }
    }

    private static void ApplyFritschCarlsonFloatSpan(ReadOnlySpan<float> delta, Span<float> m)
    {
        for (int i = 0; i < delta.Length; i++)
        {
            float d = delta[i];
            if (d == 0.0f)
            {
                m[i] = 0.0f;
                m[i + 1] = 0.0f;
                continue;
            }

            float alpha = m[i] / d;
            float beta = m[i + 1] / d;
            float sum = alpha * alpha + beta * beta;

            if (sum > 9.0f)
            {
                float tau = 3.0f / (float)Math.Sqrt(sum);
                m[i] = tau * alpha * d;
                m[i + 1] = tau * beta * d;
            }
        }
    }

    /// <summary>
    /// Evaluates each segment i at the corresponding point <paramref name="queryX"/>[i] in one vectorized pass.
    /// </summary>
    internal Tensor<T> EvaluateAtIntervalPoints(Tensor<T> queryX)
    {
        var engine = AiDotNetEngine.Current;
        int segCount = _x.Length - 1;
        Tensor<T> xs = _x.AsTensor();
        Tensor<T> ys = _y.AsTensor();
        Tensor<T> ms = _m.AsTensor();

        Tensor<T> x0 = engine.TensorSlice(xs, new[] { 0 }, new[] { segCount });
        Tensor<T> x1 = engine.TensorSlice(xs, new[] { 1 }, new[] { segCount });
        Tensor<T> y0 = engine.TensorSlice(ys, new[] { 0 }, new[] { segCount });
        Tensor<T> y1 = engine.TensorSlice(ys, new[] { 1 }, new[] { segCount });
        Tensor<T> m0 = engine.TensorSlice(ms, new[] { 0 }, new[] { segCount });
        Tensor<T> m1 = engine.TensorSlice(ms, new[] { 1 }, new[] { segCount });

        Tensor<T> h = engine.TensorSubtract(x1, x0);
        Tensor<T> t = engine.TensorDivide(engine.TensorSubtract(queryX, x0), h);
        Tensor<T> t2 = engine.TensorMultiply(t, t);
        Tensor<T> t3 = engine.TensorMultiply(t2, t);

        T two = _numOps.FromDouble(2);
        T negTwo = _numOps.FromDouble(-2);
        T three = _numOps.FromDouble(3);
        T negThree = _numOps.FromDouble(-3);

        // h00 = 2t^3 - 3t^2 + 1
        Tensor<T> h00 = engine.TensorAddScalar(
            engine.TensorAdd(engine.TensorMultiplyScalar(t3, two), engine.TensorMultiplyScalar(t2, negThree)),
            _numOps.One);
        // h10 = t^3 - 2t^2 + t
        Tensor<T> h10 = engine.TensorAdd(
            engine.TensorAdd(t3, engine.TensorMultiplyScalar(t2, negTwo)),
            t);
        // h01 = -2t^3 + 3t^2
        Tensor<T> h01 = engine.TensorAdd(
            engine.TensorMultiplyScalar(t3, negTwo),
            engine.TensorMultiplyScalar(t2, three));
        // h11 = t^3 - t^2
        Tensor<T> h11 = engine.TensorSubtract(t3, t2);

        return engine.TensorAdd(
            engine.TensorAdd(
                engine.TensorMultiply(h00, y0),
                engine.TensorMultiply(h10, engine.TensorMultiply(h, m0))),
            engine.TensorAdd(
                engine.TensorMultiply(h01, y1),
                engine.TensorMultiply(h11, engine.TensorMultiply(h, m1))));
    }

    /// <summary>
    /// Finds the interval in the x-coordinates array that contains the given x-value.
    /// </summary>
    /// <remarks>
    /// This method uses binary search to efficiently find which pair of known points
    /// the target x-coordinate falls between.
    /// 
    /// <b>For Beginners:</b> Before we can interpolate, we need to know which two known points
    /// to draw a curve between. This method efficiently finds the right pair of points by
    /// using a technique called "binary search" (like when you search for a word in a dictionary
    /// by repeatedly dividing the book in half). It returns the index of the known point
    /// that comes just before your target x-coordinate.
    /// 
    /// If your target x is smaller than all known x-coordinates, it returns 0.
    /// If your target x is larger than all known x-coordinates, it returns the index of the second-to-last point.
    /// </remarks>
    /// <param name="x">The x-coordinate to find the interval for.</param>
    /// <returns>The index of the lower bound of the interval containing x.</returns>
    private int FindInterval(T x)
    {
        if (_numOps.LessThanOrEquals(x, _x[0]))
            return 0;
        if (_numOps.GreaterThanOrEquals(x, _x[_x.Length - 1]))
            return _x.Length - 2;

        return InterpolationSearch.LastKnotAtOrBelow(_x, x, 0, _x.Length - 2);
    }
}
