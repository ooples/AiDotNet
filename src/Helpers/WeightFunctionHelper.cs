using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Helpers;

/// <summary>
/// Provides methods for calculating weights used in robust regression techniques.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <b>For Beginners:</b> In standard regression, all data points are treated equally. However, in real-world data,
/// some points may be outliers (unusual values that don't follow the general pattern). Robust regression
/// techniques handle these outliers by assigning different "weights" to different data points.
/// 
/// Think of weights like importance scores:
/// - Normal data points get high weights (close to 1), meaning they have full influence on the model
/// - Outliers get low weights (close to 0), reducing their influence on the model
/// 
/// This helper class calculates these weights using different mathematical formulas (Huber, Bisquare, Andrews)
/// that determine how aggressively to downweight outliers.
/// </remarks>
public static class WeightFunctionHelper<T>
{
    private static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    private static bool IsCpuEngine() => AiDotNetEngine.Current.GetType() == typeof(CpuEngine);

    /// <summary>
    /// Calculates weights for data points based on their residuals using the specified weight function.
    /// </summary>
    /// <param name="residuals">The vector of residuals (differences between predicted and actual values).</param>
    /// <param name="weightFunction">The weight function to use (Huber, Bisquare, or Andrews).</param>
    /// <param name="tuningConstant">A parameter that controls how aggressively to downweight outliers.</param>
    /// <returns>A vector of weights for each data point.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method takes the errors in your model's predictions (residuals) and calculates
    /// how much each data point should influence your model.
    /// 
    /// The residual for a data point is the difference between what your model predicted and the actual value.
    /// Large residuals often indicate outliers.
    /// 
    /// The weight function determines the mathematical formula used to convert residuals to weights:
    /// - Huber: Moderately reduces the influence of outliers
    /// - Bisquare: More aggressively reduces the influence of outliers
    /// - Andrews: Similar to Bisquare but uses a different mathematical approach
    /// 
    /// The tuning constant controls the threshold for what's considered an outlier - smaller values
    /// will treat more points as outliers.
    /// </remarks>
    public static Vector<T> CalculateWeights(Vector<T> residuals, WeightFunction weightFunction, double tuningConstant)
    {
        return weightFunction switch
        {
            WeightFunction.Huber => CalculateHuberWeights(residuals, tuningConstant),
            WeightFunction.Bisquare => CalculateBisquareWeights(residuals, tuningConstant),
            WeightFunction.Andrews => CalculateAndrewsWeights(residuals, tuningConstant),
            _ => throw new ArgumentException("Unsupported weight function"),
        };
    }

    /// <summary>
    /// Calculates weights using Huber's method.
    /// </summary>
    /// <param name="residuals">The vector of residuals.</param>
    /// <param name="tuningConstant">The tuning constant that controls the threshold for outliers.</param>
    /// <returns>A vector of weights for each data point.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Huber weights work like this:
    /// - If a residual is small (less than the tuning constant), the data point gets a weight of 1 (full influence)
    /// - If a residual is large, the weight decreases proportionally to 1/|residual|
    /// 
    /// This is a moderate approach that reduces the influence of outliers without removing them completely.
    /// </remarks>
    private static Vector<T> CalculateHuberWeights(Vector<T> residuals, double tuningConstant)
    {
        if (IsCpuEngine() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = residuals.Length;
            var result = new Vector<T>(n);
            if (n == 0)
            {
                return result;
            }

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(residuals.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double a = Math.Abs(Unsafe.Add(ref src, i));
                    Unsafe.Add(ref dst, i) = a <= tuningConstant ? 1.0 : tuningConstant / a;
                }
            }
            else
            {
                float kF = (float)tuningConstant;
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(residuals.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    float a = Math.Abs(Unsafe.Add(ref src, i));
                    Unsafe.Add(ref dst, i) = a <= kF ? 1.0f : kF / a;
                }
            }

            return result;
        }

        T k = _numOps.FromDouble(tuningConstant);
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        var absRes = engine.TensorAbs(Tensor<T>.FromVector(residuals));
        var kFull = Filled(absRes._shape, k);

        // 1 inside the threshold, k/|r| outside (NaN residuals fall outside, as with the scalar test).
        var inside = engine.TensorLessEqual(absRes, kFull);
        return engine.TensorWhere(inside, Filled(absRes._shape, _numOps.One), engine.TensorDivide(kFull, absRes))
            .ToVector();
    }

    /// <summary>
    /// Calculates weights using Tukey's bisquare (biweight) method.
    /// </summary>
    /// <param name="residuals">The vector of residuals.</param>
    /// <param name="tuningConstant">The tuning constant that controls the threshold for outliers.</param>
    /// <returns>A vector of weights for each data point.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Bisquare weights are more aggressive than Huber weights:
    /// - If a residual is small (less than the tuning constant), the weight is calculated using a formula
    ///   that gradually decreases as the residual gets larger
    /// - If a residual is large (greater than the tuning constant), the data point gets a weight of 0
    ///   (no influence at all)
    /// 
    /// This approach completely removes the influence of extreme outliers, making it more robust but
    /// potentially discarding useful information if the tuning constant is too small.
    /// </remarks>
    private static Vector<T> CalculateBisquareWeights(Vector<T> residuals, double tuningConstant)
    {
        if (IsCpuEngine() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = residuals.Length;
            var result = new Vector<T>(n);
            if (n == 0)
            {
                return result;
            }

            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(residuals.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double rVal = Unsafe.Add(ref src, i);
                    if (Math.Abs(rVal) <= tuningConstant)
                    {
                        double uVal = rVal / tuningConstant;
                        double wVal = 1.0 - uVal * uVal;
                        Unsafe.Add(ref dst, i) = wVal * wVal;
                    }
                    else
                    {
                        Unsafe.Add(ref dst, i) = 0.0;
                    }
                }
            }
            else
            {
                float kF = (float)tuningConstant;
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(residuals.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    float rVal = Unsafe.Add(ref src, i);
                    if (Math.Abs(rVal) <= kF)
                    {
                        float uVal = rVal / kF;
                        float wVal = 1.0f - uVal * uVal;
                        Unsafe.Add(ref dst, i) = wVal * wVal;
                    }
                    else
                    {
                        Unsafe.Add(ref dst, i) = 0.0f;
                    }
                }
            }

            return result;
        }

        T k = _numOps.FromDouble(tuningConstant);
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        var r = Tensor<T>.FromVector(residuals);
        var absRes = engine.TensorAbs(r);

        // (1 - u^2)^2 with u = r/k inside the threshold, 0 outside.
        var u = engine.TensorDivideScalar(r, k);
        var w = engine.TensorSubtract(Filled(r._shape, _numOps.One), engine.TensorMultiply(u, u));
        var inside = engine.TensorLessEqual(absRes, Filled(r._shape, k));
        return engine.TensorWhere(inside, engine.TensorMultiply(w, w), new Tensor<T>(r._shape)).ToVector();
    }

    /// <summary>
    /// Calculates weights using Andrews' sine wave method.
    /// </summary>
    /// <param name="residuals">The vector of residuals.</param>
    /// <param name="tuningConstant">The tuning constant that controls the threshold for outliers.</param>
    /// <returns>A vector of weights for each data point.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Andrews weights use a sine function to determine weights:
    /// - If a residual is small (less than p times the tuning constant), the weight is calculated using
    ///   a sine function that gradually decreases as the residual gets larger
    /// - If a residual is large, the data point gets a weight of 0 (no influence at all)
    /// 
    /// This approach is similar to bisquare but uses a different mathematical function (sine wave)
    /// to determine the transition from full influence to no influence.
    /// </remarks>
    private static Vector<T> CalculateAndrewsWeights(Vector<T> residuals, double tuningConstant)
    {
        if (IsCpuEngine() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = residuals.Length;
            var result = new Vector<T>(n);
            if (n == 0)
            {
                return result;
            }

            if (typeof(T) == typeof(double))
            {
                double limit = tuningConstant * Math.PI;
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(residuals.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    double rVal = Unsafe.Add(ref src, i);
                    if (Math.Abs(rVal) <= limit)
                    {
                        double uVal = rVal / tuningConstant;
                        // sin(u)/u -> 1 as u -> 0: a zero residual keeps its full weight.
                        Unsafe.Add(ref dst, i) = uVal == 0 ? 1.0 : Math.Sin(uVal) / uVal;
                    }
                    else
                    {
                        Unsafe.Add(ref dst, i) = 0.0;
                    }
                }
            }
            else
            {
                float kF = (float)tuningConstant;
                float limit = kF * (float)Math.PI;
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(residuals.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    float rVal = Unsafe.Add(ref src, i);
                    if (Math.Abs(rVal) <= limit)
                    {
                        float uVal = rVal / kF;
                        // sin(u)/u -> 1 as u -> 0: a zero residual keeps its full weight.
                        Unsafe.Add(ref dst, i) = uVal == 0 ? 1.0f : (float)Math.Sin(uVal) / uVal;
                    }
                    else
                    {
                        Unsafe.Add(ref dst, i) = 0.0f;
                    }
                }
            }

            return result;
        }

        T k = _numOps.FromDouble(tuningConstant);
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        var r = Tensor<T>.FromVector(residuals);
        var absRes = engine.TensorAbs(r);

        // sin(u)/u with u = r/k inside |r| <= k*pi, 0 outside; its limit 1 where u is zero. Zero divisors are
        // replaced by one before dividing, so no NaN is produced and then selected away.
        var u = engine.TensorDivideScalar(r, k);
        var ones = Filled(r._shape, _numOps.One);
        var isZero = engine.TensorEquals(u, _numOps.Zero);
        var ratio = engine.TensorDivide(engine.TensorSin(u), engine.TensorWhere(isZero, ones, u));
        var sinc = engine.TensorWhere(isZero, ones, ratio);
        var inside = engine.TensorLessEqual(absRes, Filled(r._shape, _numOps.Multiply(k, MathHelper.Pi<T>())));
        return engine.TensorWhere(inside, sinc, new Tensor<T>(r._shape))
            .ToVector();
    }

    /// <summary>A tensor of the given shape with every element equal to <paramref name="value"/>.</summary>
    private static Tensor<T> Filled(int[] shape, T value)
        => Tensor<T>.CreateDefault(shape, value);
}
