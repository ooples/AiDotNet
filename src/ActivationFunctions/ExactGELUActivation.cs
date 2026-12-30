using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ActivationFunctions;

/// <summary>
/// The exact Gaussian Error Linear Unit, GELU(x) = x·Φ(x) = 0.5·x·erfc(−x/√2) (Hendrycks and Gimpel 2016).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <see cref="GELUActivation{T}"/> computes the tanh approximation, which differs from the exact function by up to
/// about 5e-4. Use this class when a model must reproduce a checkpoint trained with the exact form, as released BERT
/// checkpoints are (Hugging Face's <c>hidden_act = "gelu"</c>, PyTorch's <c>nn.GELU()</c> default).
/// </para>
/// <para><b>For Beginners:</b> GELU lets a value through in proportion to how likely a standard normal variable is to
/// be smaller than it: large positive values pass almost unchanged, large negative values become almost zero.
/// </para>
/// </remarks>
[BatchElementwiseActivation]
public class ExactGELUActivation<T> : ActivationFunctionBase<T>
{
    /// <summary>Creates the Gaussian error linear unit that evaluates the standard normal cumulative distribution.</summary>
    public ExactGELUActivation()
    {
    }

    private static readonly double InverseSqrt2 = 1.0 / Math.Sqrt(2.0);
    private static readonly double InverseSqrt2Pi = 1.0 / Math.Sqrt(2.0 * Math.PI);
    private static readonly double InverseSqrtPi = 1.0 / Math.Sqrt(Math.PI);

    /// <inheritdoc/>
    protected override bool SupportsScalarOperations() => true;

    /// <summary>Computes 0.5·x·erfc(−x/√2) for one value.</summary>
    /// <param name="input">The value.</param>
    /// <returns>GELU of the value.</returns>
    public override T Activate(T input) => Activate(Scalar(input)).Data.Span[0];

    /// <summary>Computes the derivative Φ(x) + x·φ(x) for one value.</summary>
    /// <param name="input">The value.</param>
    /// <returns>The derivative at the value.</returns>
    public override T Derivative(T input) => Derivative(Scalar(input)).Data.Span[0];

    internal static bool TryActivateCpu(Tensor<T> input, IEngine engine, out Tensor<T> result)
    {
        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && input.IsContiguous && input.Length > 0)
        {
            if (typeof(T) == typeof(double))
            {
                result = ActivateDouble(input);
                return true;
            }
            if (typeof(T) == typeof(float))
            {
                result = ActivateFloat(input);
                return true;
            }
        }

        result = null!;
        return false;
    }

    /// <summary>Computes 0.5·x·erfc(−x/√2) elementwise, through engine operations the gradient tape records.</summary>
    /// <param name="input">The values.</param>
    /// <returns>GELU of each value.</returns>
    public override Tensor<T> Activate(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        if (GetType() == typeof(ExactGELUActivation<T>) && TryActivateCpu(input, Engine, out var fast))
        {
            return fast;
        }

        return ActivationHelper.ExactGelu(input, Engine);
    }

    /// <summary>Computes the derivative Φ(x) + x·φ(x) elementwise, with Φ(x) = 0.5·erfc(−x/√2) and
    /// φ(x) = exp(−x²/2)/√(2π).</summary>
    /// <param name="input">The values.</param>
    /// <returns>The derivative at each value.</returns>
    public override Tensor<T> Derivative(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Length == 0)
            return new Tensor<T>(input._shape);

        if (GetType() == typeof(ExactGELUActivation<T>) && Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && input.IsContiguous)
        {
            if (typeof(T) == typeof(double))
            {
                return DerivativeDouble(input);
            }
            if (typeof(T) == typeof(float))
            {
                return DerivativeFloat(input);
            }
        }

        var engine = Engine;
        var cdf = engine.TensorMultiplyScalar(
            engine.TensorErfc(engine.TensorMultiplyScalar(input, NumOps.FromDouble(-InverseSqrt2))), NumOps.FromDouble(0.5));
        var pdf = engine.TensorMultiplyScalar(
            engine.TensorExp(engine.TensorMultiplyScalar(engine.TensorMultiply(input, input), NumOps.FromDouble(-0.5))),
            NumOps.FromDouble(InverseSqrt2Pi));
        return engine.TensorAdd(cdf, engine.TensorMultiply(input, pdf));
    }

    // A value takes about 50 ns, which a transformer's hidden layer is worth spreading over the cores for. The blocks change
    // no value.
    private static void InBlocks(int length, Action<int, int> run)
    {
        const int Block = 4096;
        if (length <= Block)
        {
            run(0, length);
            return;
        }
        CpuParallelSettings.ParallelForOrSerial(0, (length + Block - 1) / Block, 64L * length,
            b => run(b * Block, Math.Min(length, (b + 1) * Block)));
    }

    // The normal distribution and its density at every 128th from -6 to 6, in pairs.
    private const int NodesPerUnit = 128, LastNode = 6 * NodesPerUnit;
    private static readonly double[] Nodes = Enumerable.Range(-LastNode, (2 * LastNode) + 1).SelectMany(k =>
    {
        double erfc = ErfcExact(-(double)k / NodesPerUnit * InverseSqrt2, out double exp);
        return new[] { 0.5 * erfc, exp * InverseSqrt2Pi };
    }).ToArray();

    // Φ(x) and φ(x) for single precision: the Taylor polynomial from the nearest node, at most 1/256 away. What it leaves out
    // is below 2e-8 of the value, a fraction of a float's last digit, in a tenth of the time of the exact series.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Normal(double x, out double pdf)
    {
        if (!(Math.Abs(x) < 6.0))
        {
            double erfc = ErfcExact(-x * InverseSqrt2, out double exp);
            pdf = exp * InverseSqrt2Pi;
            return 0.5 * erfc;
        }
        int k = (int)Math.Floor((x * NodesPerUnit) + 0.5);
        double cdf = Nodes[2 * (k + LastNode)], density = Nodes[(2 * (k + LastNode)) + 1];
        double a = (double)k / NodesPerUnit, h = x - a, a2 = a * a;
        pdf = density * (1.0 - (h * (a - (h * (((a2 - 1.0) / 2.0) - (h * a * (a2 - 3.0) / 6.0))))));
        return cdf + (density * h * (1.0 - (h * ((a / 2.0) - (h * (((a2 - 1.0) / 6.0) - (h * a * (a2 - 3.0) / 24.0)))))));
    }

#if NET8_0_OR_GREATER
    // Four values at a time with the arithmetic of Normal, so the results are the same to the bit. It moves
    // i to the first value it leaves to the caller: a short rest, or a group with a value outside the table.
    private static void ActivateFours(ref float src, ref float dst, ref int i, int end)
    {
        if (!Avx.IsSupported) return;
        ref double nodes = ref MemoryMarshal.GetArrayDataReference(Nodes);
        var one = Vector256.Create(1.0);
        var two = Vector256.Create(2.0);
        var three = Vector256.Create(3.0);
        var six = Vector256.Create(6.0);
        var twentyFour = Vector256.Create(24.0);
        var perUnit = Vector256.Create((double)NodesPerUnit);
        var half = Vector256.Create(0.5);
        for (; i <= end - 4; i += 4)
        {
            var x = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref src, (nuint)i));
            if (!Vector256.LessThanAll(Vector256.Abs(x), six)) return;
            var node = Avx.Floor((x * perUnit) + half);
            var index = Avx.ConvertToVector128Int32WithTruncation(node);
            // Two pairs side by side, then the first and the second numbers of the four pairs.
            var even = Vector256.Create(Pair(ref nodes, index.GetElement(0)), Pair(ref nodes, index.GetElement(2)));
            var odd = Vector256.Create(Pair(ref nodes, index.GetElement(1)), Pair(ref nodes, index.GetElement(3)));
            var cdf = Avx.UnpackLow(even, odd);
            var density = Avx.UnpackHigh(even, odd);
            var a = node / perUnit;
            var h = x - a;
            var a2 = a * a;
            var phi = cdf + (density * h * (one - (h * ((a / two) - (h * (((a2 - one) / six) - (h * a * (a2 - three) / twentyFour)))))));
            Avx.ConvertToVector128Single(x * phi).StoreUnsafe(ref dst, (nuint)i);
        }

        static Vector128<double> Pair(ref double nodes, int k) => Vector128.LoadUnsafe(ref nodes, (nuint)(2 * (k + LastNode)));
    }
#endif

    private static Tensor<T> ActivateDouble(Tensor<T> input)
    {
        var output = TensorAllocator.Rent<T>(input._shape);
        InBlocks(input.Length, (start, end) =>
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(output.AsWritableSpan()));
            for (int i = start; i < end; i++)
            {
                double x = Unsafe.Add(ref src, i);
                double z = -x * InverseSqrt2;
                Unsafe.Add(ref dst, i) = 0.5 * x * ErfcExact(z, out _);
            }
        });

        return output;
    }

    private static Tensor<T> ActivateFloat(Tensor<T> input)
    {
        var output = TensorAllocator.Rent<T>(input._shape);
        InBlocks(input.Length, (start, end) =>
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(output.AsWritableSpan()));
            for (int i = start; i < end; i++)
            {
#if NET8_0_OR_GREATER
                ActivateFours(ref src, ref dst, ref i, end);
                if (i >= end) break;
#endif
                double x = Unsafe.Add(ref src, i);
                Unsafe.Add(ref dst, i) = (float)(x * Normal(x, out _));
            }
        });

        return output;
    }

    private static Tensor<T> DerivativeDouble(Tensor<T> input)
    {
        var output = TensorAllocator.Rent<T>(input._shape);
        InBlocks(input.Length, (start, end) =>
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(output.AsWritableSpan()));
            for (int i = start; i < end; i++)
            {
                double x = Unsafe.Add(ref src, i);
                double z = -x * InverseSqrt2;
                double erfc = ErfcExact(z, out double expNegZ2);
                Unsafe.Add(ref dst, i) = 0.5 * erfc + x * (expNegZ2 * InverseSqrt2Pi);
            }
        });

        return output;
    }

    private static Tensor<T> DerivativeFloat(Tensor<T> input)
    {
        var output = TensorAllocator.Rent<T>(input._shape);
        InBlocks(input.Length, (start, end) =>
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(output.AsWritableSpan()));
            for (int i = start; i < end; i++)
            {
                double x = Unsafe.Add(ref src, i);
                double cdf = Normal(x, out double pdf);
                Unsafe.Add(ref dst, i) = (float)(cdf + (x * pdf));
            }
        });

        return output;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ErfcExact(double z, out double expNegZ2)
    {
        if (double.IsNaN(z))
        {
            expNegZ2 = double.NaN;
            return double.NaN;
        }

        double az = Math.Abs(z);
        if (az >= 27.0)
        {
            expNegZ2 = 0.0;
            return z >= 0.0 ? 0.0 : 2.0;
        }

        double z2 = az * az;
        expNegZ2 = Math.Exp(-z2);

        if (az < 3.5)
        {
            // Non-alternating Kummer series: erf(az) = (2/sqrt(pi)) * exp(-az^2) * az * sum (2*az^2)^k / (2k+1)!!
            double twoZ2 = 2.0 * z2;
            double term = 1.0;
            double sum = 1.0;
            // Terms peak near k = az^2 and then shrink geometrically, so the relative test always ends the loop;
            // a fixed term cap would stop short of it near az = 3.5.
            for (int k = 1; ; k++)
            {
                term *= twoZ2 / (2 * k + 1);
                sum += term;
                if (term <= sum * 1e-16)
                {
                    break;
                }
            }
            double erf = (2.0 * InverseSqrtPi) * expNegZ2 * az * sum;
            return z >= 0.0 ? 1.0 - erf : 1.0 + erf;
        }

        // Laplace continued fraction for erfc(az), az >= 3.5
        double cf = az;
        for (int k = 24; k >= 1; k--)
        {
            cf = az + (0.5 * k) / cf;
        }
        double erfcPos = (expNegZ2 * InverseSqrtPi) / cf;
        return z >= 0.0 ? erfcPos : 2.0 - erfcPos;
    }

    private static Tensor<T> Scalar(T value) => new(new[] { 1 }, new Vector<T>(new[] { value }));
}
