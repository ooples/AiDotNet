using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Helpers;

/// <summary>
/// Evaluates the first-order linear recurrence <c>s_t = drive_t + decay * s_(t-1)</c> with whole-tensor engine ops.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// The recurrence is the product of the drive with a lower-triangular Toeplitz matrix of decay powers. Evaluating it
/// in blocks keeps that matrix small and the powers bounded: each block is one matrix product plus the decayed carry
/// of the previous block's last value.
/// </remarks>
internal static class LinearRecurrence<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>Block length of the blocked evaluation.</summary>
    private const int Block = 256;

    /// <summary>
    /// <c>s_t = drive_t + decay * s_(t-1)</c> for <c>t = 0..n-1</c> with <c>s_(-1) = initial</c>, over a 1-D drive.
    /// </summary>
    internal static Tensor<T> Solve(Tensor<T> drive, T decay, T initial)
    {
        var engine = AiDotNetEngine.Current;
        int n = drive.Length;
        if (n == 0)
        {
            return drive;
        }

        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && drive is not SparseTensor<T> && drive.IsContiguous && !drive.HasPendingGpuData)
        {
            if (typeof(T) == typeof(double))
            {
                var result = new Tensor<T>(new[] { n });
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(drive.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                double d = Unsafe.As<T, double>(ref decay);
                double s = Unsafe.As<T, double>(ref initial);
                for (int t = 0; t < n; t++)
                {
                    s = Unsafe.Add(ref src, t) + d * s;
                    Unsafe.Add(ref dst, t) = s;
                }

                return result;
            }

            if (typeof(T) == typeof(float))
            {
                var result = new Tensor<T>(new[] { n });
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(drive.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                // The running state stays in double and is rounded only when written: rounding it each step
                // would drop every small drive term once the state is large (1f + 1e8f == 1e8f).
                double d = Unsafe.As<T, float>(ref decay);
                double s = Unsafe.As<T, float>(ref initial);
                for (int t = 0; t < n; t++)
                {
                    s = Unsafe.Add(ref src, t) + d * s;
                    Unsafe.Add(ref dst, t) = (float)s;
                }

                return result;
            }
        }

        int block = Math.Min(Block, Math.Max(1, n));

        // q = (1, decay, decay^2, ...); toeplitz[i, j] = q[i - j] for i >= j; carry[i] = decay^(i + 1).
        var decays = new Tensor<T>(new[] { block });
        engine.TensorFill(decays, decay);
        var carryPowers = engine.TensorCumProd(decays, 0);
        var powers = engine.TensorConcatenate(new[]
        {
            new Tensor<T>(new[] { NumOps.One }, new[] { 1 }),
            engine.TensorSlice(carryPowers, new[] { 0 }, new[] { block - 1 })
        }, 0);
        var lag = Enumerable.Range(0, block * block).Select(k => Math.Max(0, (k / block) - (k % block))).ToArray();
        var toeplitz = engine.TensorTril(engine.Reshape(
            engine.TensorTake(powers, new Tensor<int>(lag, new[] { block * block })), new[] { block, block }));

        var carry = new Tensor<T>(new[] { initial }, new[] { 1 });
        var pieces = new List<Tensor<T>>();
        for (int start = 0; start < n; start += block)
        {
            int len = Math.Min(block, n - start);
            var segment = engine.Reshape(engine.TensorSlice(drive, new[] { start }, new[] { len }), new[] { len, 1 });
            var operatorBlock = len == block ? toeplitz : engine.TensorSlice(toeplitz, new[] { 0, 0 }, new[] { len, len });
            var homogeneous = engine.TensorMultiply(
                engine.TensorSlice(carryPowers, new[] { 0 }, new[] { len }),
                engine.TensorBroadcastTo(carry, new[] { len }));
            var piece = engine.TensorAdd(
                engine.Reshape(engine.TensorMatMul(operatorBlock, segment), new[] { len }), homogeneous);
            pieces.Add(piece);
            carry = engine.TensorSlice(piece, new[] { len - 1 }, new[] { 1 });
        }

        return pieces.Count == 1 ? pieces[0] : engine.TensorConcatenate(pieces.ToArray(), 0);
    }

    /// <summary>
    /// Discounted returns-to-go <c>G_t = r_t + gamma * G_(t+1)</c> with <c>G_n = 0</c>: the recurrence run backwards.
    /// </summary>
    internal static Tensor<T> DiscountedReturns(Tensor<T> rewards, T gamma)
    {
        var engine = AiDotNetEngine.Current;
        int n = rewards.Length;
        if (n == 0)
        {
            return rewards;
        }

        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && rewards is not SparseTensor<T> && rewards.IsContiguous && !rewards.HasPendingGpuData)
        {
            if (typeof(T) == typeof(double))
            {
                var result = new Tensor<T>(new[] { n });
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rewards.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                double g = Unsafe.As<T, double>(ref gamma);
                double running = 0.0;
                for (int t = n - 1; t >= 0; t--)
                {
                    running = Unsafe.Add(ref src, t) + g * running;
                    Unsafe.Add(ref dst, t) = running;
                }

                return result;
            }

            if (typeof(T) == typeof(float))
            {
                var result = new Tensor<T>(new[] { n });
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rewards.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                // Accumulated in double, rounded only when written (see Solve).
                double g = Unsafe.As<T, float>(ref gamma);
                double running = 0.0;
                for (int t = n - 1; t >= 0; t--)
                {
                    running = Unsafe.Add(ref src, t) + g * running;
                    Unsafe.Add(ref dst, t) = (float)running;
                }

                return result;
            }
        }

        var reversed = engine.TensorFlip(rewards, new[] { 0 });
        return engine.TensorFlip(Solve(reversed, gamma, NumOps.Zero), new[] { 0 });
    }
}
