using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.AutoML.NAS
{
    internal static class NasSamplingHelper
    {
        // Gumbel(0, 1) noise is -log(-log(u)) with u ~ U(0, 1) (Gumbel 1954; Jang et al. 2017, Eq. 1). u is only
        // kept off the endpoints 0 and 1 where the transform is infinite; master clipped u to [0.005, 0.995],
        // which truncated the noise to [-1.67, 5.30] and biased the categorical sample toward the argmax.
        private const double GumbelMinU = 1e-10;
        private const double GumbelRangeU = 1.0 - 2e-10;

        private static bool CanUseDirectCpu<T>()
            => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
                && !GraphMode.IsActive
                && GradientTape<T>.Current is null;

        private static bool CanUseDirectCpuReal<T>()
            => CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

        private static bool IsDense<T>(Tensor<T> tensor)
            => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

        // Scales a logit by 1 / temperature. For a subnormal temperature the reciprocal overflows to infinity and
        // 0 * inf is NaN, so the logit is divided instead (0 / temperature stays 0, as on the engine path).
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static double ScaleByTemperature(double x, double temp, double invTemp, bool divide)
            => divide ? x / temp : x * invTemp;

        private static void SoftmaxRowDouble(ref double sRef, ref double dRef, int len, double temp)
        {
            double invTemp = 1.0 / temp;
            bool divide = double.IsInfinity(invTemp);
            double max = ScaleByTemperature(Unsafe.Add(ref sRef, 0), temp, invTemp, divide);
            for (int i = 1; i < len; i++)
            {
                double v = ScaleByTemperature(Unsafe.Add(ref sRef, i), temp, invTemp, divide);
                if (v > max) max = v;
            }

            double sum = 0.0;
            for (int i = 0; i < len; i++)
            {
                double e = Math.Exp(ScaleByTemperature(Unsafe.Add(ref sRef, i), temp, invTemp, divide) - max);
                Unsafe.Add(ref dRef, i) = e;
                sum += e;
            }

            double invSum = 1.0 / sum;
            for (int i = 0; i < len; i++)
            {
                Unsafe.Add(ref dRef, i) *= invSum;
            }
        }

        private static void SoftmaxRowFloat(ref float sRef, ref float dRef, int len, double temp)
        {
            double invTemp = 1.0 / temp;
            bool divide = double.IsInfinity(invTemp);
            double max = ScaleByTemperature(Unsafe.Add(ref sRef, 0), temp, invTemp, divide);
            for (int i = 1; i < len; i++)
            {
                double v = ScaleByTemperature(Unsafe.Add(ref sRef, i), temp, invTemp, divide);
                if (v > max) max = v;
            }

            double sum = 0.0;
            for (int i = 0; i < len; i++)
            {
                float e = (float)Math.Exp(ScaleByTemperature(Unsafe.Add(ref sRef, i), temp, invTemp, divide) - max);
                Unsafe.Add(ref dRef, i) = e;
                sum += e;
            }

            float invSum = (float)(1.0 / sum);
            for (int i = 0; i < len; i++)
            {
                Unsafe.Add(ref dRef, i) *= invSum;
            }
        }

        internal static Vector<T> Softmax<T>(Vector<T> logits, INumericOperations<T> ops)
        {
            if (logits.Length == 0)
            {
                return new Vector<T>(0);
            }

            // Max-shifted softmax: the shift makes the denominator >= 1, so master's 1e-12 floor never applied.
            return AiDotNetEngine.Current.Softmax(logits);
        }

        internal static Vector<T> SoftmaxWithTemperature<T>(Vector<T> logits, T temperature, INumericOperations<T> ops)
        {
            if (logits.Length == 0)
            {
                return new Vector<T>(0);
            }

            var engine = AiDotNetEngine.Current;
            return engine.Softmax(engine.Divide(logits, temperature));
        }

        internal static Matrix<T> SoftmaxRowsWithTemperature<T>(Matrix<T> logits, T temperature, INumericOperations<T> ops)
        {
            if (logits.Rows == 0 || logits.Columns == 0)
            {
                return new Matrix<T>(logits.Rows, logits.Columns);
            }

            if (CanUseDirectCpuReal<T>())
            {
                double temp = typeof(T) == typeof(double) ? Unsafe.As<T, double>(ref temperature) : Unsafe.As<T, float>(ref temperature);
                int rows = logits.Rows;
                int cols = logits.Columns;
                var result = new Matrix<T>(rows, cols);
                if (typeof(T) == typeof(double))
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        SoftmaxRowDouble(ref Unsafe.Add(ref sRef, off), ref Unsafe.Add(ref dRef, off), cols, temp);
                    }
                }
                else
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        SoftmaxRowFloat(ref Unsafe.Add(ref sRef, off), ref Unsafe.Add(ref dRef, off), cols, temp);
                    }
                }

                return result;
            }

            var engine = AiDotNetEngine.Current;
            return engine.TensorSoftmax(engine.TensorDivideScalar(Tensor<T>.FromMatrix(logits), temperature), 1).ToMatrix();
        }

        internal static Matrix<T> SoftmaxRows<T>(Matrix<T> logits, INumericOperations<T> ops)
        {
            if (logits.Rows == 0 || logits.Columns == 0)
            {
                return new Matrix<T>(logits.Rows, logits.Columns);
            }

            if (CanUseDirectCpuReal<T>())
            {
                int rows = logits.Rows;
                int cols = logits.Columns;
                var result = new Matrix<T>(rows, cols);
                if (typeof(T) == typeof(double))
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        SoftmaxRowDouble(ref Unsafe.Add(ref sRef, off), ref Unsafe.Add(ref dRef, off), cols, 1.0);
                    }
                }
                else
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        SoftmaxRowFloat(ref Unsafe.Add(ref sRef, off), ref Unsafe.Add(ref dRef, off), cols, 1.0);
                    }
                }

                return result;
            }

            return AiDotNetEngine.Current.TensorSoftmax(Tensor<T>.FromMatrix(logits), 1).ToMatrix();
        }

        private static int[] ArgMaxRowsSpan<T>(ReadOnlySpan<T> span, int rows, int cols, out T[] rowMax)
        {
            var indices = new int[rows];
            rowMax = new T[rows];
            if (rows == 0 || cols == 0)
            {
                return indices;
            }

            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                ref double mRef = ref Unsafe.As<T, double>(ref rowMax[0]);
                for (int r = 0; r < rows; r++)
                {
                    int off = r * cols;
                    int bestIdx = 0;
                    double bestVal = Unsafe.Add(ref sRef, off);
                    for (int c = 1; c < cols; c++)
                    {
                        double v = Unsafe.Add(ref sRef, off + c);
                        if (v > bestVal)
                        {
                            bestVal = v;
                            bestIdx = c;
                        }
                    }

                    indices[r] = bestIdx;
                    Unsafe.Add(ref mRef, r) = bestVal;
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                ref float mRef = ref Unsafe.As<T, float>(ref rowMax[0]);
                for (int r = 0; r < rows; r++)
                {
                    int off = r * cols;
                    int bestIdx = 0;
                    float bestVal = Unsafe.Add(ref sRef, off);
                    for (int c = 1; c < cols; c++)
                    {
                        float v = Unsafe.Add(ref sRef, off + c);
                        if (v > bestVal)
                        {
                            bestVal = v;
                            bestIdx = c;
                        }
                    }

                    indices[r] = bestIdx;
                    Unsafe.Add(ref mRef, r) = bestVal;
                }
            }

            return indices;
        }

        /// <summary>
        /// Argmax of every row of a [rows, cols] tensor, ties going to the lowest column like a strict
        /// greater-than scan. The tie-break is explicit (the maxima are ranked by reversed column index) so it
        /// does not depend on a backend's argmax tie order.
        /// </summary>
        internal static int[] ArgMaxRows<T>(Tensor<T> values, out T[] rowMax)
        {
            if (CanUseDirectCpuReal<T>() && IsDense(values) && values.Shape.Length == 2 && values.Shape[1] > 0)
            {
                return ArgMaxRowsSpan(values.AsSpan(), values.Shape[0], values.Shape[1], out rowMax);
            }

            var engine = AiDotNetEngine.Current;
            int rows = values.Shape[0];
            int cols = values.Shape[1];
            var shape = new[] { rows, cols };
            var max = engine.ReduceMax(values, new[] { 1 }, true);
            var isMax = engine.TensorEquals(values, engine.TensorBroadcastTo(max, shape));
            var columnIndex = engine.TensorArange<T>(0, cols, 1);
            var reversedRank = engine.TensorAddScalar(engine.TensorNegate(columnIndex),
                MathHelper.GetNumericOperations<T>().FromDouble(cols));
            var key = engine.TensorMultiply(isMax, engine.TensorBroadcastTo(reversedRank.Reshape(new[] { 1, cols }), shape));
            rowMax = max.ToArray();
            return engine.TensorArgMax(key, 1).ToArray();
        }

        /// <summary>
        /// First-index row argmax of a matrix as a [rows] index tensor (see <see cref="ArgMaxRows{T}(Tensor{T}, out T[])"/>).
        /// </summary>
        internal static Tensor<int> ArgMaxRowsTensor<T>(Matrix<T> values)
        {
            if (CanUseDirectCpuReal<T>() && values.Columns > 0)
            {
                int rows = values.Rows;
                int cols = values.Columns;
                var result = new Tensor<int>(new[] { rows });
                if (rows == 0) return result;
                var dst = result.AsWritableSpan();
                if (typeof(T) == typeof(double))
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        int bestIdx = 0;
                        double bestVal = Unsafe.Add(ref sRef, off);
                        for (int c = 1; c < cols; c++)
                        {
                            double v = Unsafe.Add(ref sRef, off + c);
                            if (v > bestVal) { bestVal = v; bestIdx = c; }
                        }

                        dst[r] = bestIdx;
                    }
                }
                else
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        int bestIdx = 0;
                        float bestVal = Unsafe.Add(ref sRef, off);
                        for (int c = 1; c < cols; c++)
                        {
                            float v = Unsafe.Add(ref sRef, off + c);
                            if (v > bestVal) { bestVal = v; bestIdx = c; }
                        }

                        dst[r] = bestIdx;
                    }
                }

                return result;
            }

            int[] indices = ArgMaxRows(Tensor<T>.FromMatrix(values), out _);
            return Tensor<int>.FromVector(Vector<int>.FromArray(indices));
        }

        internal static int[] ArgMaxRows<T>(Matrix<T> values, out T[] rowMax)
        {
            if (CanUseDirectCpuReal<T>() && values.Columns > 0)
            {
                return ArgMaxRowsSpan(values.AsSpan(), values.Rows, values.Columns, out rowMax);
            }

            return ArgMaxRows(Tensor<T>.FromMatrix(values), out rowMax);
        }

        internal static int ArgMax<T>(Vector<T> values)
        {
            if (CanUseDirectCpuReal<T>() && values.Length > 0)
            {
                int n = values.Length;
                int bestIdx = 0;
                if (typeof(T) == typeof(double))
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    double bestVal = Unsafe.Add(ref sRef, 0);
                    for (int i = 1; i < n; i++)
                    {
                        double v = Unsafe.Add(ref sRef, i);
                        if (v > bestVal) { bestVal = v; bestIdx = i; }
                    }
                }
                else
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    float bestVal = Unsafe.Add(ref sRef, 0);
                    for (int i = 1; i < n; i++)
                    {
                        float v = Unsafe.Add(ref sRef, i);
                        if (v > bestVal) { bestVal = v; bestIdx = i; }
                    }
                }

                return bestIdx;
            }

            return ArgMaxRows(values.AsTensor().Reshape(new[] { 1, values.Length }), out _)[0];
        }

        private static void GumbelSoftmaxRowDouble(ref double sRef, ref double dRef, int len, double temp, Random random, bool hard)
        {
            // Same arithmetic as the engine fallback: (logit + gumbel) / temperature, then softmax. Dividing (rather
            // than multiplying by 1 / temperature) keeps a subnormal temperature from producing 0 * inf = NaN.
            double max = double.NegativeInfinity;
            for (int i = 0; i < len; i++)
            {
                double u = random.NextDouble() * GumbelRangeU + GumbelMinU;
                double z = (Unsafe.Add(ref sRef, i) + (-Math.Log(-Math.Log(u)))) / temp;
                Unsafe.Add(ref dRef, i) = z;
                if (i == 0 || z > max) max = z;
            }

            double sum = 0.0;
            for (int i = 0; i < len; i++)
            {
                double e = Math.Exp(Unsafe.Add(ref dRef, i) - max);
                Unsafe.Add(ref dRef, i) = e;
                sum += e;
            }

            double invSum = 1.0 / sum;
            for (int i = 0; i < len; i++) Unsafe.Add(ref dRef, i) *= invSum;

            if (hard)
            {
                // Hard samples are the first argmax of the probabilities, as on the fallback, so ties introduced by
                // rounding the perturbed logits or the softmax resolve to the same index on both paths.
                int maxIdx = 0;
                double maxVal = Unsafe.Add(ref dRef, 0);
                for (int i = 1; i < len; i++)
                {
                    double p = Unsafe.Add(ref dRef, i);
                    if (p > maxVal) { maxVal = p; maxIdx = i; }
                }

                for (int i = 0; i < len; i++) Unsafe.Add(ref dRef, i) = 0.0;
                Unsafe.Add(ref dRef, maxIdx) = 1.0;
            }
        }

        private static void GumbelSoftmaxRowFloat(ref float sRef, ref float dRef, int len, float temp, Random random, bool hard)
        {
            // The perturbation and scaling are float operations, matching the fallback's ops.Add and ops.Divide.
            double max = double.NegativeInfinity;
            for (int i = 0; i < len; i++)
            {
                double u = random.NextDouble() * GumbelRangeU + GumbelMinU;
                float z = (Unsafe.Add(ref sRef, i) + (float)(-Math.Log(-Math.Log(u)))) / temp;
                Unsafe.Add(ref dRef, i) = z;
                if (i == 0 || z > max) max = z;
            }

            double sum = 0.0;
            for (int i = 0; i < len; i++)
            {
                float e = (float)Math.Exp(Unsafe.Add(ref dRef, i) - max);
                Unsafe.Add(ref dRef, i) = e;
                sum += e;
            }

            float invSum = (float)(1.0 / sum);
            for (int i = 0; i < len; i++) Unsafe.Add(ref dRef, i) *= invSum;

            if (hard)
            {
                int maxIdx = 0;
                float maxVal = Unsafe.Add(ref dRef, 0);
                for (int i = 1; i < len; i++)
                {
                    float p = Unsafe.Add(ref dRef, i);
                    if (p > maxVal) { maxVal = p; maxIdx = i; }
                }

                for (int i = 0; i < len; i++) Unsafe.Add(ref dRef, i) = 0.0f;
                Unsafe.Add(ref dRef, maxIdx) = 1.0f;
            }
        }

        internal static Vector<T> GumbelSoftmax<T>(Vector<T> logits, T temperature, INumericOperations<T> ops, Random random, bool hard = false)
        {
            if (logits.Length == 0)
            {
                return new Vector<T>(0);
            }

            if (CanUseDirectCpuReal<T>())
            {
                double temp = typeof(T) == typeof(double) ? Unsafe.As<T, double>(ref temperature) : Unsafe.As<T, float>(ref temperature);
                var result = new Vector<T>(logits.Length);
                if (typeof(T) == typeof(double))
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    GumbelSoftmaxRowDouble(ref sRef, ref dRef, logits.Length, temp, random, hard);
                }
                else
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    GumbelSoftmaxRowFloat(ref sRef, ref dRef, logits.Length, (float)temp, random, hard);
                }

                return result;
            }

            var gumbelLogits = new Vector<T>(logits.Length);
            for (int i = 0; i < logits.Length; i++)
            {
                double u = random.NextDouble() * GumbelRangeU + GumbelMinU;
                T gumbel = ops.FromDouble(-Math.Log(-Math.Log(u)));
                gumbelLogits[i] = ops.Divide(ops.Add(logits[i], gumbel), temperature);
            }

            var probabilities = Softmax(gumbelLogits, ops);

            if (!hard)
            {
                return probabilities;
            }

            int maxIdx = 0;
            T maxVal = probabilities[0];
            for (int i = 1; i < probabilities.Length; i++)
            {
                if (ops.GreaterThan(probabilities[i], maxVal))
                {
                    maxVal = probabilities[i];
                    maxIdx = i;
                }
            }

            var oneHot = new Vector<T>(probabilities.Length);
            for (int i = 0; i < oneHot.Length; i++)
            {
                oneHot[i] = i == maxIdx ? ops.One : ops.Zero;
            }

            return oneHot;
        }

        internal static Matrix<T> GumbelSoftmaxRows<T>(Matrix<T> logits, T temperature, INumericOperations<T> ops, Random random, bool hard = false)
        {
            var result = new Matrix<T>(logits.Rows, logits.Columns);

            if (logits.Rows == 0 || logits.Columns == 0)
            {
                return result;
            }

            if (CanUseDirectCpuReal<T>())
            {
                double temp = typeof(T) == typeof(double) ? Unsafe.As<T, double>(ref temperature) : Unsafe.As<T, float>(ref temperature);
                int rows = logits.Rows;
                int cols = logits.Columns;
                if (typeof(T) == typeof(double))
                {
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        GumbelSoftmaxRowDouble(ref Unsafe.Add(ref sRef, off), ref Unsafe.Add(ref dRef, off), cols, temp, random, hard);
                    }
                }
                else
                {
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(logits.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        GumbelSoftmaxRowFloat(ref Unsafe.Add(ref sRef, off), ref Unsafe.Add(ref dRef, off), cols, (float)temp, random, hard);
                    }
                }

                return result;
            }

            for (int row = 0; row < logits.Rows; row++)
            {
                // Rows are drawn in order so the caller's Random stream matches the per-row scalar sampler.
                result.SetRow(row, GumbelSoftmax(logits.GetRow(row), temperature, ops, random, hard));
            }

            return result;
        }
    }
}
