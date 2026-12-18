using System;
using System.Buffers;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Preprocessing.FeatureSelection.Helpers;

/// <summary>
/// Whole-array engine helpers shared by the population-based feature selectors (swarm and evolutionary
/// metaheuristics, multi-objective searches, annealing): target correlations, batched subset fitness, row updates
/// and random draws that consume the caller's <see cref="Random"/> in the same order as a scalar loop.
/// </summary>
internal static class PopulationSearchOps
{
    private static bool CanUseDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool CanUseDirectCpuReal<T>()
        => CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// |Pearson r| of every column of <paramref name="data"/> with <paramref name="target"/>. A column whose sum of
    /// squared deviations is at most 1e-10 (the smallest normal value in Half), or a target whose sum is, gets
    /// <paramref name="undefined"/>. r is formed from deviations divided by their column's largest magnitude:
    /// r does not depend on the scale, and in Half the raw sums pass 65504 once n * deviation^2 does.
    /// </summary>
    public static Tensor<T> AbsTargetCorrelations<T>(Matrix<T> data, Vector<T> target, T undefined)
    {
        if (CanUseDirectCpuReal<T>() && data.Rows > 0 && data.Columns > 0 && target.Length == data.Rows)
        {
            return AbsTargetCorrelationsDirect(data, target, undefined);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = data.Rows;
        var x = Tensor<T>.FromMatrix(data);
        var y = engine.Reshape(Tensor<T>.FromVector(target), new[] { n, 1 });
        // Half and BFloat16 evaluate in float and cast once: in Half, raw deviation sums overflow 65504 past 256,
        // scaled sums of 1s stop growing at 2048, and sqrt(n) * sqrt(n) loses the 3rd decimal place (e.g. n = 300).
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return AbsTargetCorrelationsCore(x.Cast<float>(), y.Cast<float>(), (float)ops.ToDouble(undefined)).Cast<T>();

        return AbsTargetCorrelationsCore(x, y, undefined);
    }

    private static Tensor<T> AbsTargetCorrelationsDirect<T>(Matrix<T> data, Vector<T> target, T undefined)
    {
        int n = data.Rows;
        int p = data.Columns;
        var result = new T[p];

        if (typeof(T) == typeof(double))
        {
            ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(target.AsSpan()));
            ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsSpan()));
            double undef = Unsafe.As<T, double>(ref undefined);

            // Values are divided by a power of two near their largest magnitude before summing (exact, so finite
            // data gives the same result as summing raw values unless a raw sum would overflow), and the variance
            // cutoff is applied to the deviation rescaled to the original units.
            double yLargest = 0.0;
            for (int i = 0; i < n; i++)
            {
                double ay = Math.Abs(Unsafe.Add(ref yRef, i));
                if (ay > yLargest) yLargest = ay;
            }

            double yScale = PowerOfTwoScale(yLargest);
            double yMean = 0.0;
            for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref yRef, i) / yScale;
            yMean /= n;

            double syy = 0.0;
            double yMax = 0.0;
            for (int i = 0; i < n; i++)
            {
                double dy = Unsafe.Add(ref yRef, i) / yScale - yMean;
                double dyRaw = dy * yScale;
                syy += dyRaw * dyRaw;
                double ay = Math.Abs(dy);
                if (ay > yMax) yMax = ay;
            }

            if (!(syy > 1e-10) || !(yMax > 0.0))
            {
                for (int j = 0; j < p; j++) Unsafe.Add(ref rRef, j) = undef;
                return new Tensor<T>(result, new[] { p });
            }

            double[] ysBuf = ArrayPool<double>.Shared.Rent(n);
            double[] xMeans = ArrayPool<double>.Shared.Rent(p);
            double[] sxxBuf = ArrayPool<double>.Shared.Rent(p);
            double[] xMaxBuf = ArrayPool<double>.Shared.Rent(p);
            double[] sxyBuf = ArrayPool<double>.Shared.Rent(p);
            double[] sxxScaledBuf = ArrayPool<double>.Shared.Rent(p);
            double[] xScaleBuf = ArrayPool<double>.Shared.Rent(p);
            try
            {
                double syyScaled = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double ys = (Unsafe.Add(ref yRef, i) / yScale - yMean) / yMax;
                    ysBuf[i] = ys;
                    syyScaled += ys * ys;
                }

                double sqrtSyy = Math.Sqrt(syyScaled);
                Array.Clear(xScaleBuf, 0, p);
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double ax = Math.Abs(Unsafe.Add(ref xRef, rowOff + j));
                        if (ax > xScaleBuf[j]) xScaleBuf[j] = ax;
                    }
                }

                for (int j = 0; j < p; j++) xScaleBuf[j] = PowerOfTwoScale(xScaleBuf[j]);

                Array.Clear(xMeans, 0, p);
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        xMeans[j] += Unsafe.Add(ref xRef, rowOff + j) / xScaleBuf[j];
                    }
                }

                for (int j = 0; j < p; j++) xMeans[j] /= n;

                Array.Clear(sxxBuf, 0, p);
                Array.Clear(xMaxBuf, 0, p);
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        double dx = Unsafe.Add(ref xRef, rowOff + j) / xScaleBuf[j] - xMeans[j];
                        double dxRaw = dx * xScaleBuf[j];
                        sxxBuf[j] += dxRaw * dxRaw;
                        double ax = Math.Abs(dx);
                        if (ax > xMaxBuf[j]) xMaxBuf[j] = ax;
                    }
                }

                Array.Clear(sxyBuf, 0, p);
                Array.Clear(sxxScaledBuf, 0, p);
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    double ys = ysBuf[i];
                    for (int j = 0; j < p; j++)
                    {
                        double xm = xMaxBuf[j];
                        if (xm > 0.0 && sxxBuf[j] > 1e-10)
                        {
                            double xs = (Unsafe.Add(ref xRef, rowOff + j) / xScaleBuf[j] - xMeans[j]) / xm;
                            sxyBuf[j] += xs * ys;
                            sxxScaledBuf[j] += xs * xs;
                        }
                    }
                }

                for (int j = 0; j < p; j++)
                {
                    if (sxxBuf[j] > 1e-10 && xMaxBuf[j] > 0.0)
                    {
                        double denom = Math.Sqrt(sxxScaledBuf[j]) * sqrtSyy;
                        Unsafe.Add(ref rRef, j) = Math.Abs(sxyBuf[j] / denom);
                    }
                    else
                    {
                        Unsafe.Add(ref rRef, j) = undef;
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(ysBuf);
                ArrayPool<double>.Shared.Return(xMeans);
                ArrayPool<double>.Shared.Return(sxxBuf);
                ArrayPool<double>.Shared.Return(xMaxBuf);
                ArrayPool<double>.Shared.Return(sxyBuf);
                ArrayPool<double>.Shared.Return(sxxScaledBuf);
                ArrayPool<double>.Shared.Return(xScaleBuf);
            }
        }
        else
        {
            ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
            ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(target.AsSpan()));
            ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsSpan()));
            float undef = Unsafe.As<T, float>(ref undefined);
            const float tiny = 1e-10f;

            // Values are divided by a power of two near their largest magnitude before summing (exact, so finite
            // data gives the same result as summing raw values unless a raw sum would overflow), and the variance
            // cutoff is applied to the deviation rescaled to the original units.
            float yLargest = 0f;
            for (int i = 0; i < n; i++)
            {
                float ay = Math.Abs(Unsafe.Add(ref yRef, i));
                if (ay > yLargest) yLargest = ay;
            }

            float yScale = (float)PowerOfTwoScale(yLargest);
            float yMean = 0f;
            for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref yRef, i) / yScale;
            yMean /= n;

            float syy = 0f;
            float yMax = 0f;
            for (int i = 0; i < n; i++)
            {
                float dy = Unsafe.Add(ref yRef, i) / yScale - yMean;
                float dyRaw = dy * yScale;
                syy += dyRaw * dyRaw;
                float ay = Math.Abs(dy);
                if (ay > yMax) yMax = ay;
            }

            if (!(syy > tiny) || !(yMax > 0f))
            {
                for (int j = 0; j < p; j++) Unsafe.Add(ref rRef, j) = undef;
                return new Tensor<T>(result, new[] { p });
            }

            float[] ysBuf = ArrayPool<float>.Shared.Rent(n);
            float[] xMeans = ArrayPool<float>.Shared.Rent(p);
            float[] sxxBuf = ArrayPool<float>.Shared.Rent(p);
            float[] xMaxBuf = ArrayPool<float>.Shared.Rent(p);
            float[] sxyBuf = ArrayPool<float>.Shared.Rent(p);
            float[] sxxScaledBuf = ArrayPool<float>.Shared.Rent(p);
            float[] xScaleBuf = ArrayPool<float>.Shared.Rent(p);
            try
            {
                float syyScaled = 0f;
                for (int i = 0; i < n; i++)
                {
                    float ys = (Unsafe.Add(ref yRef, i) / yScale - yMean) / yMax;
                    ysBuf[i] = ys;
                    syyScaled += ys * ys;
                }

                float sqrtSyy = (float)Math.Sqrt(syyScaled);
                Array.Clear(xScaleBuf, 0, p);
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        float ax = Math.Abs(Unsafe.Add(ref xRef, rowOff + j));
                        if (ax > xScaleBuf[j]) xScaleBuf[j] = ax;
                    }
                }

                for (int j = 0; j < p; j++) xScaleBuf[j] = (float)PowerOfTwoScale(xScaleBuf[j]);

                Array.Clear(xMeans, 0, p);
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        xMeans[j] += Unsafe.Add(ref xRef, rowOff + j) / xScaleBuf[j];
                    }
                }

                for (int j = 0; j < p; j++) xMeans[j] /= n;

                Array.Clear(sxxBuf, 0, p);
                Array.Clear(xMaxBuf, 0, p);
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    for (int j = 0; j < p; j++)
                    {
                        float dx = Unsafe.Add(ref xRef, rowOff + j) / xScaleBuf[j] - xMeans[j];
                        float dxRaw = dx * xScaleBuf[j];
                        sxxBuf[j] += dxRaw * dxRaw;
                        float ax = Math.Abs(dx);
                        if (ax > xMaxBuf[j]) xMaxBuf[j] = ax;
                    }
                }

                Array.Clear(sxyBuf, 0, p);
                Array.Clear(sxxScaledBuf, 0, p);
                for (int i = 0; i < n; i++)
                {
                    int rowOff = i * p;
                    float ys = ysBuf[i];
                    for (int j = 0; j < p; j++)
                    {
                        float xm = xMaxBuf[j];
                        if (xm > 0f && sxxBuf[j] > tiny)
                        {
                            float xs = (Unsafe.Add(ref xRef, rowOff + j) / xScaleBuf[j] - xMeans[j]) / xm;
                            sxyBuf[j] += xs * ys;
                            sxxScaledBuf[j] += xs * xs;
                        }
                    }
                }

                for (int j = 0; j < p; j++)
                {
                    if (sxxBuf[j] > tiny && xMaxBuf[j] > 0f)
                    {
                        float denom = (float)Math.Sqrt(sxxScaledBuf[j]) * sqrtSyy;
                        Unsafe.Add(ref rRef, j) = Math.Abs(sxyBuf[j] / denom);
                    }
                    else
                    {
                        Unsafe.Add(ref rRef, j) = undef;
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(ysBuf);
                ArrayPool<float>.Shared.Return(xMeans);
                ArrayPool<float>.Shared.Return(sxxBuf);
                ArrayPool<float>.Shared.Return(xMaxBuf);
                ArrayPool<float>.Shared.Return(sxyBuf);
                ArrayPool<float>.Shared.Return(sxxScaledBuf);
                ArrayPool<float>.Shared.Return(xScaleBuf);
            }
        }

        return new Tensor<T>(result, new[] { p });
    }

    /// <summary>
    /// The power of two at or below <paramref name="largest"/> (1 for zero, NaN or infinity). Dividing by it is exact,
    /// and it keeps values below 2 in magnitude so a column sum cannot overflow before its mean is formed.
    /// </summary>
    private static double PowerOfTwoScale(double largest)
    {
        if (!(largest > 0.0) || double.IsInfinity(largest)) return 1.0;

        // Math.Log rounds either way: near double.MaxValue it returns exactly 1024, whose power of two is infinite
        // (and halving infinity never terminates), so clamp the exponent to the largest finite one and correct
        // the rounding in both directions.
        double scale = Math.Pow(2.0, Math.Min(1023.0, Math.Floor(Math.Log(largest, 2.0))));
        while (scale > largest) scale *= 0.5;
        while (scale * 2.0 <= largest) scale *= 2.0;
        return scale;
    }

    private static Tensor<T> AbsTargetCorrelationsCore<T>(Tensor<T> x, Tensor<T> y, T undefined)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = x.Shape[0];
        int p = x.Shape[1];
        var xc = engine.TensorSubtract(x, engine.ReduceMean(x, new[] { 0 }, true));
        var yc = engine.TensorSubtract(y, engine.ReduceMean(y, new[] { 0 }, true));
        var sxx = engine.ReduceSum(engine.TensorSquare(xc), new[] { 0 }, false);
        var syy = engine.TensorBroadcastTo(engine.ReduceSum(engine.TensorSquare(yc), new[] { 0 }, false), new[] { p });
        T tiny = PreprocessingTensorOps.Tolerance<T>(1e-10);
        var defined = engine.TensorMultiply(engine.TensorGreaterThan(sxx, tiny), engine.TensorGreaterThan(syy, tiny));
        var xs = DivideByLargestMagnitude(xc);
        var ys = DivideByLargestMagnitude(yc);
        var sxyScaled = engine.ReduceSum(engine.TensorMultiply(xs, engine.TensorBroadcastTo(ys, new[] { n, p })), new[] { 0 }, false);
        var sxxScaled = engine.ReduceSum(engine.TensorSquare(xs), new[] { 0 }, false);
        var syyScaled = engine.TensorBroadcastTo(engine.ReduceSum(engine.TensorSquare(ys), new[] { 0 }, false), new[] { p });
        var safe = engine.TensorWhere(
            defined,
            engine.TensorMultiply(engine.TensorSqrt(sxxScaled), engine.TensorSqrt(syyScaled)),
            PreprocessingTensorOps.Filled(new[] { p }, ops.One));
        return engine.TensorWhere(
            defined, engine.TensorAbs(engine.TensorDivide(sxyScaled, safe)), PreprocessingTensorOps.Filled(new[] { p }, undefined));
    }

    /// <summary>Every column of x [n, p] divided by its largest |x|; an all-zero column stays zero.</summary>
    private static Tensor<T> DivideByLargestMagnitude<T>(Tensor<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var largest = engine.ReduceMax(engine.TensorAbs(x), new[] { 0 }, true);
        var scale = engine.TensorWhere(
            engine.TensorGreaterThan(largest, ops.Zero), largest, PreprocessingTensorOps.Filled(largest.Shape.ToArray(), ops.One));
        return engine.TensorDivide(x, engine.TensorBroadcastTo(scale, x.Shape.ToArray()));
    }

    /// <summary>
    /// Fitness of every row of a 0/1 selection mask [m, p]: the mean score of the selected features minus
    /// <paramref name="penalty"/> times |count - <paramref name="targetCount"/>|, or <paramref name="emptyValue"/>
    /// for a row that selects nothing. Returns [m].
    /// </summary>
    public static Tensor<T> SubsetFitness<T>(Tensor<T> mask, Tensor<T> scores, double targetCount, T penalty, T emptyValue)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(mask) && IsDense(scores) && mask.Rank == 2 && scores.Length == mask.Shape[1])
        {
            int mRows = mask.Shape[0];
            int pCols = mask.Shape[1];
            var outArr = new T[mRows];
            if (typeof(T) == typeof(double))
            {
                ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                double pen = Unsafe.As<T, double>(ref penalty);
                double empty = Unsafe.As<T, double>(ref emptyValue);
                for (int i = 0; i < mRows; i++)
                {
                    int rowOff = i * pCols;
                    double totalSum = 0.0;
                    int cnt = 0;
                    for (int j = 0; j < pCols; j++)
                    {
                        double mv = Unsafe.Add(ref mRef, rowOff + j);
                        totalSum += mv * Unsafe.Add(ref sRef, j);
                        cnt += (int)mv;
                    }

                    Unsafe.Add(ref oRef, i) = cnt > 0
                        ? (totalSum / cnt) - Math.Abs(cnt - targetCount) * pen
                        : empty;
                }
            }
            else
            {
                ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                float pen = Unsafe.As<T, float>(ref penalty);
                float empty = Unsafe.As<T, float>(ref emptyValue);
                float tgt = (float)targetCount;
                for (int i = 0; i < mRows; i++)
                {
                    int rowOff = i * pCols;
                    float totalSum = 0f;
                    int cnt = 0;
                    for (int j = 0; j < pCols; j++)
                    {
                        float mv = Unsafe.Add(ref mRef, rowOff + j);
                        totalSum += mv * Unsafe.Add(ref sRef, j);
                        cnt += (int)mv;
                    }

                    Unsafe.Add(ref oRef, i) = cnt > 0
                        ? (totalSum / cnt) - Math.Abs(cnt - tgt) * pen
                        : empty;
                }
            }

            return new Tensor<T>(outArr, new[] { mRows });
        }

        var ops = MathHelper.GetNumericOperations<T>();
        // Half and BFloat16 evaluate in float: a count of 65536 is infinite in Half, and |count - target| * 0 then
        // gives NaN even with no penalty. Only the finished fitness is cast back.
        if (PreprocessingTensorOps.IsNarrowFloat<T>())
            return SubsetFitness(
                mask.Cast<float>(), scores.Cast<float>(), targetCount,
                (float)ops.ToDouble(penalty), (float)ops.ToDouble(emptyValue)).Cast<T>();

        var engine = AiDotNetEngine.Current;
        int m = mask.Shape[0];
        int p = mask.Shape[1];
        var total = engine.Reshape(engine.TensorMatMul(mask, engine.Reshape(scores, new[] { p, 1 })), new[] { m });
        // counted in int: a 0/1 sum in T stops counting at 2048 for Half
        var count = engine.ReduceSum(mask.Cast<int>(), new[] { 1 }, false).Cast<T>();
        var any = engine.TensorGreaterThan(count, ops.Zero);
        var safeCount = engine.TensorWhere(any, count, PreprocessingTensorOps.Filled(new[] { m }, ops.One));
        var deviation = engine.TensorAbs(engine.TensorAddScalar(count, ops.FromDouble(-targetCount)));
        var fitness = engine.TensorSubtract(engine.TensorDivide(total, safeCount), engine.TensorMultiplyScalar(deviation, penalty));
        return engine.TensorWhere(any, fitness, PreprocessingTensorOps.Filled(new[] { m }, emptyValue));
    }

    /// <summary>
    /// <see cref="SubsetFitness{T}"/> of continuous positions [m, p], where a feature is selected when its position
    /// exceeds 0.5 and an empty selection scores 0.
    /// </summary>
    public static Tensor<T> ThresholdFitness<T>(Tensor<T> positions, Tensor<T> scores, double targetCount, double penalty)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(positions) && IsDense(scores) && positions.Rank == 2 && scores.Length == positions.Shape[1])
        {
            int mRows = positions.Shape[0];
            int pCols = positions.Shape[1];
            var outArr = new T[mRows];
            if (typeof(T) == typeof(double))
            {
                ref double posRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(positions.AsSpan()));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < mRows; i++)
                {
                    int rowOff = i * pCols;
                    double totalSum = 0.0;
                    int cnt = 0;
                    for (int j = 0; j < pCols; j++)
                    {
                        if (Unsafe.Add(ref posRef, rowOff + j) > 0.5)
                        {
                            totalSum += Unsafe.Add(ref sRef, j);
                            cnt++;
                        }
                    }

                    Unsafe.Add(ref oRef, i) = cnt > 0
                        ? (totalSum / cnt) - Math.Abs(cnt - targetCount) * penalty
                        : 0.0;
                }
            }
            else
            {
                ref float posRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(positions.AsSpan()));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                float tgt = (float)targetCount;
                float pen = (float)penalty;
                for (int i = 0; i < mRows; i++)
                {
                    int rowOff = i * pCols;
                    float totalSum = 0f;
                    int cnt = 0;
                    for (int j = 0; j < pCols; j++)
                    {
                        if (Unsafe.Add(ref posRef, rowOff + j) > 0.5f)
                        {
                            totalSum += Unsafe.Add(ref sRef, j);
                            cnt++;
                        }
                    }

                    Unsafe.Add(ref oRef, i) = cnt > 0
                        ? (totalSum / cnt) - Math.Abs(cnt - tgt) * pen
                        : 0f;
                }
            }

            return new Tensor<T>(outArr, new[] { mRows });
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var mask = engine.TensorGreaterThan(positions, ops.FromDouble(0.5));
        return SubsetFitness(mask, scores, targetCount, ops.FromDouble(penalty), ops.Zero);
    }

    /// <summary>
    /// Uniform [0, 1) draws of the given shape, taken from <paramref name="random"/> with one
    /// <see cref="Random.NextDouble"/> per element in row-major order, so the stream matches a scalar loop.
    /// </summary>
    public static Tensor<T> Uniform<T>(Random random, params int[] shape) => Tensor<T>.CreateRandom(random, shape);

    /// <summary>Element-wise <c>x * scale + shift</c>.</summary>
    public static Tensor<T> Affine<T>(Tensor<T> x, double scale, double shift)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x))
        {
            int n = x.Length;
            var outArr = new T[n];
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref dRef, i) = Unsafe.Add(ref sRef, i) * scale + shift;
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                float sc = (float)scale;
                float sh = (float)shift;
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref dRef, i) = Unsafe.Add(ref sRef, i) * sc + sh;
                }
            }

            return new Tensor<T>(outArr, x._shape);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        return engine.TensorAddScalar(engine.TensorMultiplyScalar(x, ops.FromDouble(scale)), ops.FromDouble(shift));
    }

    /// <summary>Element-wise clamp to [0, 1].</summary>
    public static Tensor<T> Clamp01<T>(Tensor<T> x)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x))
        {
            int n = x.Length;
            var outArr = new T[n];
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref sRef, i);
                    Unsafe.Add(ref dRef, i) = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref sRef, i);
                    Unsafe.Add(ref dRef, i) = v < 0f ? 0f : (v > 1f ? 1f : v);
                }
            }

            return new Tensor<T>(outArr, x._shape);
        }

        var ops = MathHelper.GetNumericOperations<T>();
        return AiDotNetEngine.Current.TensorClamp(x, ops.Zero, ops.One);
    }

    /// <summary>Row <paramref name="row"/> of a [m, p] tensor as a [p] tensor.</summary>
    public static Tensor<T> Row<T>(Tensor<T> x, int row)
    {
        if (CanUseDirectCpu<T>() && IsDense(x) && x.Rank == 2 && (uint)row < (uint)x.Shape[0])
        {
            int pCols = x.Shape[1];
            var outArr = new T[pCols];
            x.AsSpan().Slice(row * pCols, pCols).CopyTo(outArr);
            return new Tensor<T>(outArr, new[] { pCols });
        }

        var engine = AiDotNetEngine.Current;
        int p = x.Shape[1];
        return engine.Reshape(engine.TensorSlice(x, new[] { row, 0 }, new[] { 1, p }), new[] { p });
    }

    /// <summary>The rows <paramref name="rows"/> of a [m, p] tensor, in that order.</summary>
    public static Tensor<T> Rows<T>(Tensor<T> x, int[] rows)
    {
        if (CanUseDirectCpu<T>() && IsDense(x) && x.Rank == 2)
        {
            int m = x.Shape[0];
            int p = x.Shape[1];
            int k = rows.Length;
            var outArr = new T[checked(k * p)];
            var src = x.AsSpan();
            var dst = outArr.AsSpan();
            for (int i = 0; i < k; i++)
            {
                int r = rows[i];
                if ((uint)r >= (uint)m)
                {
                    return AiDotNetEngine.Current.TensorIndexSelect(x, new Tensor<int>((int[])rows.Clone(), new[] { rows.Length }), 0);
                }

                src.Slice(r * p, p).CopyTo(dst.Slice(i * p, p));
            }

            return new Tensor<T>(outArr, new[] { k, p });
        }

        return AiDotNetEngine.Current.TensorIndexSelect(x, new Tensor<int>((int[])rows.Clone(), new[] { rows.Length }), 0);
    }

    /// <summary>Element <paramref name="index"/> of a [m] tensor as a [1] tensor.</summary>
    public static Tensor<T> At<T>(Tensor<T> v, int index)
    {
        if (CanUseDirectCpu<T>() && IsDense(v) && v.Rank == 1 && (uint)index < (uint)v.Shape[0])
        {
            return new Tensor<T>(new[] { v.AsSpan()[index] }, new[] { 1 });
        }

        return AiDotNetEngine.Current.TensorSlice(v, new[] { index }, new[] { 1 });
    }

    /// <summary>
    /// Replaces the rows of <paramref name="x"/> [m, p] where <paramref name="rowMask"/> [m] is nonzero with the
    /// matching rows of <paramref name="values"/> ([m, p], or one [p] row for all of them).
    /// </summary>
    public static Tensor<T> ReplaceRows<T>(Tensor<T> x, Tensor<T> rowMask, Tensor<T> values)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && IsDense(rowMask) && IsDense(values)
            && x.Rank == 2 && rowMask.Length == x.Shape[0])
        {
            int mRows = x.Shape[0];
            int pCols = x.Shape[1];
            bool singleRow = values.Rank == 1 && values.Shape[0] == pCols;
            bool fullRows = values.Rank == 2 && values.Shape[0] == mRows && values.Shape[1] == pCols;
            if (singleRow || fullRows)
            {
                var outArr = new T[checked(mRows * pCols)];
                var xSpan = x.AsSpan();
                var vSpan = values.AsSpan();
                var dSpan = outArr.AsSpan();
                if (typeof(T) == typeof(double))
                {
                    ref double maskRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rowMask.AsSpan()));
                    for (int i = 0; i < mRows; i++)
                    {
                        var srcRow = Unsafe.Add(ref maskRef, i) != 0.0
                            ? (singleRow ? vSpan : vSpan.Slice(i * pCols, pCols))
                            : xSpan.Slice(i * pCols, pCols);
                        srcRow.CopyTo(dSpan.Slice(i * pCols, pCols));
                    }
                }
                else
                {
                    ref float maskRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rowMask.AsSpan()));
                    for (int i = 0; i < mRows; i++)
                    {
                        var srcRow = Unsafe.Add(ref maskRef, i) != 0f
                            ? (singleRow ? vSpan : vSpan.Slice(i * pCols, pCols))
                            : xSpan.Slice(i * pCols, pCols);
                        srcRow.CopyTo(dSpan.Slice(i * pCols, pCols));
                    }
                }

                return new Tensor<T>(outArr, new[] { mRows, pCols });
            }
        }

        var engine = AiDotNetEngine.Current;
        int m = x.Shape[0];
        int p = x.Shape[1];
        var shape = new[] { m, p };
        var mask = engine.TensorBroadcastTo(engine.Reshape(rowMask, new[] { m, 1 }), shape);
        return engine.TensorWhere(mask, engine.TensorBroadcastTo(values, shape), x);
    }

    /// <summary>Replaces row <paramref name="row"/> of <paramref name="x"/> [m, p] with <paramref name="value"/> [p].</summary>
    public static Tensor<T> ReplaceRow<T>(Tensor<T> x, int row, Tensor<T> value)
    {
        if (CanUseDirectCpu<T>() && IsDense(x) && IsDense(value)
            && x.Rank == 2 && (uint)row < (uint)x.Shape[0] && value.Length == x.Shape[1])
        {
            int m = x.Shape[0];
            int p = x.Shape[1];
            var outArr = new T[checked(m * p)];
            x.AsSpan().CopyTo(outArr);
            value.AsSpan().CopyTo(outArr.AsSpan(row * p, p));
            return new Tensor<T>(outArr, new[] { m, p });
        }

        return ReplaceRows(x, FeatureSelectionTensorOps.OneHot<T>(row, x.Shape[0]), value);
    }

    /// <summary>Replaces element <paramref name="index"/> of <paramref name="v"/> [m] with <paramref name="value"/> [1].</summary>
    public static Tensor<T> ReplaceAt<T>(Tensor<T> v, int index, Tensor<T> value)
    {
        if (CanUseDirectCpu<T>() && IsDense(v) && IsDense(value)
            && v.Rank == 1 && (uint)index < (uint)v.Shape[0] && value.Length == 1)
        {
            int mLen = v.Shape[0];
            var outArr = new T[mLen];
            v.AsSpan().CopyTo(outArr);
            outArr[index] = value.AsSpan()[0];
            return new Tensor<T>(outArr, new[] { mLen });
        }

        var engine = AiDotNetEngine.Current;
        int m = v.Shape[0];
        return engine.TensorWhere(
            FeatureSelectionTensorOps.OneHot<T>(index, m), engine.TensorBroadcastTo(value, new[] { m }), v);
    }

    /// <summary>
    /// Writes row k of <paramref name="values"/> [k, p] into row <paramref name="rows"/>[k] of <paramref name="x"/>
    /// [m, p]. The target rows must be distinct.
    /// </summary>
    public static Tensor<T> ScatterRows<T>(Tensor<T> x, int[] rows, Tensor<T> values)
    {
        if (rows.Length == 0)
            return x;

        if (CanUseDirectCpu<T>() && IsDense(x) && IsDense(values)
            && x.Rank == 2 && values.Rank == 2 && values.Shape[0] == rows.Length && values.Shape[1] == x.Shape[1])
        {
            int m = x.Shape[0];
            int p = x.Shape[1];
            var outArr = new T[checked(m * p)];
            x.AsSpan().CopyTo(outArr);
            var vSpan = values.AsSpan();
            var dSpan = outArr.AsSpan();
            for (int k = 0; k < rows.Length; k++)
            {
                int targetRow = rows[k];
                if ((uint)targetRow >= (uint)m)
                {
                    goto Fallback;
                }

                vSpan.Slice(k * p, p).CopyTo(dSpan.Slice(targetRow * p, p));
            }

            return new Tensor<T>(outArr, new[] { m, p });
        }

    Fallback:
        // One masked select per row (not a one-hot matmul) so a non-finite value never leaks into another row.
        for (int k = 0; k < rows.Length; k++)
            x = ReplaceRow(x, rows[k], Row(values, k));
        return x;
    }

    /// <summary>
    /// Writes <paramref name="values"/>[k] into element <paramref name="indices"/>[k] of <paramref name="v"/> [m].
    /// The target indices must be distinct.
    /// </summary>
    public static Tensor<T> ScatterAt<T>(Tensor<T> v, int[] indices, Tensor<T> values)
    {
        if (indices.Length == 0)
            return v;

        if (CanUseDirectCpu<T>() && IsDense(v) && IsDense(values)
            && v.Rank == 1 && values.Length == indices.Length)
        {
            int mLen = v.Shape[0];
            var outArr = new T[mLen];
            v.AsSpan().CopyTo(outArr);
            var vSpan = values.AsSpan();
            for (int i = 0; i < indices.Length; i++)
            {
                int idx = indices[i];
                if ((uint)idx >= (uint)mLen)
                {
                    goto Fallback;
                }

                outArr[idx] = vSpan[i];
            }

            return new Tensor<T>(outArr, new[] { mLen });
        }

    Fallback:
        var engine = AiDotNetEngine.Current;
        int m = v.Shape[0];
        int k = indices.Length;
        var placed = ScatterRows(engine.Reshape(v, new[] { m, 1 }), indices, engine.Reshape(values, new[] { k, 1 }));
        return engine.Reshape(placed, new[] { m });
    }

    /// <summary>Multiplies every row i of <paramref name="x"/> [m, p] by <paramref name="scale"/>[i].</summary>
    public static Tensor<T> ScaleRows<T>(Tensor<T> x, Tensor<T> scale)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(x) && IsDense(scale)
            && x.Rank == 2 && scale.Length == x.Shape[0])
        {
            int mRows = x.Shape[0];
            int pCols = x.Shape[1];
            var outArr = new T[checked(mRows * pCols)];
            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scale.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < mRows; i++)
                {
                    double sc = Unsafe.Add(ref sRef, i);
                    int rowOff = i * pCols;
                    for (int j = 0; j < pCols; j++)
                    {
                        Unsafe.Add(ref dRef, rowOff + j) = Unsafe.Add(ref xRef, rowOff + j) * sc;
                    }
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scale.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < mRows; i++)
                {
                    float sc = Unsafe.Add(ref sRef, i);
                    int rowOff = i * pCols;
                    for (int j = 0; j < pCols; j++)
                    {
                        Unsafe.Add(ref dRef, rowOff + j) = Unsafe.Add(ref xRef, rowOff + j) * sc;
                    }
                }
            }

            return new Tensor<T>(outArr, new[] { mRows, pCols });
        }

        var engine = AiDotNetEngine.Current;
        int m = x.Shape[0];
        return engine.TensorMultiply(x, engine.TensorBroadcastTo(engine.Reshape(scale, new[] { m, 1 }), x.Shape.ToArray()));
    }

    /// <summary>Multiplies every element of <paramref name="x"/> by the single value held in <paramref name="scalar"/> [1].</summary>
    public static Tensor<T> Scale<T>(Tensor<T> x, Tensor<T> scalar) =>
        AiDotNetEngine.Current.TensorMultiply(x, AiDotNetEngine.Current.TensorBroadcastTo(scalar, x.Shape.ToArray()));

    /// <summary>Index of the first maximum of a [m] tensor.</summary>
    public static int ArgMax<T>(Tensor<T> v)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(v) && v.Rank == 1 && v.Length > 0)
        {
            int n = v.Length;
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(v.AsSpan()));
                double best = sRef;
                if (double.IsNaN(best)) return PreprocessingTensorOps.StableOrder(v, descending: true)[0];
                int bestIdx = 0;
                for (int i = 1; i < n; i++)
                {
                    double val = Unsafe.Add(ref sRef, i);
                    if (double.IsNaN(val)) return PreprocessingTensorOps.StableOrder(v, descending: true)[0];
                    if (val > best)
                    {
                        best = val;
                        bestIdx = i;
                    }
                }

                return bestIdx;
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(v.AsSpan()));
                float best = sRef;
                if (float.IsNaN(best)) return PreprocessingTensorOps.StableOrder(v, descending: true)[0];
                int bestIdx = 0;
                for (int i = 1; i < n; i++)
                {
                    float val = Unsafe.Add(ref sRef, i);
                    if (float.IsNaN(val)) return PreprocessingTensorOps.StableOrder(v, descending: true)[0];
                    if (val > best)
                    {
                        best = val;
                        bestIdx = i;
                    }
                }

                return bestIdx;
            }
        }

        return PreprocessingTensorOps.StableOrder(v, descending: true)[0];
    }

    /// <summary>Index of the first minimum of a [m] tensor.</summary>
    public static int ArgMin<T>(Tensor<T> v)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(v) && v.Rank == 1 && v.Length > 0)
        {
            int n = v.Length;
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(v.AsSpan()));
                double best = sRef;
                if (double.IsNaN(best)) return PreprocessingTensorOps.StableOrder(v, descending: false)[0];
                int bestIdx = 0;
                for (int i = 1; i < n; i++)
                {
                    double val = Unsafe.Add(ref sRef, i);
                    if (double.IsNaN(val)) return PreprocessingTensorOps.StableOrder(v, descending: false)[0];
                    if (val < best)
                    {
                        best = val;
                        bestIdx = i;
                    }
                }

                return bestIdx;
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(v.AsSpan()));
                float best = sRef;
                if (float.IsNaN(best)) return PreprocessingTensorOps.StableOrder(v, descending: false)[0];
                int bestIdx = 0;
                for (int i = 1; i < n; i++)
                {
                    float val = Unsafe.Add(ref sRef, i);
                    if (float.IsNaN(val)) return PreprocessingTensorOps.StableOrder(v, descending: false)[0];
                    if (val < best)
                    {
                        best = val;
                        bestIdx = i;
                    }
                }

                return bestIdx;
            }
        }

        return PreprocessingTensorOps.StableOrder(v, descending: false)[0];
    }

    /// <summary>True when the 0/1 tensor <paramref name="mask"/> has any nonzero element.</summary>
    public static bool Any<T>(Tensor<T> mask)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(mask))
        {
            int n = mask.Length;
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref sRef, i) != 0.0) return true;
                }

                return false;
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mask.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref sRef, i) != 0f) return true;
                }

                return false;
            }
        }

        return AiDotNetEngine.Current.TensorCountNonzero(mask) > 0;
    }

    /// <summary>True when <paramref name="a"/>[0] &gt; <paramref name="b"/>[0] for two [1] tensors.</summary>
    public static bool Greater<T>(Tensor<T> a, Tensor<T> b)
    {
        if (CanUseDirectCpuReal<T>() && IsDense(a) && IsDense(b) && a.Length == 1 && b.Length == 1)
        {
            if (typeof(T) == typeof(double))
            {
                return Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()))
                    > Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
            }

            return Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()))
                > Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
        }

        return Any(AiDotNetEngine.Current.TensorGreaterThan(a, b));
    }

    /// <summary>
    /// Int <paramref name="counts"/> divided by <paramref name="total"/>, divided in double so counts and totals
    /// beyond the exact integer range of T (2048 for Half) or its largest value (65504 for Half) stay exact.
    /// </summary>
    public static Tensor<T> Frequency<T>(Tensor<int> counts, double total)
    {
        if (CanUseDirectCpuReal<T>() && GradientTape<double>.Current is null && IsDense(counts))
        {
            int n = counts.Length;
            var outArr = new T[n];
            ref int cRef = ref MemoryMarshal.GetReference(counts.AsSpan());
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref dRef, i) = Unsafe.Add(ref cRef, i) / total;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outArr.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref dRef, i) = (float)(Unsafe.Add(ref cRef, i) / total);
                }
            }

            return new Tensor<T>(outArr, counts._shape);
        }

        return AiDotNetEngine.Current.TensorDivideScalar(counts.Cast<double>(), total).Cast<T>();
    }

    /// <summary>
    /// <paramref name="value"/> in T as a positive guard (added to a denominator or a log argument), raised to
    /// 2^-24 when it rounds to 0 in T: 1e-10 underflows to 0 in Half, which turns x / (0 + eps) into 0 / 0 = NaN.
    /// </summary>
    public static T Tiny<T>(double value)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        T tiny = ops.FromDouble(value);
        return ops.Equals(tiny, ops.Zero) ? ops.FromDouble(Math.Pow(2, -24)) : tiny;
    }

    /// <summary>The single value of a one-element tensor.</summary>
    public static T Value<T>(Tensor<T> oneElement)
    {
        if (CanUseDirectCpu<T>() && IsDense(oneElement) && oneElement.Length == 1)
        {
            return oneElement.AsSpan()[0];
        }

        return AiDotNetEngine.Current.TensorSum(oneElement);
    }

    /// <summary>
    /// A 0/1 [p] mask with ones at <paramref name="indices"/> (a repeated index still marks 1). The ones are
    /// scattered straight into the [p] result: a one-hot [indices, p] sum needed 200 million entries for 10000 of
    /// 20000 features.
    /// </summary>
    public static Tensor<T> IndexMask<T>(int[] indices, int length)
    {
        if (indices.Length == 0)
            return new Tensor<T>(new[] { length });

        if (CanUseDirectCpu<T>())
        {
            var outArr = new T[length];
            T one = MathHelper.GetNumericOperations<T>().One;
            for (int i = 0; i < indices.Length; i++)
            {
                int idx = indices[i];
                if ((uint)idx >= (uint)length)
                {
                    goto Fallback;
                }

                outArr[idx] = one;
            }

            return new Tensor<T>(outArr, new[] { length });
        }

    Fallback:
        var engine = AiDotNetEngine.Current;
        var distinct = indices.Distinct().ToArray();
        return engine.TensorScatter(
            new Tensor<T>(new[] { length }),
            new Tensor<int>(distinct, new[] { distinct.Length }),
            PreprocessingTensorOps.Filled(new[] { distinct.Length }, MathHelper.GetNumericOperations<T>().One),
            0);
    }

    /// <summary>
    /// Picks, from a [p] gather index per column, the element of <paramref name="x"/> [m, p] at row
    /// <paramref name="rows"/>[j] in column j. Returns [p].
    /// </summary>
    public static Tensor<T> GatherPerColumn<T>(Tensor<T> x, int[] rows)
    {
        if (CanUseDirectCpu<T>() && IsDense(x) && x.Rank == 2 && rows.Length == x.Shape[1])
        {
            int mRows = x.Shape[0];
            int pCols = x.Shape[1];
            var outArr = new T[pCols];
            var src = x.AsSpan();
            for (int j = 0; j < pCols; j++)
            {
                int r = rows[j];
                if ((uint)r >= (uint)mRows)
                {
                    goto Fallback;
                }

                outArr[j] = src[r * pCols + j];
            }

            return new Tensor<T>(outArr, new[] { pCols });
        }

    Fallback:
        var engine = AiDotNetEngine.Current;
        int m = x.Shape[0];
        int p = x.Shape[1];
        var oneHot = engine.TensorOneHot<T>(new Tensor<int>((int[])rows.Clone(), new[] { p }), m); // [p, m]
        return engine.ReduceSum(engine.TensorMultiply(engine.TensorTranspose(oneHot), x), new[] { 0 }, false);
    }
}
