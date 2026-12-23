using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Regression;

/// <summary>
/// Batched building blocks shared by the neural survival models (<see cref="DeepSurv{T}"/> and
/// <see cref="DeepHit{T}"/>): every activation is an [n, width] tensor and every step is a whole-array
/// engine operation, so neither model walks samples or units one element at a time.
/// </summary>
internal static class SurvivalNetworkOps
{
    /// <summary>
    /// Upper bound on the elements of one pairwise comparison block, so concordance counting over a
    /// large evaluation set keeps its intermediate [rows, n] masks bounded.
    /// </summary>
    private const long PairwiseBlockElements = 1L << 24;

    private static bool CanUseDirectCpu<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool CanUseDirectCpuReal<T>()
        => CanUseDirectCpu<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Uniform(-scale, scale) weights, drawn from <paramref name="random"/> in row-major order -- the
    /// same draw order as a nested row/column loop, so a seeded model initializes identically.
    /// </summary>
    public static Matrix<T> UniformWeights<T>(Random random, int rows, int columns, T scale)
    {
        if (CanUseDirectCpuReal<T>() && rows >= 0 && columns >= 0)
        {
            var result = new Matrix<T>(rows, columns);
            int total = rows * columns;
            if (total > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    double s = Unsafe.As<T, double>(ref scale);
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < total; i++)
                    {
                        Unsafe.Add(ref dRef, i) = (random.NextDouble() * 2.0 - 1.0) * s;
                    }
                }
                else
                {
                    float s = Unsafe.As<T, float>(ref scale);
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < total; i++)
                    {
                        Unsafe.Add(ref dRef, i) = ((float)random.NextDouble() * 2.0f - 1.0f) * s;
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var unit = Tensor<T>.FromMatrix(Matrix<T>.CreateRandom(random, rows, columns));

        // (u * 2 - 1) * scale
        var centered = engine.TensorSubtractScalar(engine.TensorMultiplyScalar(unit, numOps.FromDouble(2.0)), numOps.One);
        return engine.TensorMultiplyScalar(centered, scale).ToMatrix();
    }

    /// <summary>
    /// The He-style scale sqrt(2 / fanIn) used by both models' initializers.
    /// </summary>
    public static T HeScale<T>(int fanIn)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        return numOps.Sqrt(numOps.Divide(numOps.FromDouble(2.0), numOps.FromDouble(fanIn)));
    }

    /// <summary>
    /// An inverted-dropout mask of shape [rows, columns]: <paramref name="keepScale"/> where the unit is
    /// kept and 0 where it is dropped. One uniform draw per cell in row-major order; a unit is kept when
    /// its draw is not below <paramref name="dropoutRate"/>.
    /// </summary>
    public static Tensor<T> DropoutMask<T>(Random random, int rows, int columns, T dropoutRate, T keepScale)
    {
        if (CanUseDirectCpuReal<T>() && rows >= 0 && columns >= 0)
        {
            var result = new Tensor<T>(new[] { rows, columns });
            int total = rows * columns;
            if (total > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    double rate = Unsafe.As<T, double>(ref dropoutRate);
                    double keep = Unsafe.As<T, double>(ref keepScale);
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < total; i++)
                    {
                        Unsafe.Add(ref dRef, i) = random.NextDouble() < rate ? 0.0 : keep;
                    }
                }
                else
                {
                    float rate = Unsafe.As<T, float>(ref dropoutRate);
                    float keep = Unsafe.As<T, float>(ref keepScale);
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < total; i++)
                    {
                        Unsafe.Add(ref dRef, i) = (float)random.NextDouble() < rate ? 0.0f : keep;
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var unit = Tensor<T>.FromMatrix(Matrix<T>.CreateRandom(random, rows, columns));
        var keepMask = engine.ScalarMinusTensor(numOps.One, engine.TensorLessThan(unit, dropoutRate));
        return engine.TensorMultiplyScalar(keepMask, keepScale);
    }

    /// <summary>
    /// Per-column mean and population standard deviation; a column whose deviation is below 1e-10 gets
    /// a deviation of 1 so it standardizes to a constant 0 instead of dividing by zero.
    /// </summary>
    public static (Vector<T> Mean, Vector<T> Std) ColumnMeanAndStd<T>(Matrix<T> x)
    {
        if (CanUseDirectCpuReal<T>() && x.Rows > 0 && x.Columns > 0)
        {
            int rows = x.Rows;
            int cols = x.Columns;
            var meanVec = new Vector<T>(cols);
            var stdVec = new Vector<T>(cols);
            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(meanVec.AsWritableSpan()));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(stdVec.AsWritableSpan()));
                double invN = 1.0 / rows;
                var varies = new bool[cols];
                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        double v = Unsafe.Add(ref xRef, rowOff + c);
                        Unsafe.Add(ref mRef, c) += v;
                        if (v != Unsafe.Add(ref xRef, c)) varies[c] = true;
                    }
                }

                for (int c = 0; c < cols; c++)
                {
                    // A genuinely constant column keeps its exact value as the mean (so its deviation is 0 and
                    // becomes 1); the rounded sum would otherwise shift the mean by an ulp and standardize the
                    // column to about -1 instead of 0.
                    Unsafe.Add(ref mRef, c) = varies[c] ? Unsafe.Add(ref mRef, c) * invN : Unsafe.Add(ref xRef, c);
                }

                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        double diff = Unsafe.Add(ref xRef, rowOff + c) - Unsafe.Add(ref mRef, c);
                        Unsafe.Add(ref sRef, c) += diff * diff;
                    }
                }

                for (int c = 0; c < cols; c++)
                {
                    double sd = Math.Sqrt(Unsafe.Add(ref sRef, c) * invN);
                    Unsafe.Add(ref sRef, c) = sd < 1e-10 ? 1.0 : sd;
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
                ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(meanVec.AsWritableSpan()));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(stdVec.AsWritableSpan()));
                float invN = 1.0f / rows;
                var varies = new bool[cols];
                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        float v = Unsafe.Add(ref xRef, rowOff + c);
                        Unsafe.Add(ref mRef, c) += v;
                        if (v != Unsafe.Add(ref xRef, c)) varies[c] = true;
                    }
                }

                for (int c = 0; c < cols; c++)
                {
                    // A genuinely constant column keeps its exact value as the mean (so its deviation is 0 and
                    // becomes 1); the rounded sum would otherwise shift the mean by an ulp and standardize the
                    // column to about -1 instead of 0.
                    Unsafe.Add(ref mRef, c) = varies[c] ? Unsafe.Add(ref mRef, c) * invN : Unsafe.Add(ref xRef, c);
                }

                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        float diff = Unsafe.Add(ref xRef, rowOff + c) - Unsafe.Add(ref mRef, c);
                        Unsafe.Add(ref sRef, c) += diff * diff;
                    }
                }

                for (int c = 0; c < cols; c++)
                {
                    float sd = (float)Math.Sqrt(Unsafe.Add(ref sRef, c) * invN);
                    Unsafe.Add(ref sRef, c) = sd < 1e-10f ? 1.0f : sd;
                }
            }

            return (meanVec, stdVec);
        }

        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        int n = x.Rows;
        int columns = x.Columns;
        var data = Tensor<T>.FromMatrix(x);

        var meanT = engine.ReduceMean(data, new[] { 0 }, keepDims: false);
        // Constant columns (max == min == first row) keep their exact value as the mean, like the direct path.
        var firstRow = engine.Reshape(engine.TensorSlice(data, new[] { 0, 0 }, new[] { 1, columns }), new[] { columns });
        var colMax = engine.ReduceMax(data, new[] { 0 }, keepDims: false);
        var colMin = engine.TensorNegate(engine.ReduceMax(engine.TensorNegate(data), new[] { 0 }, keepDims: false));
        var constant = engine.TensorMultiply(engine.TensorEquals(colMax, firstRow), engine.TensorEquals(colMin, firstRow));
        var mean = engine.TensorWhere(constant, firstRow, meanT).ToVector();
        var centered = engine.TensorSubtract(data, BroadcastRow(mean, n));
        var variance = engine.ReduceMean(engine.TensorSquare(centered), new[] { 0 }, keepDims: false);
        var std = engine.TensorSqrt(variance);
        var degenerate = engine.TensorLessThan(std, numOps.FromDouble(1e-10));
        std = engine.TensorWhere(degenerate, Tensor<T>.CreateDefault(new[] { columns }, numOps.One), std);

        return (mean, std.ToVector());
    }

    /// <summary>
    /// The rows of <paramref name="x"/> at <paramref name="indices"/>, cut to the first
    /// <paramref name="numFeatures"/> columns and standardized with the training statistics, as an
    /// [indices.Length, numFeatures] tensor. Without statistics (an untrained model) the rows are raw.
    /// </summary>
    public static Tensor<T> StandardizedRows<T>(Matrix<T> x, int[] indices, int numFeatures, Vector<T>? mean, Vector<T>? std)
    {
        if (CanUseDirectCpuReal<T>() && numFeatures >= 0 && numFeatures <= x.Columns)
        {
            int count = indices.Length;
            int totalCols = x.Columns;
            var result = new Tensor<T>(new[] { count, numFeatures });
            if (count == 0 || numFeatures == 0)
            {
                return result;
            }

            var xSpan = x.AsSpan();
            var dSpan = result.AsWritableSpan();

            if (mean is null || std is null || mean.Length != numFeatures || std.Length != numFeatures)
            {
                for (int i = 0; i < count; i++)
                {
                    int srcRow = indices[i];
                    xSpan.Slice(srcRow * totalCols, numFeatures).CopyTo(dSpan.Slice(i * numFeatures, numFeatures));
                }

                return result;
            }

            if (typeof(T) == typeof(double))
            {
                ref double xRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xSpan));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dSpan));
                ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mean.AsSpan()));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(std.AsSpan()));
                for (int i = 0; i < count; i++)
                {
                    int srcOff = indices[i] * totalCols;
                    int dstOff = i * numFeatures;
                    for (int c = 0; c < numFeatures; c++)
                    {
                        Unsafe.Add(ref dRef, dstOff + c) = (Unsafe.Add(ref xRef, srcOff + c) - Unsafe.Add(ref mRef, c)) / Unsafe.Add(ref sRef, c);
                    }
                }
            }
            else
            {
                ref float xRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xSpan));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dSpan));
                ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(mean.AsSpan()));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(std.AsSpan()));
                for (int i = 0; i < count; i++)
                {
                    int srcOff = indices[i] * totalCols;
                    int dstOff = i * numFeatures;
                    for (int c = 0; c < numFeatures; c++)
                    {
                        Unsafe.Add(ref dRef, dstOff + c) = (Unsafe.Add(ref xRef, srcOff + c) - Unsafe.Add(ref mRef, c)) / Unsafe.Add(ref sRef, c);
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        int n = indices.Length;
        var source = x.Columns == numFeatures ? x : x.GetSubMatrix(0, 0, x.Rows, numFeatures);
        var rows = engine.TensorIndexSelect(Tensor<T>.FromMatrix(source), new Tensor<int>(indices, new[] { n }), 0);

        if (mean is null || std is null || mean.Length != numFeatures || std.Length != numFeatures)
        {
            return rows;
        }

        return engine.TensorDivide(
            engine.TensorSubtract(rows, BroadcastRow(mean, n)),
            BroadcastRow(std, n));
    }

    /// <summary>
    /// A [rows, values.Length] tensor whose every row is <paramref name="values"/>.
    /// </summary>
    public static Tensor<T> BroadcastRow<T>(Vector<T> values, int rows)
    {
        if (CanUseDirectCpu<T>() && rows >= 0)
        {
            int cols = values.Length;
            var result = new Tensor<T>(new[] { rows, cols });
            if (rows > 0 && cols > 0)
            {
                var src = values.AsSpan();
                var dst = result.AsWritableSpan();
                for (int r = 0; r < rows; r++)
                {
                    src.CopyTo(dst.Slice(r * cols, cols));
                }
            }

            return result;
        }

        return AiDotNetEngine.Current.TensorBroadcastTo(
            new Tensor<T>(new[] { 1, values.Length }, values), new[] { rows, values.Length });
    }

    /// <summary>
    /// A [values.Length, columns] tensor whose every column is <paramref name="values"/>.
    /// </summary>
    public static Tensor<T> BroadcastColumn<T>(Vector<T> values, int columns)
    {
        if (CanUseDirectCpu<T>() && columns >= 0)
        {
            int rows = values.Length;
            var result = new Tensor<T>(new[] { rows, columns });
            if (rows > 0 && columns > 0)
            {
                var src = values.AsSpan();
                var dst = result.AsWritableSpan();
                for (int r = 0; r < rows; r++)
                {
                    dst.Slice(r * columns, columns).Fill(src[r]);
                }
            }

            return result;
        }

        return AiDotNetEngine.Current.TensorBroadcastTo(
            new Tensor<T>(new[] { values.Length, 1 }, values), new[] { values.Length, columns });
    }

    /// <summary>
    /// The affine map input * W + b for a whole batch: [rows, in] times [in, out] plus the bias row.
    /// </summary>
    public static Tensor<T> Linear<T>(Tensor<T> input, int rows, Matrix<T> weights, Vector<T> biases)
    {
        var engine = AiDotNetEngine.Current;
        var product = engine.TensorMatMul(input, Tensor<T>.FromMatrix(weights));
        if (CanUseDirectCpuReal<T>() && IsDense(product) && product.Length == rows * biases.Length)
        {
            int cols = biases.Length;
            if (typeof(T) == typeof(double))
            {
                ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(product.AsWritableSpan()));
                ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(biases.AsSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        Unsafe.Add(ref pRef, rowOff + c) += Unsafe.Add(ref bRef, c);
                    }
                }
            }
            else
            {
                ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(product.AsWritableSpan()));
                ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(biases.AsSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        Unsafe.Add(ref pRef, rowOff + c) += Unsafe.Add(ref bRef, c);
                    }
                }
            }

            return product;
        }

        return engine.TensorAdd(product, BroadcastRow(biases, rows));
    }

    /// <summary>
    /// Backward pass of <see cref="Linear{T}"/>: given d(loss)/d(output) for the batch, returns the
    /// weight gradient input^T * d, the bias gradient (column sums of d), and d * W^T for the layer below.
    /// </summary>
    public static (Matrix<T> WeightGradient, Vector<T> BiasGradient, Tensor<T> InputDelta) LinearBackward<T>(
        Tensor<T> input, Tensor<T> outputDelta, Matrix<T> weights)
    {
        var engine = AiDotNetEngine.Current;
        var weightGradient = engine.TensorMatMul(engine.TensorTranspose(input), outputDelta).ToMatrix();
        Vector<T> biasGradient;
        if (CanUseDirectCpuReal<T>() && IsDense(outputDelta) && outputDelta.Shape.Length == 2)
        {
            int rows = outputDelta.Shape[0];
            int cols = outputDelta.Shape[1];
            biasGradient = new Vector<T>(cols);
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outputDelta.AsSpan()));
                ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(biasGradient.AsWritableSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        Unsafe.Add(ref bRef, c) += Unsafe.Add(ref dRef, rowOff + c);
                    }
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outputDelta.AsSpan()));
                ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(biasGradient.AsWritableSpan()));
                for (int r = 0; r < rows; r++)
                {
                    int rowOff = r * cols;
                    for (int c = 0; c < cols; c++)
                    {
                        Unsafe.Add(ref bRef, c) += Unsafe.Add(ref dRef, rowOff + c);
                    }
                }
            }
        }
        else
        {
            biasGradient = engine.ReduceSum(outputDelta, new[] { 0 }, keepDims: false).ToVector();
        }

        var inputDelta = engine.TensorMatMul(outputDelta, engine.TensorTranspose(Tensor<T>.FromMatrix(weights)));
        return (weightGradient, biasGradient, inputDelta);
    }

    /// <summary>
    /// Bias-corrected Adam coefficients for one optimizer step (beta1 0.9, beta2 0.999, eps 1e-8).
    /// </summary>
    public readonly struct AdamCoefficients<T>
    {
        public AdamCoefficients(double learningRate, double l2, int step)
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            LearningRate = numOps.FromDouble(learningRate);
            L2 = numOps.FromDouble(l2);
            Beta1 = numOps.FromDouble(0.9);
            Beta2 = numOps.FromDouble(0.999);
            OneMinusBeta1 = numOps.Subtract(numOps.One, Beta1);
            OneMinusBeta2 = numOps.Subtract(numOps.One, Beta2);
            Epsilon = numOps.FromDouble(1e-8);
            T stepT = numOps.FromDouble(step);
            Correction1 = numOps.Subtract(numOps.One, numOps.Power(Beta1, stepT));
            Correction2 = numOps.Subtract(numOps.One, numOps.Power(Beta2, stepT));
        }

        public T LearningRate { get; }
        public T L2 { get; }
        public T Beta1 { get; }
        public T Beta2 { get; }
        public T OneMinusBeta1 { get; }
        public T OneMinusBeta2 { get; }
        public T Epsilon { get; }
        public T Correction1 { get; }
        public T Correction2 { get; }
    }

    /// <summary>
    /// One Adam step on a weight matrix, optionally with the L2 penalty added to the gradient
    /// (g + l2 * w), writing the parameter and both moment estimates back into the live storage.
    /// </summary>
    public static void AdamStep<T>(Matrix<T> parameter, Matrix<T> gradient, Matrix<T> m, Matrix<T> v,
        AdamCoefficients<T> c, bool applyL2)
    {
        if (CanUseDirectCpuReal<T>()
            && parameter.Rows == gradient.Rows && parameter.Columns == gradient.Columns
            && parameter.Rows == m.Rows && parameter.Columns == m.Columns
            && parameter.Rows == v.Rows && parameter.Columns == v.Columns)
        {
            AdamStepDirect(parameter.AsWritableSpan(), gradient.AsSpan(), m.AsWritableSpan(), v.AsWritableSpan(), c, applyL2);
            return;
        }

        var (p, mNew, vNew) = AdamTensors(Tensor<T>.FromMatrix(parameter), Tensor<T>.FromMatrix(gradient),
            Tensor<T>.FromMatrix(m), Tensor<T>.FromMatrix(v), c, applyL2);
        p.CopyTo(parameter.AsWritableSpan());
        mNew.CopyTo(m.AsWritableSpan());
        vNew.CopyTo(v.AsWritableSpan());
    }

    /// <summary>
    /// One Adam step on a parameter vector, writing the parameter and both moments back in place.
    /// </summary>
    public static void AdamStep<T>(Vector<T> parameter, Vector<T> gradient, Vector<T> m, Vector<T> v,
        AdamCoefficients<T> c, bool applyL2)
    {
        if (CanUseDirectCpuReal<T>()
            && parameter.Length == gradient.Length
            && parameter.Length == m.Length
            && parameter.Length == v.Length)
        {
            AdamStepDirect(parameter.AsWritableSpan(), gradient.AsSpan(), m.AsWritableSpan(), v.AsWritableSpan(), c, applyL2);
            return;
        }

        var (p, mNew, vNew) = AdamTensors(Tensor<T>.FromVector(parameter), Tensor<T>.FromVector(gradient),
            Tensor<T>.FromVector(m), Tensor<T>.FromVector(v), c, applyL2);
        p.CopyTo(parameter.AsWritableSpan());
        mNew.CopyTo(m.AsWritableSpan());
        vNew.CopyTo(v.AsWritableSpan());
    }

    private static void AdamStepDirect<T>(
        Span<T> parameter, ReadOnlySpan<T> gradient, Span<T> m, Span<T> v, AdamCoefficients<T> c, bool applyL2)
    {
        int n = parameter.Length;
        if (typeof(T) == typeof(double))
        {
            T lrT = c.LearningRate, l2T = c.L2, b1T = c.Beta1, b2T = c.Beta2;
            T omb1T = c.OneMinusBeta1, omb2T = c.OneMinusBeta2, epsT = c.Epsilon;
            T c1T = c.Correction1, c2T = c.Correction2;
            double stepScale = Unsafe.As<T, double>(ref lrT) / Unsafe.As<T, double>(ref c1T);
            double invC2 = 1.0 / Unsafe.As<T, double>(ref c2T);
            double l2 = Unsafe.As<T, double>(ref l2T);
            double b1 = Unsafe.As<T, double>(ref b1T);
            double b2 = Unsafe.As<T, double>(ref b2T);
            double omb1 = Unsafe.As<T, double>(ref omb1T);
            double omb2 = Unsafe.As<T, double>(ref omb2T);
            double eps = Unsafe.As<T, double>(ref epsT);

            ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(parameter));
            ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gradient));
            ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(m));
            ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(v));

            if (applyL2)
            {
                for (int i = 0; i < n; i++)
                {
                    double pVal = Unsafe.Add(ref pRef, i);
                    double gVal = Unsafe.Add(ref gRef, i) + pVal * l2;
                    double mVal = Unsafe.Add(ref mRef, i) * b1 + gVal * omb1;
                    double vVal = Unsafe.Add(ref vRef, i) * b2 + (gVal * omb2) * gVal;
                    Unsafe.Add(ref mRef, i) = mVal;
                    Unsafe.Add(ref vRef, i) = vVal;
                    Unsafe.Add(ref pRef, i) = pVal - (mVal * stepScale) / (Math.Sqrt(vVal * invC2) + eps);
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    double pVal = Unsafe.Add(ref pRef, i);
                    double gVal = Unsafe.Add(ref gRef, i);
                    double mVal = Unsafe.Add(ref mRef, i) * b1 + gVal * omb1;
                    double vVal = Unsafe.Add(ref vRef, i) * b2 + (gVal * omb2) * gVal;
                    Unsafe.Add(ref mRef, i) = mVal;
                    Unsafe.Add(ref vRef, i) = vVal;
                    Unsafe.Add(ref pRef, i) = pVal - (mVal * stepScale) / (Math.Sqrt(vVal * invC2) + eps);
                }
            }
        }
        else
        {
            T lrT = c.LearningRate, l2T = c.L2, b1T = c.Beta1, b2T = c.Beta2;
            T omb1T = c.OneMinusBeta1, omb2T = c.OneMinusBeta2, epsT = c.Epsilon;
            T c1T = c.Correction1, c2T = c.Correction2;
            float stepScale = Unsafe.As<T, float>(ref lrT) / Unsafe.As<T, float>(ref c1T);
            float invC2 = 1.0f / Unsafe.As<T, float>(ref c2T);
            float l2 = Unsafe.As<T, float>(ref l2T);
            float b1 = Unsafe.As<T, float>(ref b1T);
            float b2 = Unsafe.As<T, float>(ref b2T);
            float omb1 = Unsafe.As<T, float>(ref omb1T);
            float omb2 = Unsafe.As<T, float>(ref omb2T);
            float eps = Unsafe.As<T, float>(ref epsT);

            ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(parameter));
            ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gradient));
            ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(m));
            ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(v));

            if (applyL2)
            {
                for (int i = 0; i < n; i++)
                {
                    float pVal = Unsafe.Add(ref pRef, i);
                    float gVal = Unsafe.Add(ref gRef, i) + pVal * l2;
                    float mVal = Unsafe.Add(ref mRef, i) * b1 + gVal * omb1;
                    float vVal = Unsafe.Add(ref vRef, i) * b2 + (gVal * omb2) * gVal;
                    Unsafe.Add(ref mRef, i) = mVal;
                    Unsafe.Add(ref vRef, i) = vVal;
                    Unsafe.Add(ref pRef, i) = pVal - (mVal * stepScale) / ((float)Math.Sqrt(vVal * invC2) + eps);
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    float pVal = Unsafe.Add(ref pRef, i);
                    float gVal = Unsafe.Add(ref gRef, i);
                    float mVal = Unsafe.Add(ref mRef, i) * b1 + gVal * omb1;
                    float vVal = Unsafe.Add(ref vRef, i) * b2 + (gVal * omb2) * gVal;
                    Unsafe.Add(ref mRef, i) = mVal;
                    Unsafe.Add(ref vRef, i) = vVal;
                    Unsafe.Add(ref pRef, i) = pVal - (mVal * stepScale) / ((float)Math.Sqrt(vVal * invC2) + eps);
                }
            }
        }
    }

    private static (Tensor<T> Parameter, Tensor<T> M, Tensor<T> V) AdamTensors<T>(
        Tensor<T> parameter, Tensor<T> gradient, Tensor<T> m, Tensor<T> v, AdamCoefficients<T> c, bool applyL2)
    {
        var engine = AiDotNetEngine.Current;
        var g = applyL2
            ? engine.TensorAdd(gradient, engine.TensorMultiplyScalar(parameter, c.L2))
            : gradient;

        var mNew = engine.TensorAdd(engine.TensorMultiplyScalar(m, c.Beta1), engine.TensorMultiplyScalar(g, c.OneMinusBeta1));
        var vNew = engine.TensorAdd(
            engine.TensorMultiplyScalar(v, c.Beta2),
            engine.TensorMultiply(engine.TensorMultiplyScalar(g, c.OneMinusBeta2), g));

        // lr * (m / c1) / (sqrt(v / c2) + eps)
        var numerator = engine.TensorMultiplyScalar(engine.TensorDivideScalar(mNew, c.Correction1), c.LearningRate);
        var denominator = engine.TensorAddScalar(engine.TensorSqrt(engine.TensorDivideScalar(vNew, c.Correction2)), c.Epsilon);
        var updated = engine.TensorSubtract(parameter, engine.TensorDivide(numerator, denominator));
        return (updated, mNew, vNew);
    }

    /// <summary>
    /// Per-row sum of |W| for the first layer, normalized to sum to one when the total is positive --
    /// the first-layer weight-magnitude proxy both models report as feature importance.
    /// </summary>
    public static Vector<T> FirstLayerImportances<T>(Matrix<T>? firstLayer, int numFeatures)
    {
        if (firstLayer is null || numFeatures == 0 || firstLayer.Rows < numFeatures)
        {
            return new Vector<T>(numFeatures);
        }

        if (CanUseDirectCpuReal<T>() && numFeatures > 0)
        {
            int cols = firstLayer.Columns;
            var result = new Vector<T>(numFeatures);
            if (typeof(T) == typeof(double))
            {
                ref double wRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(firstLayer.AsSpan()));
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                double totalSum = 0.0;
                for (int r = 0; r < numFeatures; r++)
                {
                    int rowOff = r * cols;
                    double rowSum = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        rowSum += Math.Abs(Unsafe.Add(ref wRef, rowOff + c));
                    }

                    Unsafe.Add(ref rRef, r) = rowSum;
                    totalSum += rowSum;
                }

                if (totalSum > 0.0)
                {
                    double invTotal = 1.0 / totalSum;
                    for (int r = 0; r < numFeatures; r++)
                    {
                        Unsafe.Add(ref rRef, r) *= invTotal;
                    }
                }
            }
            else
            {
                ref float wRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(firstLayer.AsSpan()));
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                float totalSum = 0.0f;
                for (int r = 0; r < numFeatures; r++)
                {
                    int rowOff = r * cols;
                    float rowSum = 0.0f;
                    for (int c = 0; c < cols; c++)
                    {
                        rowSum += Math.Abs(Unsafe.Add(ref wRef, rowOff + c));
                    }

                    Unsafe.Add(ref rRef, r) = rowSum;
                    totalSum += rowSum;
                }

                if (totalSum > 0.0f)
                {
                    float invTotal = 1.0f / totalSum;
                    for (int r = 0; r < numFeatures; r++)
                    {
                        Unsafe.Add(ref rRef, r) *= invTotal;
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var rows = firstLayer.Rows == numFeatures
            ? firstLayer
            : firstLayer.GetSubMatrix(0, 0, numFeatures, firstLayer.Columns);
        var importances = engine.ReduceSum(
            engine.TensorAbs(Tensor<T>.FromMatrix(rows)), new[] { 1 }, keepDims: false).ToVector();
        T total = engine.Sum(importances);
        return numOps.GreaterThan(total, numOps.Zero) ? engine.Divide(importances, total) : importances;
    }

    /// <summary>
    /// Harrell's concordance counts over every ordered pair (i, j) with an observed event for i and
    /// times[i] &lt; times[j]. A pair is concordant when the scores rank i as failing first and
    /// discordant when they rank it the other way; equal scores count as neither.
    /// </summary>
    /// <param name="times">Observed times.</param>
    /// <param name="events">Event codes; zero means censored.</param>
    /// <param name="scores">Per-subject score.</param>
    /// <param name="higherScoreFailsFirst">True for risk scores, false for predicted times.</param>
    public static (int Concordant, int Discordant) ConcordanceCounts<T>(
        Vector<T> times, Vector<T> events, Vector<T> scores, bool higherScoreFailsFirst)
    {
        int n = times.Length;
        if (n == 0)
        {
            return (0, 0);
        }

        if (CanUseDirectCpuReal<T>() && events.Length == n && scores.Length == n)
        {
            int conc = 0;
            int disc = 0;
            if (typeof(T) == typeof(double))
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(times.AsSpan()));
                ref double eRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(events.AsSpan()));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref eRef, i) == 0.0)
                    {
                        continue;
                    }

                    double ti = Unsafe.Add(ref tRef, i);
                    double si = Unsafe.Add(ref sRef, i);
                    if (higherScoreFailsFirst)
                    {
                        for (int j = 0; j < n; j++)
                        {
                            if (ti < Unsafe.Add(ref tRef, j))
                            {
                                double sj = Unsafe.Add(ref sRef, j);
                                if (si > sj) conc++;
                                else if (si < sj) disc++;
                            }
                        }
                    }
                    else
                    {
                        for (int j = 0; j < n; j++)
                        {
                            if (ti < Unsafe.Add(ref tRef, j))
                            {
                                double sj = Unsafe.Add(ref sRef, j);
                                if (si < sj) conc++;
                                else if (si > sj) disc++;
                            }
                        }
                    }
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(times.AsSpan()));
                ref float eRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(events.AsSpan()));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    if (Unsafe.Add(ref eRef, i) == 0.0f)
                    {
                        continue;
                    }

                    float ti = Unsafe.Add(ref tRef, i);
                    float si = Unsafe.Add(ref sRef, i);
                    if (higherScoreFailsFirst)
                    {
                        for (int j = 0; j < n; j++)
                        {
                            if (ti < Unsafe.Add(ref tRef, j))
                            {
                                float sj = Unsafe.Add(ref sRef, j);
                                if (si > sj) conc++;
                                else if (si < sj) disc++;
                            }
                        }
                    }
                    else
                    {
                        for (int j = 0; j < n; j++)
                        {
                            if (ti < Unsafe.Add(ref tRef, j))
                            {
                                float sj = Unsafe.Add(ref sRef, j);
                                if (si < sj) conc++;
                                else if (si > sj) disc++;
                            }
                        }
                    }
                }
            }

            return (conc, disc);
        }

        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var observed = engine.ScalarMinusTensor(
            numOps.One, engine.TensorEquals(Tensor<T>.FromVector(events), numOps.Zero)).ToVector();
        int blockRows = (int)Math.Max(1L, Math.Min(n, PairwiseBlockElements / n));
        int concordant = 0;
        int discordant = 0;

        for (int start = 0; start < n; start += blockRows)
        {
            int count = Math.Min(blockRows, n - start);
            var timeI = BroadcastColumn(times.GetSubVector(start, count), n);
            var timeJ = BroadcastRow(times, count);
            var scoreI = BroadcastColumn(scores.GetSubVector(start, count), n);
            var scoreJ = BroadcastRow(scores, count);

            var comparable = engine.TensorMultiply(
                engine.TensorLessThan(timeI, timeJ),
                BroadcastColumn(observed.GetSubVector(start, count), n));

            var iFirst = higherScoreFailsFirst
                ? engine.TensorGreaterThan(scoreI, scoreJ)
                : engine.TensorLessThan(scoreI, scoreJ);
            var jFirst = higherScoreFailsFirst
                ? engine.TensorLessThan(scoreI, scoreJ)
                : engine.TensorGreaterThan(scoreI, scoreJ);

            concordant += engine.TensorCountNonzero(engine.TensorMultiply(comparable, iFirst));
            discordant += engine.TensorCountNonzero(engine.TensorMultiply(comparable, jFirst));
        }

        return (concordant, discordant);
    }

    /// <summary>
    /// Adds the gradient of an L1 penalty, strength * sign(weight), to a weight gradient.
    /// </summary>
    public static Matrix<T> AddL1<T>(Matrix<T> gradient, Matrix<T> weights, double strength)
    {
        if (strength == 0.0) return gradient;

        var engine = AiDotNetEngine.Current;
        T scale = MathHelper.GetNumericOperations<T>().FromDouble(strength);
        return engine.TensorAdd(Tensor<T>.FromMatrix(gradient),
            engine.TensorMultiplyScalar(engine.TensorSign(Tensor<T>.FromMatrix(weights)), scale)).ToMatrix();
    }

    /// <summary>
    /// Refuses a held-out share below 0, or of 1 and more.
    /// </summary>
    public static void RequireValidationFraction(double fraction)
    {
        if (!(fraction >= 0.0 && fraction < 1.0))
        {
            throw new ArgumentOutOfRangeException("ValidationFraction", fraction, "ValidationFraction must be at least 0 and below 1.");
        }
    }

    /// <summary>
    /// Splits the row numbers into those to train on and those that early stopping watches.
    /// </summary>
    /// <param name="events">The events: 0 for censored.</param>
    /// <param name="fraction">The share of the events, and of the censored rows, to hold out. 0 draws no random number.</param>
    /// <param name="random">The model's random generator.</param>
    public static (int[] Training, int[] HeldOut) HoldOut<T>(Vector<T> events, double fraction, Random random)
    {
        var all = Enumerable.Range(0, events.Length).ToArray();
        if (fraction == 0.0) return (all, Array.Empty<int>());

        double[] codes = Tensor<T>.FromVector(events).Cast<double>().ToArray();
        int[] Draw(IEnumerable<int> rows)
        {
            var shuffled = rows.OrderBy(_ => random.Next()).ToArray();
            return shuffled.Take((int)Math.Round(fraction * shuffled.Length, MidpointRounding.AwayFromZero)).ToArray();
        }

        int[] heldEvents = Draw(all.Where(row => codes[row] != 0.0));
        var heldOut = heldEvents.Concat(Draw(all.Where(row => codes[row] == 0.0))).OrderBy(row => row).ToArray();
        var held = new HashSet<int>(heldOut);
        var training = all.Where(row => !held.Contains(row)).ToArray();
        if (heldEvents.Length == 0 || !training.Any(row => codes[row] != 0.0))
        {
            throw new ArgumentException(
                $"ValidationFraction {fraction} leaves no event in the {(heldEvents.Length == 0 ? "held-out" : "training")} rows. " +
                "Use another share, or 0 to stop on the training loss.");
        }

        return (training, heldOut);
    }

    private const double BatchNormEpsilon = 1e-5;
    private const double BatchNormMomentum = 0.9;

    /// <summary>
    /// Batch normalization (Ioffe and Szegedy 2015) of an [n, width] batch: gamma * (z - mean) / sqrt(variance + 1e-5) + beta.
    /// </summary>
    /// <param name="values">The layer's outputs before the activation.</param>
    /// <param name="n">The number of rows.</param>
    /// <param name="gamma">The learned scale per unit.</param>
    /// <param name="beta">The learned shift per unit.</param>
    /// <param name="runningMean">The running mean, used when not training and moved towards the batch's when training.</param>
    /// <param name="runningVariance">The running variance, treated the same way.</param>
    /// <param name="training">Whether to normalize with the batch's own statistics.</param>
    /// <returns>The normalized values and the statistics that were used.</returns>
    public static (Tensor<T> Output, Vector<T> Mean, Vector<T> Variance) BatchNormalize<T>(Tensor<T> values, int n,
        Vector<T> gamma, Vector<T> beta, Vector<T> runningMean, Vector<T> runningVariance, bool training)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        Vector<T> mean = runningMean, variance = runningVariance;
        if (training)
        {
            mean = engine.ReduceMean(values, new[] { 0 }, keepDims: false).ToVector();
            variance = engine.ReduceMean(engine.TensorSquare(engine.TensorSubtract(values, BroadcastRow(mean, n))),
                new[] { 0 }, keepDims: false).ToVector();
            // Written into the existing storage: the fields that hold it stay bound to the same vectors.
            void Move(Vector<T> running, Vector<T> batch) =>
                engine.Add(engine.Multiply(running, numOps.FromDouble(BatchNormMomentum)),
                    engine.Multiply(batch, numOps.FromDouble(1.0 - BatchNormMomentum))).AsSpan().CopyTo(running.AsWritableSpan());
            Move(runningMean, mean);
            Move(runningVariance, variance);
        }

        var output = engine.TensorAdd(
            engine.TensorMultiply(Standardize(values, n, mean, variance), BroadcastRow(gamma, n)), BroadcastRow(beta, n));
        return (output, mean, variance);
    }

    /// <summary>
    /// The gradients of <see cref="BatchNormalize"/> in training: the batch's mean and variance depend on every row.
    /// </summary>
    /// <param name="values">The values that were normalized.</param>
    /// <param name="n">The number of rows.</param>
    /// <param name="outputDelta">d(loss)/d(output).</param>
    /// <param name="gamma">The learned scale per unit.</param>
    /// <param name="mean">The batch's mean.</param>
    /// <param name="variance">The batch's variance.</param>
    /// <returns>d(loss)/d(gamma), d(loss)/d(beta) and d(loss)/d(values).</returns>
    public static (Vector<T> GammaGradient, Vector<T> BetaGradient, Tensor<T> InputDelta) BatchNormBackward<T>(Tensor<T> values,
        int n, Tensor<T> outputDelta, Vector<T> gamma, Vector<T> mean, Vector<T> variance)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        T count = numOps.FromDouble(n);
        Vector<T> Total(Tensor<T> rows) => engine.ReduceSum(rows, new[] { 0 }, keepDims: false).ToVector();

        var standardized = Standardize(values, n, mean, variance);
        var gammaGradient = Total(engine.TensorMultiply(outputDelta, standardized));
        var betaGradient = Total(outputDelta);

        // dL/dz = 1 / (n std) * (n d - sum(d) - zhat * sum(d * zhat)) with d = dL/dzhat
        var d = engine.TensorMultiply(outputDelta, BroadcastRow(gamma, n));
        var inner = engine.TensorSubtract(
            engine.TensorSubtract(engine.TensorMultiplyScalar(d, count), BroadcastRow(Total(d), n)),
            engine.TensorMultiply(standardized, BroadcastRow(Total(engine.TensorMultiply(d, standardized)), n)));
        var scale = engine.Reciprocal(engine.Multiply(StandardDeviation(variance), count));
        return (gammaGradient, betaGradient, engine.TensorMultiply(inner, BroadcastRow(scale, n)));
    }

    private static Vector<T> StandardDeviation<T>(Vector<T> variance)
    {
        var engine = AiDotNetEngine.Current;
        return engine.Sqrt(engine.Add(variance,
            engine.Fill(variance.Length, MathHelper.GetNumericOperations<T>().FromDouble(BatchNormEpsilon))));
    }

    private static Tensor<T> Standardize<T>(Tensor<T> values, int n, Vector<T> mean, Vector<T> variance)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorDivide(engine.TensorSubtract(values, BroadcastRow(mean, n)), BroadcastRow(StandardDeviation(variance), n));
    }
}
