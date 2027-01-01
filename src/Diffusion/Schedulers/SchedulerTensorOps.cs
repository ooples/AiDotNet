using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Extensions;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// Whole-vector helpers shared by the diffusion schedulers (sigma tables, flow time steps and
/// linear multistep coefficients), expressed with engine operations.
/// </summary>
internal static class SchedulerTensorOps
{
    private static bool CanUseCpuFastPath<T>()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null;
    /// <summary>
    /// Vector of <paramref name="length"/> elements all equal to <paramref name="value"/>.
    /// </summary>
    internal static Vector<T> Full<T>(int length, T value)
    {
        var result = new Vector<T>(length);
        result.Fill(value);
        return result;
    }

    /// <summary>
    /// The entries of <paramref name="table"/> at the given integer <paramref name="indices"/>.
    /// </summary>
    internal static Vector<T> Gather<T>(Vector<T> table, int[] indices)
    {
        if (indices.Length == 0)
            return new Vector<T>(0);

        if (CanUseCpuFastPath<T>())
        {
            int len = indices.Length;
            int tableLen = table.Length;
            var result = new Vector<T>(len);
            ref T srcRef = ref MemoryMarshal.GetReference(table.AsSpan());
            ref T dstRef = ref MemoryMarshal.GetReference(result.AsWritableSpan());
            for (int i = 0; i < len; i++)
            {
                int idx = indices[i];
                if ((uint)idx >= (uint)tableLen)
                    throw new ArgumentOutOfRangeException(nameof(indices), $"Index {idx} is out of range for length {tableLen}.");
                Unsafe.Add(ref dstRef, i) = Unsafe.Add(ref srcRef, idx);
            }

            return result;
        }

        var index = new Tensor<int>(new[] { indices.Length }, new Vector<int>(indices));
        return AiDotNetEngine.Current.TensorIndexSelect(table.AsTensor(), index, 0).ToVector();
    }

    /// <summary>
    /// The k-diffusion noise levels sigma_t = sqrt((1 - alpha_cumprod_t) / alpha_cumprod_t) at the given
    /// timesteps followed by a terminal sigma of zero (diffusers
    /// <c>((1 - alphas_cumprod) / alphas_cumprod) ** 0.5</c> with a trailing 0).
    /// </summary>
    internal static Vector<T> KarrasSigmas<T>(Vector<T> alphasCumprod, int[] timesteps)
    {
        if (CanUseCpuFastPath<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int len = timesteps.Length;
            int tableLen = alphasCumprod.Length;
            var result = new Vector<T>(len + 1);
            if (len > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(alphasCumprod.AsSpan()));
                    ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < len; i++)
                    {
                        int idx = timesteps[i];
                        if ((uint)idx >= (uint)tableLen)
                            throw new ArgumentOutOfRangeException(nameof(timesteps), $"Index {idx} is out of range for length {tableLen}.");
                        double a = Unsafe.Add(ref srcRef, idx);
                        Unsafe.Add(ref dstRef, i) = Math.Sqrt((1.0 - a) / a);
                    }
                }
                else
                {
                    ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(alphasCumprod.AsSpan()));
                    ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < len; i++)
                    {
                        int idx = timesteps[i];
                        if ((uint)idx >= (uint)tableLen)
                            throw new ArgumentOutOfRangeException(nameof(timesteps), $"Index {idx} is out of range for length {tableLen}.");
                        float a = Unsafe.Add(ref srcRef, idx);
                        Unsafe.Add(ref dstRef, i) = (float)Math.Sqrt((1.0f - a) / a);
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var alphaCumprod = Gather(alphasCumprod, timesteps);
        var oneMinusAlpha = engine.Subtract(Full(alphaCumprod.Length, ops.One), alphaCumprod);
        var sigmas = engine.Sqrt(engine.Divide(oneMinusAlpha, alphaCumprod));
        return Vector<T>.Concatenate(sigmas, new Vector<T>(1));
    }

    /// <summary>
    /// The data prediction of a v-prediction model whose sample lives in sigma space (x_t / sqrt(alpha_cumprod)), as
    /// in diffusers' Euler/LMS/Heun schedulers: x0 = sample / (sigma^2 + 1) - v * sigma / sqrt(sigma^2 + 1).
    /// </summary>
    /// <remarks>
    /// For sigma &gt; 1 the scales are formed from r = 1 / sigma as r^2 / (1 + r^2) and 1 / sqrt(1 + r^2), so sigma^2
    /// is never materialized: it overflows Half (65504) once sigma passes 255, which would zero both terms.
    /// </remarks>
    internal static Vector<T> SigmaSpaceVPredictionToSample<T>(Vector<T> modelOutput, Vector<T> sample, T sigma)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T sampleScale;
        T outputScale;
        if (ops.GreaterThan(sigma, ops.One))
        {
            T r = ops.Divide(ops.One, sigma);
            T onePlusRSquared = ops.Add(ops.One, ops.Multiply(r, r));
            sampleScale = ops.Multiply(r, ops.Divide(r, onePlusRSquared));
            outputScale = ops.Divide(ops.One, ops.Sqrt(onePlusRSquared));
        }
        else
        {
            T sigmaSquaredPlusOne = ops.Add(ops.Multiply(sigma, sigma), ops.One);
            sampleScale = ops.Divide(ops.One, sigmaSquaredPlusOne);
            outputScale = ops.Divide(sigma, ops.Sqrt(sigmaSquaredPlusOne));
        }

        if (CanUseCpuFastPath<T>() && sample.Length == modelOutput.Length
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = sample.Length;
            var result = new Vector<T>(n);
            if (n > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    double ss = Unsafe.As<T, double>(ref sampleScale);
                    double os = Unsafe.As<T, double>(ref outputScale);
                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sample.AsSpan()));
                    ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(modelOutput.AsSpan()));
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dRef, i) = Unsafe.Add(ref sRef, i) * ss - Unsafe.Add(ref mRef, i) * os;
                    }
                }
                else
                {
                    float ss = Unsafe.As<T, float>(ref sampleScale);
                    float os = Unsafe.As<T, float>(ref outputScale);
                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sample.AsSpan()));
                    ref float mRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(modelOutput.AsSpan()));
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dRef, i) = Unsafe.Add(ref sRef, i) * ss - Unsafe.Add(ref mRef, i) * os;
                    }
                }
            }

            return result;
        }

        return engine.Subtract(engine.Multiply(sample, sampleScale), engine.Multiply(modelOutput, outputScale));
    }

    /// <summary>
    /// The values L_j(x) = prod_{k != j} (x - s_k) / (s_j - s_k) of the Lagrange basis polynomials
    /// of the (distinct) <paramref name="nodes"/> s at the point <paramref name="x"/>.
    /// </summary>
    internal static Vector<T> LagrangeBasis<T>(Vector<T> nodes, T x)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int m = nodes.Length;
        if (m == 1)
            return Full(1, ops.One);

        if (m > 1 && CanUseCpuFastPath<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Vector<T>(m);
            if (typeof(T) == typeof(double))
            {
                double xVal = Unsafe.As<T, double>(ref x);
                ref double nRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(nodes.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int j = 0; j < m; j++)
                {
                    double sj = Unsafe.Add(ref nRef, j);
                    double prod = 1.0;
                    for (int k = 0; k < m; k++)
                    {
                        if (k != j)
                        {
                            double sk = Unsafe.Add(ref nRef, k);
                            prod *= (xVal - sk) / (sj - sk);
                        }
                    }

                    Unsafe.Add(ref dRef, j) = prod;
                }
            }
            else
            {
                float xVal = Unsafe.As<T, float>(ref x);
                ref float nRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(nodes.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int j = 0; j < m; j++)
                {
                    float sj = Unsafe.Add(ref nRef, j);
                    float prod = 1.0f;
                    for (int k = 0; k < m; k++)
                    {
                        if (k != j)
                        {
                            float sk = Unsafe.Add(ref nRef, k);
                            prod *= (xVal - sk) / (sj - sk);
                        }
                    }

                    Unsafe.Add(ref dRef, j) = prod;
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;

        var square = new[] { m, m };
        // rows[j, k] = s_j, cols[j, k] = s_k.
        var rows = engine.TensorBroadcastTo(nodes.AsTensor().Reshape(new[] { m, 1 }), square);
        var cols = engine.TensorBroadcastTo(nodes.AsTensor().Reshape(new[] { 1, m }), square);
        var eye = engine.TensorEye<T>(m);
        var ones = Tensor<T>.CreateDefault(square, ops.One);
        // The k == j factor is excluded from the product: replace it with 1 in both numerator and denominator.
        var numerator = engine.TensorWhere(eye, ones, engine.ScalarMinusTensor(x, cols));
        var denominator = engine.TensorWhere(eye, ones, engine.TensorSubtract(rows, cols));
        var products = engine.TensorCumProd(engine.TensorDivide(numerator, denominator), 1);
        return engine.TensorSelect(products, 1, m - 1).ToVector();
    }

    /// <summary>
    /// The integrals of the Lagrange basis polynomials of <paramref name="nodes"/> over
    /// [<paramref name="from"/>, <paramref name="to"/>] (the linear multistep coefficients of
    /// k-diffusion / diffusers <c>get_lms_coefficient</c>). The basis has degree at most 3 for up to four
    /// nodes, so two-point Gauss-Legendre quadrature integrates it exactly.
    /// </summary>
    internal static Vector<T> IntegrateLagrangeBasis<T>(Vector<T> nodes, T from, T to)
    {
        int m = nodes.Length;
        if (m >= 1 && CanUseCpuFastPath<T>() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            const double InvSqrt3 = 0.57735026918962576450914878050196;
            var result = new Vector<T>(m);
            if (typeof(T) == typeof(double))
            {
                double fromD = Unsafe.As<T, double>(ref from);
                double toD = Unsafe.As<T, double>(ref to);
                double halfD = (toD - fromD) * 0.5;
                double midD = fromD + halfD;
                double offD = halfD * InvSqrt3;
                double xLow = midD - offD;
                double xHigh = midD + offD;
                ref double nRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(nodes.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int j = 0; j < m; j++)
                {
                    double sj = Unsafe.Add(ref nRef, j);
                    double pLow = 1.0;
                    double pHigh = 1.0;
                    for (int k = 0; k < m; k++)
                    {
                        if (k != j)
                        {
                            double sk = Unsafe.Add(ref nRef, k);
                            double invDen = 1.0 / (sj - sk);
                            pLow *= (xLow - sk) * invDen;
                            pHigh *= (xHigh - sk) * invDen;
                        }
                    }

                    Unsafe.Add(ref dRef, j) = (pLow + pHigh) * halfD;
                }
            }
            else
            {
                float fromF = Unsafe.As<T, float>(ref from);
                float toF = Unsafe.As<T, float>(ref to);
                float halfF = (toF - fromF) * 0.5f;
                float midF = fromF + halfF;
                float offF = halfF * (float)InvSqrt3;
                float xLow = midF - offF;
                float xHigh = midF + offF;
                ref float nRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(nodes.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int j = 0; j < m; j++)
                {
                    float sj = Unsafe.Add(ref nRef, j);
                    float pLow = 1.0f;
                    float pHigh = 1.0f;
                    for (int k = 0; k < m; k++)
                    {
                        if (k != j)
                        {
                            float sk = Unsafe.Add(ref nRef, k);
                            float invDen = 1.0f / (sj - sk);
                            pLow *= (xLow - sk) * invDen;
                            pHigh *= (xHigh - sk) * invDen;
                        }
                    }

                    Unsafe.Add(ref dRef, j) = (pLow + pHigh) * halfF;
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        T half = ops.Divide(ops.Subtract(to, from), ops.FromDouble(2.0));
        T mid = ops.Add(from, half);
        T offset = ops.Multiply(half, ops.FromDouble(1.0 / Math.Sqrt(3.0)));
        var atLow = LagrangeBasis(nodes, ops.Subtract(mid, offset));
        var atHigh = LagrangeBasis(nodes, ops.Add(mid, offset));
        return engine.Multiply(engine.Add(atLow, atHigh), half);
    }

    /// <summary>
    /// The weights b_i = c * integral over u in [-h, 0] of e^{c u} l_i(u) du, where l_i is the Lagrange basis
    /// polynomial of the node offsets u_i = lambda_i - lambda_t (at most four nodes). These are the stochastic
    /// Adams coefficients of SA-Solver (Xue et al., 2023) before the alpha_t factor, with c = 1 + tau^2; for
    /// tau = 0 and one node they reduce to the DPM-Solver++ first-order weight 1 - e^{-h}.
    /// </summary>
    /// <remarks>
    /// The rule integrates polynomials of degree below the node count exactly, so the weights solve the
    /// transposed Vandermonde system sum_i b_i u_i^k = c * J_k with the closed-form moments
    /// J_k = integral over [-h, 0] of u^k e^{c u} du.
    /// </remarks>
    internal static Vector<T> ExponentialAdamsCoefficients<T>(Vector<T> offsets, T h, T c)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int m = offsets.Length;
        if (m < 1 || m > 4)
            throw new ArgumentOutOfRangeException(nameof(offsets), "Between one and four nodes are supported.");

        // The moment recurrence J_{k+1} = ((-h)^{k+1} e^{-c h} - (k + 1) J_k) / c cancels catastrophically for
        // small c h (in Half J_2 even changes sign), so the moments and the Vandermonde solve run in double and
        // the weights are rounded to T once.
        double hd = ops.ToDouble(h);
        double cd = ops.ToDouble(c);
        double decay = Math.Exp(-cd * hd);
        double hDecay = hd * decay;
        double j0 = (1.0 - decay) / cd;
        double j1 = (hDecay - j0) / cd;
        double j2 = (-(hd * hDecay) - (2.0 * j1)) / cd;
        double j3 = ((hd * hd * hDecay) - (3.0 * j2)) / cd;
        if (typeof(T) == typeof(double) || typeof(T) == typeof(float))
        {
            Span<double> momentsSpan = stackalloc double[4];
            momentsSpan[0] = cd * j0;
            momentsSpan[1] = cd * j1;
            momentsSpan[2] = cd * j2;
            momentsSpan[3] = cd * j3;

            if (m > 1)
            {
                Span<double> nodeVals = stackalloc double[4];
                if (typeof(T) == typeof(double))
                {
                    ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(offsets.AsSpan()));
                    for (int i = 0; i < m; i++)
                        nodeVals[i] = Unsafe.Add(ref oRef, i);
                }
                else
                {
                    ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(offsets.AsSpan()));
                    for (int i = 0; i < m; i++)
                        nodeVals[i] = Unsafe.Add(ref oRef, i);
                }

                SolveTransposedVandermondeInPlace(nodeVals.Slice(0, m), momentsSpan.Slice(0, m));
            }

            var result = new Vector<T>(m);
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < m; i++)
                    Unsafe.Add(ref dRef, i) = momentsSpan[i];
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < m; i++)
                    Unsafe.Add(ref dRef, i) = (float)momentsSpan[i];
            }

            return result;
        }

        var moments = new Vector<double>(new[] { cd * j0, cd * j1, cd * j2, cd * j3 }).GetSubVector(0, m);
        var weights = m == 1 ? moments : SolveTransposedVandermondeInDouble(ToDoubleVector(offsets), moments);
        return weights.AsTensor().Cast<T>().ToVector();
    }

    /// <summary>
    /// Solves R w = <paramref name="rhs"/> for the transposed Vandermonde matrix R[k, i] = nodes_i^k (the
    /// <c>torch.linalg.solve(R, b)</c> systems of UniPC and the moment equations of the Adams weights).
    /// </summary>
    /// <remarks>
    /// The system is solved in double and the solution rounded to T once: Vandermonde systems of nearby nodes
    /// are ill-conditioned, and an inverse formed in a narrow T (Half) loses most of its digits.
    /// </remarks>
    internal static Vector<T> SolveTransposedVandermonde<T>(Vector<T> nodes, Vector<T> rhs)
    {
        int m = nodes.Length;
        if (m == 1)
            return rhs;

        if (m > 1 && m <= 64 && rhs.Length == m && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            Span<double> nodeVals = stackalloc double[m];
            Span<double> work = stackalloc double[m];
            if (typeof(T) == typeof(double))
            {
                ref double nRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(nodes.AsSpan()));
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rhs.AsSpan()));
                for (int i = 0; i < m; i++)
                {
                    nodeVals[i] = Unsafe.Add(ref nRef, i);
                    work[i] = Unsafe.Add(ref rRef, i);
                }
            }
            else
            {
                ref float nRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(nodes.AsSpan()));
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rhs.AsSpan()));
                for (int i = 0; i < m; i++)
                {
                    nodeVals[i] = Unsafe.Add(ref nRef, i);
                    work[i] = Unsafe.Add(ref rRef, i);
                }
            }

            SolveTransposedVandermondeInPlace(nodeVals, work);
            var result = new Vector<T>(m);
            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < m; i++)
                    Unsafe.Add(ref dRef, i) = work[i];
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < m; i++)
                    Unsafe.Add(ref dRef, i) = (float)work[i];
            }

            return result;
        }

        return SolveTransposedVandermondeInDouble(ToDoubleVector(nodes), ToDoubleVector(rhs))
            .AsTensor().Cast<T>().ToVector();
    }

    private static void SolveTransposedVandermondeInPlace(ReadOnlySpan<double> x, Span<double> w)
    {
        // Bjorck-Pereyra algorithm for R * w = b where R[k, i] = x[i]^k, in O(m^2) with zero allocations.
        int m = x.Length;
        for (int k = 0; k < m - 1; k++)
        {
            double xk = x[k];
            for (int i = m - 1; i > k; i--)
            {
                w[i] -= xk * w[i - 1];
            }
        }

        for (int k = m - 2; k >= 0; k--)
        {
            for (int i = k + 1; i < m; i++)
            {
                double gap = x[i] - x[i - k - 1];
                if (gap == 0.0)
                {
                    // Repeated nodes make the Vandermonde matrix singular; fail like the inverse-based solve.
                    throw new InvalidOperationException("Matrix is singular and cannot be inverted.");
                }

                w[i] /= gap;
            }

            for (int i = k; i < m - 1; i++)
            {
                w[i] -= w[i + 1];
            }
        }
    }

    private static Vector<double> ToDoubleVector<T>(Vector<T> values) => values.AsTensor().Cast<double>().ToVector();

    private static Vector<double> SolveTransposedVandermondeInDouble(Vector<double> nodes, Vector<double> rhs)
    {
        var engine = AiDotNetEngine.Current;
        int m = nodes.Length;
        if (m == 1)
            return rhs;

        // vandermonde[i, k] = nodes_i^k as the running product of [1, nodes_i, nodes_i, ...].
        var ones = Tensor<double>.CreateDefault(new[] { m, 1 }, 1.0);
        var repeated = engine.TensorBroadcastTo(nodes.AsTensor().Reshape(new[] { m, 1 }), new[] { m, m - 1 });
        var vandermonde = engine.TensorCumProd(engine.TensorConcatenate(new[] { ones, repeated }, 1), 1);
        var transposedInverse = engine.TensorTranspose(vandermonde).ToMatrix().Inverse();
        return transposedInverse.Multiply(rhs);
    }

    /// <summary>
    /// <paramref name="sample"/> + sum_j coefficients[j] * terms[j], with the terms stacked into one matrix
    /// product.
    /// </summary>
    internal static Vector<T> AddWeightedSum<T>(Vector<T> sample, Vector<T> coefficients, IReadOnlyList<Vector<T>> terms)
    {
        int m = coefficients.Length;
        if (CanUseCpuFastPath<T>() && terms.Count >= m && AllTermsMatch(sample.Length, m, terms)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            // Same order of operations as the stacked product below: the weighted terms are reduced first
            // (every coefficient, zero included, so 0 * Inf stays NaN) and the sample is added once at the end.
            int n = sample.Length;
            var result = new Vector<T>(n);
            if (n > 0)
            {
                if (typeof(T) == typeof(double))
                {
                    ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    var cSpan = coefficients.AsSpan();
                    for (int j = 0; j < m; j++)
                    {
                        T ct = cSpan[j];
                        double c = Unsafe.As<T, double>(ref ct);
                        ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(terms[j].AsSpan()));
                        for (int i = 0; i < n; i++)
                        {
                            Unsafe.Add(ref dRef, i) += c * Unsafe.Add(ref tRef, i);
                        }
                    }

                    ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sample.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dRef, i) = Unsafe.Add(ref sRef, i) + Unsafe.Add(ref dRef, i);
                    }
                }
                else
                {
                    ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                    var cSpan = coefficients.AsSpan();
                    for (int j = 0; j < m; j++)
                    {
                        T ct = cSpan[j];
                        float c = Unsafe.As<T, float>(ref ct);
                        ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(terms[j].AsSpan()));
                        for (int i = 0; i < n; i++)
                        {
                            Unsafe.Add(ref dRef, i) += c * Unsafe.Add(ref tRef, i);
                        }
                    }

                    ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sample.AsSpan()));
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref dRef, i) = Unsafe.Add(ref sRef, i) + Unsafe.Add(ref dRef, i);
                    }
                }
            }

            return result;
        }

        var engine = AiDotNetEngine.Current;
        var stacked = new Tensor<T>[m];
        for (int j = 0; j < m; j++)
            stacked[j] = terms[j].AsTensor();
        var matrix = engine.TensorStack(stacked, 0);
        var weighted = engine.TensorMatMul(coefficients.AsTensor().Reshape(new[] { 1, m }), matrix);
        return engine.Add(sample, weighted.Reshape(new[] { sample.Length }).ToVector());
    }

    /// <summary>
    /// True when each of the first <paramref name="count"/> terms has <paramref name="length"/> entries. A
    /// mismatch (a history vector from a step with a different sample size) takes the engine path, whose
    /// stack rejects it, instead of reading past the shorter vector.
    /// </summary>
    private static bool AllTermsMatch<T>(int length, int count, IReadOnlyList<Vector<T>> terms)
    {
        for (int j = 0; j < count; j++)
        {
            if (terms[j].Length != length)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// The continuous flow time of a training timestep, t = timestep / (trainTimesteps - 1), so the
    /// last training timestep is pure noise (t = 1) and timestep 0 is clean data (t = 0).
    /// </summary>
    internal static double FlowTime(int timestep, int trainTimesteps)
        => trainTimesteps > 1 ? (double)timestep / (trainTimesteps - 1) : 0.0;

    /// <summary>
    /// The flow time between <paramref name="timestep"/> and the next timestep of the schedule (t = 0 after
    /// the last one), i.e. the Euler step size of the probability-flow ODE dx/dt = v. Returns
    /// <paramref name="fallback"/> when the timestep is not part of the schedule.
    /// </summary>
    internal static double FlowStepSize(int[] timesteps, int timestep, int trainTimesteps, double fallback)
    {
        int index = Array.IndexOf(timesteps, timestep);
        if (index < 0)
            return fallback;
        double next = index + 1 < timesteps.Length ? FlowTime(timesteps[index + 1], trainTimesteps) : 0.0;
        return FlowTime(timestep, trainTimesteps) - next;
    }

    /// <summary>
    /// The initial-noise scale of a k-diffusion sigma-space schedule: sigma_max, the first entry of the
    /// (decreasing) sigma table, as diffusers' <c>init_noise_sigma</c> with trailing or linspace spacing, and
    /// sqrt(sigma_max^2 + 1) with leading spacing (diffusers' Euler-family rule).
    /// </summary>
    internal static T SigmaSpaceInitialNoiseSigma<T>(Vector<T>? sigmas, AiDotNet.Enums.TimestepSpacing spacing = AiDotNet.Enums.TimestepSpacing.Trailing)
    {
        if (sigmas is not { Length: > 1 })
            throw new InvalidOperationException("Call SetTimesteps() before requesting the initial noise scale.");
        if (spacing != AiDotNet.Enums.TimestepSpacing.Leading) return sigmas[0];
        var ops = MathHelper.GetNumericOperations<T>();
        double max = ops.ToDouble(sigmas[0]);
        return ops.FromDouble(Math.Sqrt((max * max) + 1.0));
    }

    /// <summary>
    /// The denoiser input of a sigma-space sample, sample / sqrt(sigma^2 + 1) = sqrt(alpha_cumprod) x_sigma,
    /// as diffusers' <c>scale_model_input</c> for the Euler, LMS and Heun schedulers.
    /// </summary>
    /// <param name="sample">The evolving sigma-space sample; it is not mutated.</param>
    /// <param name="sigmas">The scheduler's sigma table, or null before <c>SetTimesteps</c>.</param>
    /// <param name="timestep">The timestep the denoiser is evaluated at.</param>
    /// <param name="trainTimesteps">The number of training timesteps (the valid timestep range).</param>
    /// <param name="sigmaIndex">Maps the timestep to its index in <paramref name="sigmas"/>.</param>
    internal static Tensor<T> ScaleSigmaSpaceModelInput<T>(Tensor<T> sample, Vector<T>? sigmas, int timestep,
        int trainTimesteps, Func<int, int> sigmaIndex)
    {
        if (sample is null) throw new ArgumentNullException(nameof(sample));
        if (sigmas is null)
            throw new InvalidOperationException("Call SetTimesteps() before scaling the model input.");
        if (timestep < 0 || timestep >= trainTimesteps)
            throw new ArgumentOutOfRangeException(nameof(timestep));
        var ops = MathHelper.GetNumericOperations<T>();
        T sigma = sigmas[sigmaIndex(timestep)];
        T denominator = ops.Sqrt(ops.Add(ops.Multiply(sigma, sigma), ops.One));
        return AiDotNetEngine.Current.TensorMultiplyScalar(sample, ops.Divide(ops.One, denominator));
    }

    internal static bool CanUseFusedLinearCombine<T>()
        => CanUseCpuFastPath<T>() && (typeof(T) == typeof(float) || typeof(T) == typeof(double));

    /// <summary>
    /// Fused single-pass <c>ca * a + cb * b</c> with a single output allocation on the CPU fast path.
    /// </summary>
    internal static Vector<T> LinearCombine2<T>(Vector<T> a, T ca, Vector<T> b, T cb)
    {
        int n = a.Length;
        if (b.Length == n && CanUseFusedLinearCombine<T>())
        {
            var result = new Vector<T>(n);
            if (n > 0)
            {
                LinearCombine2Into(a.AsSpan(), ca, b.AsSpan(), cb, result.AsWritableSpan());
            }
            return result;
        }

        var engine = AiDotNetEngine.Current;
        return engine.Add(engine.Multiply(a, ca), engine.Multiply(b, cb));
    }

    /// <summary>
    /// Zero-allocation in-place <c>dst[i] = ca * a[i] + cb * b[i]</c> for float/double spans.
    /// </summary>
    internal static void LinearCombine2Into<T>(ReadOnlySpan<T> a, T ca, ReadOnlySpan<T> b, T cb, Span<T> dst)
    {
        int n = dst.Length;
        if (n == 0) return;

        if (typeof(T) == typeof(float))
        {
            float c0 = Unsafe.As<T, float>(ref ca);
            float c1 = Unsafe.As<T, float>(ref cb);
            ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a));
            ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b));
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
            {
                int vecSize = System.Numerics.Vector<float>.Count;
                var vc0 = new System.Numerics.Vector<float>(c0);
                var vc1 = new System.Numerics.Vector<float>(c1);
                int limit = n - vecSize;
                for (; i <= limit; i += vecSize)
                {
                    var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref aRef, i)));
                    var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, i)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, i)), (va * vc0) + (vb * vc1));
                }
            }
            for (; i < n; i++)
            {
                Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) * c0 + Unsafe.Add(ref bRef, i) * c1;
            }
        }
        else
        {
            double c0 = Unsafe.As<T, double>(ref ca);
            double c1 = Unsafe.As<T, double>(ref cb);
            ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a));
            ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b));
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dst));
            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
            {
                int vecSize = System.Numerics.Vector<double>.Count;
                var vc0 = new System.Numerics.Vector<double>(c0);
                var vc1 = new System.Numerics.Vector<double>(c1);
                int limit = n - vecSize;
                for (; i <= limit; i += vecSize)
                {
                    var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref aRef, i)));
                    var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bRef, i)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, i)), (va * vc0) + (vb * vc1));
                }
            }
            for (; i < n; i++)
            {
                Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) * c0 + Unsafe.Add(ref bRef, i) * c1;
            }
        }
    }

    /// <summary>
    /// Fused single-pass <c>ca * a + cb * b + cc * c</c> with a single output allocation on the CPU fast path.
    /// </summary>
    internal static Vector<T> LinearCombine3<T>(Vector<T> a, T ca, Vector<T> b, T cb, Vector<T> c, T cc)
    {
        int n = a.Length;
        if (b.Length == n && c.Length == n && CanUseFusedLinearCombine<T>())
        {
            var result = new Vector<T>(n);
            if (n == 0) return result;

            if (typeof(T) == typeof(float))
            {
                float c0 = Unsafe.As<T, float>(ref ca);
                float c1 = Unsafe.As<T, float>(ref cb);
                float c2 = Unsafe.As<T, float>(ref cc);
                ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(c.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                int i = 0;
                if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
                {
                    int vecSize = System.Numerics.Vector<float>.Count;
                    var vc0 = new System.Numerics.Vector<float>(c0);
                    var vc1 = new System.Numerics.Vector<float>(c1);
                    var vc2 = new System.Numerics.Vector<float>(c2);
                    int limit = n - vecSize;
                    for (; i <= limit; i += vecSize)
                    {
                        var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref aRef, i)));
                        var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, i)));
                        var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, i)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, i)), (va * vc0) + (vb * vc1) + (vc * vc2));
                    }
                }
                for (; i < n; i++)
                {
                    Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) * c0 + Unsafe.Add(ref bRef, i) * c1 + Unsafe.Add(ref cRef, i) * c2;
                }
            }
            else
            {
                double c0 = Unsafe.As<T, double>(ref ca);
                double c1 = Unsafe.As<T, double>(ref cb);
                double c2 = Unsafe.As<T, double>(ref cc);
                ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(c.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                int i = 0;
                if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
                {
                    int vecSize = System.Numerics.Vector<double>.Count;
                    var vc0 = new System.Numerics.Vector<double>(c0);
                    var vc1 = new System.Numerics.Vector<double>(c1);
                    var vc2 = new System.Numerics.Vector<double>(c2);
                    int limit = n - vecSize;
                    for (; i <= limit; i += vecSize)
                    {
                        var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref aRef, i)));
                        var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bRef, i)));
                        var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, i)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, i)), (va * vc0) + (vb * vc1) + (vc * vc2));
                    }
                }
                for (; i < n; i++)
                {
                    Unsafe.Add(ref dRef, i) = Unsafe.Add(ref aRef, i) * c0 + Unsafe.Add(ref bRef, i) * c1 + Unsafe.Add(ref cRef, i) * c2;
                }
            }
            return result;
        }

        var engine = AiDotNetEngine.Current;
        return engine.Add(engine.Add(engine.Multiply(a, ca), engine.Multiply(b, cb)), engine.Multiply(c, cc));
    }

    /// <summary>
    /// Fused single-pass <c>ca * a + cb * b + cc * c + cd * d</c> with a single output allocation on the CPU fast path.
    /// </summary>
    internal static Vector<T> LinearCombine4<T>(Vector<T> a, T ca, Vector<T> b, T cb, Vector<T> c, T cc, Vector<T> d, T cd)
    {
        int n = a.Length;
        if (b.Length == n && c.Length == n && d.Length == n && CanUseFusedLinearCombine<T>())
        {
            var result = new Vector<T>(n);
            if (n == 0) return result;

            if (typeof(T) == typeof(float))
            {
                float c0 = Unsafe.As<T, float>(ref ca);
                float c1 = Unsafe.As<T, float>(ref cb);
                float c2 = Unsafe.As<T, float>(ref cc);
                float c3 = Unsafe.As<T, float>(ref cd);
                ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(c.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(d.AsSpan()));
                ref float oRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                int i = 0;
                if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
                {
                    int vecSize = System.Numerics.Vector<float>.Count;
                    var vc0 = new System.Numerics.Vector<float>(c0);
                    var vc1 = new System.Numerics.Vector<float>(c1);
                    var vc2 = new System.Numerics.Vector<float>(c2);
                    var vc3 = new System.Numerics.Vector<float>(c3);
                    int limit = n - vecSize;
                    for (; i <= limit; i += vecSize)
                    {
                        var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref aRef, i)));
                        var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, i)));
                        var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, i)));
                        var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dRef, i)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref oRef, i)), (va * vc0) + (vb * vc1) + (vc * vc2) + (vd * vc3));
                    }
                }
                for (; i < n; i++)
                {
                    Unsafe.Add(ref oRef, i) = Unsafe.Add(ref aRef, i) * c0 + Unsafe.Add(ref bRef, i) * c1 + Unsafe.Add(ref cRef, i) * c2 + Unsafe.Add(ref dRef, i) * c3;
                }
            }
            else
            {
                double c0 = Unsafe.As<T, double>(ref ca);
                double c1 = Unsafe.As<T, double>(ref cb);
                double c2 = Unsafe.As<T, double>(ref cc);
                double c3 = Unsafe.As<T, double>(ref cd);
                ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
                ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(c.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(d.AsSpan()));
                ref double oRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                int i = 0;
                if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
                {
                    int vecSize = System.Numerics.Vector<double>.Count;
                    var vc0 = new System.Numerics.Vector<double>(c0);
                    var vc1 = new System.Numerics.Vector<double>(c1);
                    var vc2 = new System.Numerics.Vector<double>(c2);
                    var vc3 = new System.Numerics.Vector<double>(c3);
                    int limit = n - vecSize;
                    for (; i <= limit; i += vecSize)
                    {
                        var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref aRef, i)));
                        var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bRef, i)));
                        var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, i)));
                        var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dRef, i)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref oRef, i)), (va * vc0) + (vb * vc1) + (vc * vc2) + (vd * vc3));
                    }
                }
                for (; i < n; i++)
                {
                    Unsafe.Add(ref oRef, i) = Unsafe.Add(ref aRef, i) * c0 + Unsafe.Add(ref bRef, i) * c1 + Unsafe.Add(ref cRef, i) * c2 + Unsafe.Add(ref dRef, i) * c3;
                }
            }
            return result;
        }

        var engine = AiDotNetEngine.Current;
        return engine.Add(
            engine.Add(engine.Multiply(a, ca), engine.Multiply(b, cb)),
            engine.Add(engine.Multiply(c, cc), engine.Multiply(d, cd)));
    }

    /// <summary>
    /// Fused zero-intermediate-allocation batched forward diffusion for float/double tensors.
    /// </summary>
    internal static void AddNoiseBatchedFast<T>(
        Vector<T> alphasCumprod,
        ReadOnlySpan<T> cleanSpan,
        ReadOnlySpan<T> noiseSpan,
        Span<T> resultSpan,
        int[] timesteps,
        int perElement)
    {
        int tableLen = alphasCumprod.Length;
        int batchSize = timesteps.Length;
        ReadOnlySpan<T> alphaSpan = alphasCumprod.AsSpan();

        if (typeof(T) == typeof(float))
        {
            ref float alphaRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(alphaSpan));
            for (int b = 0; b < batchSize; b++)
            {
                int ts = timesteps[b];
                if ((uint)ts >= (uint)tableLen)
                    throw new ArgumentOutOfRangeException(nameof(timesteps));

                float a = Unsafe.Add(ref alphaRef, ts);
                float c0 = (float)Math.Sqrt(a);
                float c1 = (float)Math.Sqrt(1.0f - a);
                int offset = b * perElement;
                LinearCombine2Into(
                    cleanSpan.Slice(offset, perElement), Unsafe.As<float, T>(ref c0),
                    noiseSpan.Slice(offset, perElement), Unsafe.As<float, T>(ref c1),
                    resultSpan.Slice(offset, perElement));
            }
        }
        else
        {
            ref double alphaRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(alphaSpan));
            for (int b = 0; b < batchSize; b++)
            {
                int ts = timesteps[b];
                if ((uint)ts >= (uint)tableLen)
                    throw new ArgumentOutOfRangeException(nameof(timesteps));

                double a = Unsafe.Add(ref alphaRef, ts);
                double c0 = Math.Sqrt(a);
                double c1 = Math.Sqrt(1.0 - a);
                int offset = b * perElement;
                LinearCombine2Into(
                    cleanSpan.Slice(offset, perElement), Unsafe.As<double, T>(ref c0),
                    noiseSpan.Slice(offset, perElement), Unsafe.As<double, T>(ref c1),
                    resultSpan.Slice(offset, perElement));
            }
        }
    }
}
