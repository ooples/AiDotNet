using AiDotNet.Extensions;

namespace AiDotNet.Diffusion.Schedulers;

/// <summary>
/// Whole-vector helpers shared by the diffusion schedulers (sigma tables, flow time steps and
/// linear multistep coefficients), expressed with engine operations.
/// </summary>
internal static class SchedulerTensorOps
{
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

        return engine.Subtract(engine.Multiply(sample, sampleScale), engine.Multiply(modelOutput, outputScale));
    }

    /// <summary>
    /// The values L_j(x) = prod_{k != j} (x - s_k) / (s_j - s_k) of the Lagrange basis polynomials
    /// of the (distinct) <paramref name="nodes"/> s at the point <paramref name="x"/>.
    /// </summary>
    internal static Vector<T> LagrangeBasis<T>(Vector<T> nodes, T x)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int m = nodes.Length;
        if (m == 1)
            return Full(1, ops.One);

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
        if (nodes.Length == 1)
            return rhs;
        return SolveTransposedVandermondeInDouble(ToDoubleVector(nodes), ToDoubleVector(rhs))
            .AsTensor().Cast<T>().ToVector();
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
        var engine = AiDotNetEngine.Current;
        int m = coefficients.Length;
        var stacked = new Tensor<T>[m];
        for (int j = 0; j < m; j++)
            stacked[j] = terms[j].AsTensor();
        var matrix = engine.TensorStack(stacked, 0);
        var weighted = engine.TensorMatMul(coefficients.AsTensor().Reshape(new[] { 1, m }), matrix);
        return engine.Add(sample, weighted.Reshape(new[] { sample.Length }).ToVector());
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
}
