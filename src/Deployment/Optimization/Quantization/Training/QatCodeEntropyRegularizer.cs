using AiDotNet.Helpers;

namespace AiDotNet.Deployment.Optimization.Quantization.Training;

/// <summary>
/// Differentiable discrete code-entropy regularizer and soft-to-hard annealing schedule helpers
/// for Quantization-Aware Training (QAT).
/// </summary>
/// <remarks>
/// <para>
/// Low-bit QAT can suffer from codebook collapse where most weights concentrate into a few central
/// quantization bins, wasting representable information capacity. This helper computes a smooth,
/// differentiable soft-assignment marginal distribution over the discrete quantization grid and
/// minimizes its KL divergence from the uniform distribution (<c>H_max - H(p_bar)</c>), along with
/// exact analytical weight gradients.
/// </para>
/// </remarks>
internal static class QatCodeEntropyRegularizer
{
    private const double EntropyEpsilon = 1e-12;
    private const int MaxDirectGridLevels = 256;
    private static readonly double InvLn2 = 1.0 / Math.Log(2.0);

    /// <summary>
    /// Result of evaluating the differentiable discrete code-entropy regularization objective.
    /// </summary>
    internal readonly struct CodeEntropyResult
    {
        internal CodeEntropyResult(
            double loss,
            double entropyBits,
            double maxEntropyBits,
            double[] marginalProbabilities,
            double[] gradient)
        {
            Loss = loss;
            EntropyBits = entropyBits;
            MaxEntropyBits = maxEntropyBits;
            MarginalProbabilities = marginalProbabilities;
            Gradient = gradient;
        }

        /// <summary>
        /// Regularization loss <c>H_max - H(p_bar)</c> in nats (non-negative; 0 for uniform code usage).
        /// </summary>
        internal double Loss { get; }

        /// <summary>
        /// Soft marginal code entropy in bits.
        /// </summary>
        internal double EntropyBits { get; }

        /// <summary>
        /// Maximum possible entropy <c>log2(K)</c> in bits for the active grid size <c>K</c>.
        /// </summary>
        internal double MaxEntropyBits { get; }

        /// <summary>
        /// Normalized soft code entropy in <c>[0, 1]</c>.
        /// </summary>
        internal double NormalizedEntropy => MaxEntropyBits > 0.0 ? MathHelper.Clamp(EntropyBits / MaxEntropyBits, 0.0, 1.0) : 0.0;

        /// <summary>
        /// Marginal soft assignment probability for each discrete code level.
        /// </summary>
        internal double[] MarginalProbabilities { get; }

        /// <summary>
        /// Exact analytical gradient <c>d(Loss)/dw_i</c> with respect to each continuous weight.
        /// </summary>
        internal double[] Gradient { get; }
    }

    /// <summary>
    /// Computes the soft-to-hard QAT annealing hardness factor <c>alpha in [0, 1]</c>.
    /// </summary>
    /// <param name="currentStep">Current optimization step (0-indexed).</param>
    /// <param name="totalSteps">Total annealing steps. If <c>&lt;= 0</c>, returns <c>1.0</c>.</param>
    /// <param name="useCosineSchedule">
    /// When <c>true</c>, uses cosine annealing <c>0.5 * (1 - cos(pi * progress))</c>;
    /// otherwise uses linear annealing <c>progress</c>.
    /// </param>
    /// <returns>Annealing hardness <c>alpha</c> in <c>[0.0, 1.0]</c>.</returns>
    internal static double ComputeAnnealingAlpha(int currentStep, int totalSteps, bool useCosineSchedule = true)
    {
        if (totalSteps <= 0)
        {
            return 1.0;
        }

        double progress = MathHelper.Clamp((double)currentStep / totalSteps, 0.0, 1.0);
        if (!useCosineSchedule)
        {
            return progress;
        }

        return 0.5 * (1.0 - Math.Cos(Math.PI * progress));
    }

    /// <summary>
    /// Computes the differentiable discrete code-entropy regularization loss
    /// <c>L_ent = ln(K) - H(p_bar)</c> and its exact analytical gradient with respect to <paramref name="weights"/>.
    /// </summary>
    /// <param name="weights">Continuous shadow weights.</param>
    /// <param name="scale">Positive quantization step size.</param>
    /// <param name="zeroPoint">Quantization zero-point.</param>
    /// <param name="qMin">Minimum discrete integer code.</param>
    /// <param name="qMax">Maximum discrete integer code.</param>
    /// <param name="temperature">Positive Gaussian kernel temperature in code units (default: 0.5).</param>
    /// <returns>The code-entropy loss, entropy metrics, marginal code probabilities, and exact weight gradient.</returns>
    internal static CodeEntropyResult ComputeLossAndGradient(
        double[] weights,
        double scale,
        int zeroPoint,
        double qMin,
        double qMax,
        double temperature = 0.5)
    {
        if (double.IsNaN(temperature) || double.IsInfinity(temperature) || temperature < MinTemperature)
        {
            throw new ArgumentOutOfRangeException(nameof(temperature), temperature,
                $"Entropy temperature must be finite and at least {MinTemperature} code units: below that the Gaussian " +
                "soft assignment is numerically a hard rounding, whose gradient is zero or non-finite.");
        }

        if (double.IsNaN(scale) || double.IsInfinity(scale) || scale <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(scale), scale, "Quantization scale must be positive and finite.");
        }

        int n = weights.Length;
        double span = qMax - qMin;
        if (n == 0 || span <= 0.0)
        {
            return new CodeEntropyResult(0.0, 0.0, 0.0, Array.Empty<double>(), new double[n]);
        }

        double[] centers = BuildCodeCenters(qMin, qMax);
        int k = centers.Length;
        double invTauSq = 1.0 / (temperature * temperature);

        // Scratch is one row of soft assignments (k code centers), whatever the layer size: pass 1 accumulates the
        // marginals row by row, and pass 2 recomputes each row to form its weight gradient.
        var row = new double[k];
        var marginal = new double[k];

        // Pass 1: marginal probabilities p_bar[c] = mean_i r[i, c].
        for (int i = 0; i < n; i++)
        {
            ComputeSoftAssignmentRow(weights[i], scale, zeroPoint, qMin, qMax, centers, temperature, row, out _, out _);
            for (int c = 0; c < k; c++)
            {
                marginal[c] += row[c];
            }
        }

        double invN = 1.0 / n;
        double entropyNats = 0.0;
        var dLossDp = new double[k];
        for (int c = 0; c < k; c++)
        {
            double p = marginal[c] * invN;
            marginal[c] = p;
            double pSafe = p + EntropyEpsilon;
            entropyNats -= p * Math.Log(pSafe);
            // Exact derivative of sum_c p_c * ln(p_c + eps) wrt p_c:
            dLossDp[c] = Math.Log(pSafe) + (p / pSafe);
        }

        double maxEntropyNats = Math.Log(k);
        double loss = Math.Max(0.0, maxEntropyNats - entropyNats);
        double entropyBits = Math.Max(0.0, entropyNats * InvLn2);
        double maxEntropyBits = maxEntropyNats * InvLn2;

        // Pass 2: exact analytical gradient dL/dw_i = (1 / (s * N * tau^2)) * sum_c r_{i,c} (a_c - a_bar_i) (c - u_i).
        var gradient = new double[n];
        double gradFactor = invN * invTauSq / scale;
        for (int i = 0; i < n; i++)
        {
            ComputeSoftAssignmentRow(weights[i], scale, zeroPoint, qMin, qMax, centers, temperature, row, out double u, out bool inRange);
            if (!inRange)
            {
                gradient[i] = 0.0;
                continue;
            }

            double meanA = 0.0;
            for (int c = 0; c < k; c++)
            {
                meanA += row[c] * dLossDp[c];
            }

            double cov = 0.0;
            for (int c = 0; c < k; c++)
            {
                cov += row[c] * (dLossDp[c] - meanA) * (centers[c] - u);
            }

            gradient[i] = cov * gradFactor;
        }

        return new CodeEntropyResult(loss, entropyBits, maxEntropyBits, marginal, gradient);
    }

    /// <summary>
    /// Smallest supported Gaussian kernel temperature, in code units. At this temperature the kernel already assigns
    /// a weight half a code away from its nearest center a probability below <c>exp(-1.25e5)</c>, which is zero in
    /// double precision, so smaller temperatures only push <c>1 / tau^2</c> toward overflow.
    /// </summary>
    internal const double MinTemperature = 1e-3;

    /// <summary>
    /// Writes the soft assignment <c>r[c] = softmax_c(-(u - center_c)^2 / (2 tau^2))</c> of one weight into
    /// <paramref name="row"/>, with <c>u</c> the weight's code coordinate clamped to <c>[qMin, qMax]</c>.
    /// </summary>
    private static void ComputeSoftAssignmentRow(
        double weight,
        double scale,
        int zeroPoint,
        double qMin,
        double qMax,
        double[] centers,
        double temperature,
        double[] row,
        out double u,
        out bool inRange)
    {
        int k = centers.Length;
        double rawU = weight / scale + zeroPoint;
        inRange = rawU > qMin && rawU < qMax;
        u = MathHelper.Clamp(rawU, qMin, qMax);

        // Logits are formed from the distance in temperature units, so no 0 * infinity term can arise.
        double maxLogit = double.NegativeInfinity;
        for (int c = 0; c < k; c++)
        {
            double z = (u - centers[c]) / temperature;
            double logit = -0.5 * z * z;
            row[c] = logit;
            if (logit > maxLogit)
            {
                maxLogit = logit;
            }
        }

        double sumExp = 0.0;
        for (int c = 0; c < k; c++)
        {
            double e = Math.Exp(row[c] - maxLogit);
            row[c] = e;
            sumExp += e;
        }

        double invSumExp = sumExp > 0.0 ? 1.0 / sumExp : 1.0 / k;
        for (int c = 0; c < k; c++)
        {
            row[c] *= invSumExp;
        }
    }

    /// <summary>
    /// Computes the hard discrete Shannon entropy (in bits) of quantized integer codes for <paramref name="weights"/>.
    /// </summary>
    internal static double ComputeDiscreteEntropyBits(
        double[] weights,
        double scale,
        int zeroPoint,
        double qMin,
        double qMax)
    {
        int n = weights.Length;
        if (n == 0 || scale <= 0.0 || qMax <= qMin)
        {
            return 0.0;
        }

        var counts = new Dictionary<long, int>();
        for (int i = 0; i < n; i++)
        {
            long code = (long)MathHelper.Clamp(Math.Round(weights[i] / scale) + zeroPoint, qMin, qMax);
            counts[code] = counts.TryGetValue(code, out int existing) ? existing + 1 : 1;
        }

        double entropyBits = 0.0;
        double invN = 1.0 / n;
        foreach (int count in counts.Values)
        {
            if (count > 0)
            {
                double p = count * invN;
                entropyBits -= p * Math.Log(p) * InvLn2;
            }
        }

        return Math.Max(0.0, entropyBits);
    }

    private static double[] BuildCodeCenters(double qMin, double qMax)
    {
        long exactCount = (long)Math.Round(qMax - qMin) + 1;
        if (exactCount <= MaxDirectGridLevels)
        {
            int k = (int)exactCount;
            var centers = new double[k];
            for (int c = 0; c < k; c++)
            {
                centers[c] = qMin + c;
            }
            return centers;
        }

        var binned = new double[MaxDirectGridLevels];
        double step = (qMax - qMin) / (MaxDirectGridLevels - 1);
        for (int c = 0; c < MaxDirectGridLevels; c++)
        {
            binned[c] = qMin + c * step;
        }
        return binned;
    }
}
