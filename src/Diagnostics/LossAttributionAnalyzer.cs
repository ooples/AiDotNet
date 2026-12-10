using System.Globalization;
using System.Runtime.InteropServices;

namespace AiDotNet.Diagnostics;

/// <summary>
/// Measured loss-attribution primitives that work on arbitrary weights and evaluation data: exact FP16 stored-bit
/// entropy, per-token NLL, the unclipped information stored about the targets, logit-temperature refitting, FP16
/// bit-plane sensitivity and NLL stratification.
/// </summary>
/// <remarks>
/// <para>
/// Logits are row-major <c>[rows, V]</c> with one target class per row. The per-token NLL is
/// <c>-log_softmax(beta * logits)[target]</c> in nats, with inverse temperature <c>beta = 1</c> unless stated.
/// </para>
/// <para>
/// The same routines produce <see cref="LossAttributionReport"/> at the end of training when
/// <see cref="Deployment.Configuration.ProfilingConfig.EnableLossAttribution"/> or
/// <see cref="Deployment.Configuration.ProfilingConfig.EnableWeightBitEntropy"/> is set.
/// </para>
/// </remarks>
public static class LossAttributionAnalyzer
{
    private const int HalfPatterns = 1 << 16;
    private const double MaxInverseTemperature = 64.0;
    private static readonly double Ln2 = Math.Log(2.0);

    /// <summary>
    /// Rounds each weight to IEEE half precision and computes the exact empirical entropy of the resulting 16-bit
    /// words, with the Miller-Madow correction and the sign / exponent / mantissa field entropies.
    /// </summary>
    /// <param name="name">The tensor name recorded in the result.</param>
    /// <param name="weights">The weights.</param>
    /// <returns>The entropy measurement.</returns>
    public static WeightBitEntropy ComputeWeightBitEntropy(string name, ReadOnlySpan<float> weights)
    {
        var bits = new ushort[weights.Length];
        for (int i = 0; i < weights.Length; i++)
        {
            bits[i] = HalfBits.FromSingle(weights[i]);
        }

        return ComputeHalfBitEntropy(name, bits);
    }

    /// <summary>
    /// Computes the exact empirical entropy of IEEE half-precision bit patterns, with the Miller-Madow correction and
    /// the sign / exponent / mantissa field entropies.
    /// </summary>
    /// <param name="name">The tensor name recorded in the result.</param>
    /// <param name="halfBits">The 16-bit FP16 words.</param>
    /// <returns>The entropy measurement.</returns>
    public static WeightBitEntropy ComputeHalfBitEntropy(string name, ReadOnlySpan<ushort> halfBits)
    {
        long n = halfBits.Length;
        if (n == 0)
        {
            return new WeightBitEntropy { Name = name ?? string.Empty };
        }

        var words = new long[HalfPatterns];
        var sign = new long[2];
        var exponent = new long[32];
        var mantissa = new long[1024];
        for (int i = 0; i < halfBits.Length; i++)
        {
            int h = halfBits[i];
            words[h]++;
            sign[h >> 15]++;
            exponent[(h >> 10) & 0x1F]++;
            mantissa[h & 0x3FF]++;
        }

        int distinct = 0;
        for (int i = 0; i < words.Length; i++)
        {
            if (words[i] > 0) distinct++;
        }

        double plugIn = PlugInEntropyBits(words, n);
        return new WeightBitEntropy
        {
            Name = name ?? string.Empty,
            ParameterCount = n,
            DistinctPatterns = distinct,
            PlugInEntropyBits = plugIn,
            MillerMadowEntropyBits = plugIn + (distinct - 1) / (2.0 * n * Ln2),
            SampleSizeBoundBits = Math.Log(n) / Ln2,
            SignEntropyBits = PlugInEntropyBits(sign, n),
            ExponentEntropyBits = PlugInEntropyBits(exponent, n),
            MantissaEntropyBits = PlugInEntropyBits(mantissa, n),
        };
    }

    /// <summary>Computes the per-token NLL <c>-log_softmax(logits)[target]</c> in nats.</summary>
    /// <param name="logits">Row-major <c>[targets.Length, vocabularySize]</c> logits.</param>
    /// <param name="vocabularySize">The number of classes <c>V</c>.</param>
    /// <param name="targets">One target class per row, in <c>[0, V)</c>.</param>
    /// <returns>The per-token NLL in nats.</returns>
    public static double[] ComputeTokenNll(ReadOnlySpan<float> logits, int vocabularySize, ReadOnlySpan<int> targets)
    {
        ValidateLogits(logits, vocabularySize, targets);
        var nll = new double[targets.Length];
        for (int r = 0; r < targets.Length; r++)
        {
            nll[r] = RowNll(logits.Slice(r * vocabularySize, vocabularySize), targets[r], 1.0);
        }

        return nll;
    }

    /// <summary>
    /// Summarizes per-token NLL into the mean NLL and the unclipped information stored about the targets,
    /// <c>sum(log2 V - NLL / ln 2)</c> bits.
    /// </summary>
    /// <param name="tokenNllNats">The per-token NLL in nats.</param>
    /// <param name="vocabularySize">The number of classes <c>V</c> (at least 2).</param>
    /// <returns>The summary.</returns>
    public static TokenNllSummary SummarizeTokenNll(ReadOnlySpan<double> tokenNllNats, int vocabularySize)
    {
        if (vocabularySize < 2)
            throw new ArgumentOutOfRangeException(nameof(vocabularySize), "A categorical output needs at least 2 classes.");
        double log2V = Math.Log(vocabularySize) / Ln2;
        double total = 0.0;
        for (int i = 0; i < tokenNllNats.Length; i++) total += tokenNllNats[i];
        long count = tokenNllNats.Length;
        double information = count * log2V - total / Ln2;
        return new TokenNllSummary
        {
            ScoredTokens = count,
            VocabularySize = vocabularySize,
            TotalNllNats = total,
            MeanNllNats = count > 0 ? total / count : 0.0,
            UniformBitsPerToken = log2V,
            StoredInformationBits = information,
            StoredInformationBitsPerToken = count > 0 ? information / count : 0.0,
        };
    }

    /// <summary>
    /// Refits a single scalar inverse temperature <c>beta</c> that minimizes the mean NLL of
    /// <c>beta * logits</c>, by golden-section search on <c>[0, 64]</c>.
    /// </summary>
    /// <remarks>
    /// The mean NLL <c>mean(logsumexp(beta * z) - beta * z[target])</c> is convex in <c>beta</c>, so the search finds
    /// the minimum over the interval. <c>beta = 0</c> (the uniform predictor, NLL <c>ln V</c>) is always a candidate.
    /// </remarks>
    /// <param name="logits">Row-major <c>[targets.Length, vocabularySize]</c> logits.</param>
    /// <param name="vocabularySize">The number of classes <c>V</c>.</param>
    /// <param name="targets">One target class per row.</param>
    /// <param name="refitMeanNllNats">The mean NLL at the refit inverse temperature.</param>
    /// <returns>The refit inverse temperature.</returns>
    public static double FitInverseTemperature(ReadOnlySpan<float> logits, int vocabularySize, ReadOnlySpan<int> targets, out double refitMeanNllNats)
    {
        ValidateLogits(logits, vocabularySize, targets);
        double invPhi = (Math.Sqrt(5.0) - 1.0) / 2.0;
        double a = 0.0, b = MaxInverseTemperature;
        double c = b - invPhi * (b - a), d = a + invPhi * (b - a);
        double fc = MeanNll(logits, vocabularySize, targets, c), fd = MeanNll(logits, vocabularySize, targets, d);
        for (int iter = 0; iter < 200 && b - a > 1e-9; iter++)
        {
            if (double.IsNaN(fc) || double.IsNaN(fd))
            {
                refitMeanNllNats = double.NaN;
                return double.NaN;
            }

            if (fc <= fd)
            {
                b = d; d = c; fd = fc;
                c = b - invPhi * (b - a);
                fc = MeanNll(logits, vocabularySize, targets, c);
            }
            else
            {
                a = c; c = d; fc = fd;
                d = a + invPhi * (b - a);
                fd = MeanNll(logits, vocabularySize, targets, d);
            }
        }

        double beta = (a + b) / 2.0;
        double best = MeanNll(logits, vocabularySize, targets, beta);
        double uniform = Math.Log(vocabularySize);
        if (double.IsNaN(best))
        {
            refitMeanNllNats = double.NaN;
            return double.NaN;
        }

        if (uniform < best)
        {
            refitMeanNllNats = uniform;
            return 0.0;
        }

        refitMeanNllNats = best;
        return beta;
    }

    /// <summary>
    /// Measures the FP16 bit-plane sensitivity of one weight tensor: for each bit position 0-15, that bit of every
    /// FP16 weight is replaced by a seeded fair coin flip, the NLL is re-measured, and the exact original weights are
    /// restored before the method returns (also on failure).
    /// </summary>
    /// <param name="layerIndex">The layer index recorded in the result.</param>
    /// <param name="layerName">The layer name recorded in the result.</param>
    /// <param name="weights">The current weights. The array is not modified.</param>
    /// <param name="applyWeights">Writes a candidate weight array into the model.</param>
    /// <param name="evaluateLogits">Runs the model on the evaluation batch and returns row-major logits.</param>
    /// <param name="targets">One target class per logit row.</param>
    /// <param name="vocabularySize">The number of classes <c>V</c>.</param>
    /// <param name="seed">The coin-flip seed.</param>
    /// <returns>The sensitivity measurement.</returns>
    public static LayerBitPlaneSensitivity MeasureBitPlaneSensitivity(
        int layerIndex,
        string layerName,
        float[] weights,
        Action<float[]> applyWeights,
        Func<float[]> evaluateLogits,
        int[] targets,
        int vocabularySize,
        int seed)
    {
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        if (applyWeights is null) throw new ArgumentNullException(nameof(applyWeights));
        var original = (float[])weights.Clone();
        try
        {
            return MeasureBitPlanesCore(layerIndex, layerName, original, applyWeights, evaluateLogits, targets, vocabularySize, seed);
        }
        finally
        {
            applyWeights((float[])original.Clone());
        }
    }

    /// <summary>
    /// Stratifies per-token NLL into buckets by inclusive upper bounds on a key (such as frequency rank or context
    /// position). A key above the last bound falls in the last bucket.
    /// </summary>
    /// <param name="tokenNlls">The per-token NLL in nats.</param>
    /// <param name="keys">The key of each token.</param>
    /// <param name="upperBounds">Ascending inclusive upper bounds, one per bucket.</param>
    /// <param name="labels">One label per bucket.</param>
    /// <returns>One entry per bucket.</returns>
    public static IReadOnlyList<TokenStratificationEntry> StratifyByBounds(
        ReadOnlySpan<double> tokenNlls,
        ReadOnlySpan<int> keys,
        ReadOnlySpan<int> upperBounds,
        IReadOnlyList<string> labels)
    {
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        int n = Math.Min(tokenNlls.Length, keys.Length);
        int nb = upperBounds.Length;
        if (n == 0 || nb == 0 || labels.Count < nb)
        {
            return Array.Empty<TokenStratificationEntry>();
        }

        var sumNll = new double[nb];
        var counts = new long[nb];
        double totalNll = 0.0;
        for (int i = 0; i < n; i++)
        {
            double nll = tokenNlls[i];
            if (double.IsNaN(nll) || double.IsInfinity(nll)) continue;
            int k = keys[i];
            int bi = nb - 1;
            for (int b = 0; b < nb; b++)
            {
                if (k <= upperBounds[b])
                {
                    bi = b;
                    break;
                }
            }

            sumNll[bi] += nll;
            counts[bi]++;
            totalNll += nll;
        }

        var result = new List<TokenStratificationEntry>(nb);
        for (int b = 0; b < nb; b++)
        {
            result.Add(new TokenStratificationEntry
            {
                BucketLabel = labels[b],
                TokenCount = counts[b],
                MeanNll = counts[b] > 0 ? sumNll[b] / counts[b] : 0.0,
                LossShare = totalNll > 0.0 ? sumNll[b] / totalNll : 0.0,
            });
        }

        return result;
    }

    internal static LayerBitPlaneSensitivity MeasureBitPlanesCore(
        int layerIndex,
        string layerName,
        float[] weights,
        Action<float[]> applyWeights,
        Func<float[]> evaluateLogits,
        int[] targets,
        int vocabularySize,
        int seed)
    {
        if (evaluateLogits is null) throw new ArgumentNullException(nameof(evaluateLogits));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        int n = weights.Length;
        var halves = new ushort[n];
        var fp16 = new float[n];
        for (int i = 0; i < n; i++)
        {
            halves[i] = HalfBits.FromSingle(weights[i]);
            fp16[i] = HalfBits.ToSingle(halves[i]);
        }

        applyWeights(fp16);
        var baseLogits = evaluateLogits();
        double baseNll = MeanNll(baseLogits, vocabularySize, targets, 1.0);
        double baseBeta = FitInverseTemperature(baseLogits, vocabularySize, targets, out double baseRefit);

        var bits = new BitPlaneSensitivityEntry[16];
        var probe = new float[n];
        for (int k = 0; k < 16; k++)
        {
            ulong state = unchecked((ulong)(uint)seed * 0x9E3779B97F4A7C15UL ^ (ulong)(k + 1) * 0xD1B54A32D192ED03UL);
            int mask = 1 << k;
            ulong word = 0;
            int available = 0;
            for (int i = 0; i < n; i++)
            {
                if (available == 0)
                {
                    word = SplitMix64(ref state);
                    available = 64;
                }

                int coin = (int)(word & 1UL);
                word >>= 1;
                available--;
                int h = (halves[i] & ~mask) | (coin << k);
                probe[i] = HalfBits.ToSingle((ushort)h);
            }

            applyWeights(probe);
            var logits = evaluateLogits();
            double nll = MeanNll(logits, vocabularySize, targets, 1.0);
            double beta = FitInverseTemperature(logits, vocabularySize, targets, out double refit);
            bits[k] = new BitPlaneSensitivityEntry
            {
                BitIndex = k,
                Field = k == 15 ? "sign" : k >= 10 ? "exponent" : "mantissa",
                ProbedNllNats = nll,
                DeltaNllNats = nll - baseNll,
                RefitNllNats = refit,
                RefitInverseTemperature = beta,
                BoundedDeltaNllNats = refit - baseRefit,
            };
        }

        return new LayerBitPlaneSensitivity
        {
            LayerIndex = layerIndex,
            LayerName = layerName ?? string.Empty,
            ParameterCount = n,
            Fp16BaselineNllNats = baseNll,
            Fp16BaselineRefitNllNats = baseRefit,
            Fp16BaselineInverseTemperature = baseBeta,
            Bits = bits,
        };
    }

    internal static double MeanNll(ReadOnlySpan<float> logits, int vocabularySize, ReadOnlySpan<int> targets, double beta)
    {
        if (targets.Length == 0) return 0.0;
        double sum = 0.0;
        for (int r = 0; r < targets.Length; r++)
        {
            sum += RowNll(logits.Slice(r * vocabularySize, vocabularySize), targets[r], beta);
        }

        return sum / targets.Length;
    }

    /// <summary>
    /// The 0-based frequency rank of each token's target within <paramref name="targets"/>: rank 0 is the most frequent
    /// class; ties are broken by the smaller class index.
    /// </summary>
    internal static int[] FrequencyRanks(ReadOnlySpan<int> targets)
    {
        var counts = new Dictionary<int, int>();
        for (int i = 0; i < targets.Length; i++)
        {
            counts.TryGetValue(targets[i], out int c);
            counts[targets[i]] = c + 1;
        }

        var order = counts.OrderByDescending(kv => kv.Value).ThenBy(kv => kv.Key).Select(kv => kv.Key).ToList();
        var rankOf = new Dictionary<int, int>(order.Count);
        for (int r = 0; r < order.Count; r++) rankOf[order[r]] = r;
        var ranks = new int[targets.Length];
        for (int i = 0; i < targets.Length; i++) ranks[i] = rankOf[targets[i]];
        return ranks;
    }

    /// <summary>
    /// Bucket bounds 0..b0, b0+1..b1, ... from <paramref name="bounds"/>, truncated after the first bound that covers
    /// <paramref name="maxKey"/>, with a final open bucket when no bound covers it.
    /// </summary>
    internal static (int[] Bounds, string[] Labels) BuildBuckets(int maxKey, int[] bounds, string unit)
    {
        var b = new List<int>();
        var labels = new List<string>();
        int lo = 0;
        foreach (int hi in bounds)
        {
            b.Add(hi);
            labels.Add(string.Format(CultureInfo.InvariantCulture, "{0} {1}-{2}", unit, lo, hi));
            lo = hi + 1;
            if (hi >= maxKey) return (b.ToArray(), labels.ToArray());
        }

        b.Add(int.MaxValue);
        labels.Add(string.Format(CultureInfo.InvariantCulture, "{0} {1}+", unit, lo));
        return (b.ToArray(), labels.ToArray());
    }

    private static double RowNll(ReadOnlySpan<float> row, int target, double beta)
    {
        if (beta == 0.0) return Math.Log(row.Length);
        double max = double.NegativeInfinity;
        for (int j = 0; j < row.Length; j++)
        {
            double v = beta * row[j];
            if (double.IsNaN(v)) return double.NaN;
            if (v > max) max = v;
        }

        if (double.IsPositiveInfinity(max) || double.IsNegativeInfinity(max))
        {
            // Infinite logits: the softmax is a limit; score it exactly as the limit (log 0 = -inf for a target
            // outside the arg-max set).
            int top = 0;
            bool targetTop = false;
            for (int j = 0; j < row.Length; j++)
            {
                if (beta * row[j] == max)
                {
                    top++;
                    if (j == target) targetTop = true;
                }
            }

            return targetTop ? Math.Log(top) : double.PositiveInfinity;
        }

        double sum = 0.0;
        for (int j = 0; j < row.Length; j++) sum += Math.Exp(beta * row[j] - max);
        return max + Math.Log(sum) - beta * row[target];
    }

    private static void ValidateLogits(ReadOnlySpan<float> logits, int vocabularySize, ReadOnlySpan<int> targets)
    {
        if (vocabularySize < 2)
            throw new ArgumentOutOfRangeException(nameof(vocabularySize), "A categorical output needs at least 2 classes.");
        if ((long)targets.Length * vocabularySize != logits.Length)
            throw new ArgumentException(
                $"Expected {targets.Length} x {vocabularySize} logits, got {logits.Length}.", nameof(logits));
        for (int i = 0; i < targets.Length; i++)
        {
            if (targets[i] < 0 || targets[i] >= vocabularySize)
                throw new ArgumentOutOfRangeException(nameof(targets), $"Target {targets[i]} at row {i} is outside [0, {vocabularySize}).");
        }
    }

    private static double PlugInEntropyBits(long[] counts, long n)
    {
        double h = 0.0;
        double invN = 1.0 / n;
        for (int i = 0; i < counts.Length; i++)
        {
            if (counts[i] == 0) continue;
            double p = counts[i] * invN;
            h -= p * Math.Log(p);
        }

        return h / Ln2;
    }

    private static ulong SplitMix64(ref ulong state)
    {
        unchecked
        {
            ulong z = state += 0x9E3779B97F4A7C15UL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }
    }
}

/// <summary>
/// IEEE 754 binary16 conversions (round to nearest, ties to even) shared by every target framework. On frameworks
/// with <c>System.Half</c> the conversion is the runtime's; elsewhere it is the equivalent manual conversion.
/// </summary>
internal static class HalfBits
{
    [StructLayout(LayoutKind.Explicit)]
    private struct SingleBits
    {
        [FieldOffset(0)] public float Single;
        [FieldOffset(0)] public uint Bits;
    }

    internal static ushort FromSingle(float value)
    {
#if NET6_0_OR_GREATER
        return BitConverter.HalfToUInt16Bits((Half)value);
#else
        return FromSingleManual(value);
#endif
    }

    internal static float ToSingle(ushort bits)
    {
#if NET6_0_OR_GREATER
        return (float)BitConverter.UInt16BitsToHalf(bits);
#else
        return ToSingleManual(bits);
#endif
    }

    internal static ushort FromSingleManual(float value)
    {
        uint f = new SingleBits { Single = value }.Bits;
        uint sign = (f >> 16) & 0x8000u;
        int exp = (int)((f >> 23) & 0xFF);
        uint mant = f & 0x7FFFFFu;
        if (exp == 0xFF)
        {
            return mant == 0 ? (ushort)(sign | 0x7C00u) : (ushort)(sign | 0x7E00u | (mant >> 13));
        }

        int e = exp - 127 + 15;
        if (e >= 31) return (ushort)(sign | 0x7C00u);
        if (e <= 0)
        {
            if (e < -10) return (ushort)sign;
            mant |= 0x800000u;
            int shift = 14 - e;
            uint half = mant >> shift;
            uint rem = mant & ((1u << shift) - 1u);
            uint halfway = 1u << (shift - 1);
            if (rem > halfway || (rem == halfway && (half & 1u) != 0)) half++;
            return (ushort)(sign | half);
        }

        uint h = ((uint)e << 10) | (mant >> 13);
        uint r = mant & 0x1FFFu;
        if (r > 0x1000u || (r == 0x1000u && (h & 1u) != 0)) h++;
        return (ushort)(sign | h);
    }

    internal static float ToSingleManual(ushort bits)
    {
        uint sign = (uint)(bits & 0x8000) << 16;
        int exp = (bits >> 10) & 0x1F;
        uint mant = (uint)(bits & 0x3FF);
        uint f;
        if (exp == 0)
        {
            if (mant == 0)
            {
                f = sign;
            }
            else
            {
                float magnitude = mant * 5.9604644775390625E-08f;
                return sign != 0 ? -magnitude : magnitude;
            }
        }
        else if (exp == 31)
        {
            // Infinity, or a NaN made quiet with its payload kept (as System.Half does).
            f = mant == 0 ? sign | 0x7F800000u : sign | 0x7FC00000u | (mant << 13);
        }
        else
        {
            f = sign | ((uint)(exp - 15 + 127) << 23) | (mant << 13);
        }

        return new SingleBits { Bits = f }.Single;
    }
}

/// <summary>Which loss-attribution sections to measure, with their budgets.</summary>
internal sealed class LossAttributionRequest
{
    public bool TokenMetrics { get; set; }

    public bool WeightBitEntropy { get; set; }

    public bool BitPlaneSensitivity { get; set; }

    public int MaxLayers { get; set; } = 8;

    public int MaxEvalSamples { get; set; } = 256;

    public int Seed { get; set; }
}
