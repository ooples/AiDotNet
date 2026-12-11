namespace AiDotNet.Diagnostics;

/// <summary>
/// Internal architecture-agnostic helper for computing reverse-attribution loss diagnostics
/// surfaced through <see cref="AiDotNet.Models.Results.AiModelResult{T, TInput, TOutput}.LossAttributionReport"/>:
/// empirical Shannon weight entropy, row-cosine redundancy, mantissa/ULP-underflow precision probes,
/// and token-frequency / context-position NLL stratification.
/// </summary>
internal static class LossAttributionAnalyzer
{
    /// <summary>
    /// Computes empirical Shannon entropy (histogrammed onto <paramref name="numBins"/> uniform bins across
    /// <c>[-maxAbs, +maxAbs]</c>), RMS, near-zero fraction, and optional sampled row-cosine redundancy
    /// for a weight matrix stored in row-major order.
    /// </summary>
    public static WeightEntropySummary AnalyzeWeights(
        string layerName,
        ReadOnlySpan<float> weights,
        int rows = 0,
        int cols = 0,
        double nominalBitsPerWeight = 16.0,
        int numBins = 256,
        int maxSampledRows = 64)
    {
        int n = weights.Length;
        if (n == 0)
        {
            return new WeightEntropySummary
            {
                LayerName = layerName,
                ParameterCount = 0,
                NominalBitsPerWeight = nominalBitsPerWeight,
            };
        }

        double sumSq = 0.0;
        float maxAbs = 0f;
        long finiteCount = 0;
        for (int i = 0; i < n; i++)
        {
            float v = weights[i];
            if (float.IsNaN(v) || float.IsInfinity(v))
            {
                continue;
            }
            float av = Math.Abs(v);
            if (av > maxAbs) maxAbs = av;
            sumSq += (double)v * v;
            finiteCount++;
        }

        if (finiteCount == 0)
        {
            return new WeightEntropySummary
            {
                LayerName = layerName,
                ParameterCount = n,
                NominalBitsPerWeight = nominalBitsPerWeight,
            };
        }

        double rms = Math.Sqrt(sumSq / finiteCount);
        double nearZeroThresh = Math.Max(1e-7, rms * 0.05);
        int bins = Math.Max(2, numBins);
        var counts = new long[bins];
        long nearZero = 0;
        // Outlier-robust 4-sigma clipping range so a single extreme weight cannot collapse 99.9% of
        // weights into 1-2 center bins and artificially depress Shannon entropy.
        double histHalfSpan = rms > 1e-12 ? Math.Min((double)maxAbs, 4.0 * rms) : (double)maxAbs;
        double invSpan = histHalfSpan > 1e-12 ? (bins - 1) / (2.0 * histHalfSpan) : 0.0;

        for (int i = 0; i < n; i++)
        {
            float v = weights[i];
            if (float.IsNaN(v) || float.IsInfinity(v))
            {
                continue;
            }
            if (Math.Abs(v) <= nearZeroThresh) nearZero++;
            int b = invSpan > 0.0 ? (int)Math.Round((v + histHalfSpan) * invSpan) : 0;
            if (b < 0) b = 0;
            else if (b >= bins) b = bins - 1;
            counts[b]++;
        }

        double entropy = 0.0;
        double invFinite = 1.0 / finiteCount;
        double invLn2 = 1.0 / Math.Log(2.0);
        for (int b = 0; b < bins; b++)
        {
            if (counts[b] > 0)
            {
                double p = counts[b] * invFinite;
                entropy -= p * (Math.Log(p) * invLn2);
            }
        }

        double meanRowCos = 0.0;
        if (rows >= 2 && cols >= 2 && (long)rows * cols <= n)
        {
            int sampleRows = Math.Min(rows, Math.Max(2, maxSampledRows));
            int stride = Math.Max(1, rows / sampleRows);
            var rowNorms = new double[sampleRows];
            var rowIndices = new int[sampleRows];
            int actual = 0;
            for (int r = 0; r < rows && actual < sampleRows; r += stride)
            {
                double rn = 0.0;
                int offset = r * cols;
                bool rowFinite = true;
                for (int c = 0; c < cols; c++)
                {
                    float fv = weights[offset + c];
                    if (float.IsNaN(fv) || float.IsInfinity(fv))
                    {
                        rowFinite = false;
                        break;
                    }
                    double v = fv;
                    rn += v * v;
                }
                if (!rowFinite) continue;
                rowNorms[actual] = Math.Sqrt(rn);
                rowIndices[actual] = r;
                actual++;
            }

            double cosSum = 0.0;
            long pairs = 0;
            for (int i = 0; i < actual; i++)
            {
                if (rowNorms[i] < 1e-12) continue;
                int offI = rowIndices[i] * cols;
                for (int j = i + 1; j < actual; j++)
                {
                    if (rowNorms[j] < 1e-12) continue;
                    int offJ = rowIndices[j] * cols;
                    double dot = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        dot += (double)weights[offI + c] * weights[offJ + c];
                    }
                    cosSum += Math.Abs(dot) / (rowNorms[i] * rowNorms[j]);
                    pairs++;
                }
            }
            if (pairs > 0) meanRowCos = cosSum / pairs;
        }

        return new WeightEntropySummary
        {
            LayerName = layerName,
            ParameterCount = n,
            NominalBitsPerWeight = nominalBitsPerWeight,
            EmpiricalEntropyBits = entropy,
            WeightRms = rms,
            MaxAbsWeight = maxAbs,
            NearZeroFraction = (double)nearZero / finiteCount,
            MeanAbsRowCosine = meanRowCos,
        };
    }

    /// <summary>
    /// Stratifies per-token NLL values into buckets defined by inclusive upper bounds on a key
    /// (such as token frequency rank or context position).
    /// </summary>
    public static IReadOnlyList<TokenStratificationEntry> StratifyByBounds(
        ReadOnlySpan<float> tokenNlls,
        ReadOnlySpan<int> keys,
        ReadOnlySpan<int> upperBounds,
        IReadOnlyList<string> labels)
    {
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
                LossShare = totalNll > 1e-12 ? sumNll[b] / totalNll : 0.0,
            });
        }

        return result;
    }

    /// <summary>
    /// Audits floating-point mantissa precision, exponent dynamic range, and ULP update-flush rate
    /// for a parameter tensor (e.g., catching silent gradient death when <c>|update| &lt; 0.5 * ULP(w)</c>
    /// in BF16/FP16 STE shadows).
    /// </summary>
    public static MantissaPrecisionSummary AnalyzeMantissaPrecision(
        string layerName,
        ReadOnlySpan<float> weights,
        ReadOnlySpan<float> updates = default,
        int targetMantissaBits = 23)
    {
        int n = weights.Length;
        if (n == 0)
        {
            return new MantissaPrecisionSummary
            {
                LayerName = layerName,
                ParameterCount = 0,
                TargetMantissaBits = targetMantissaBits,
            };
        }

        int mBits = Math.Max(1, Math.Min(23, targetMantissaBits));
        double invLn2 = 1.0 / Math.Log(2.0);
        double halfUlpFactor = Math.Pow(2.0, -(mBits + 1));
        long finiteCount = 0;
        long nonFiniteCount = 0;
        long zeroCount = 0;
        long subnormalCount = 0;
        long activeUpdates = 0;
        long ulpFlushedUpdates = 0;
        int minExp2 = int.MaxValue;
        int maxExp2 = int.MinValue;
        bool hasUpdates = updates.Length >= n;

        for (int i = 0; i < n; i++)
        {
            float w = weights[i];
            if (float.IsNaN(w) || float.IsInfinity(w))
            {
                nonFiniteCount++;
                continue;
            }
            finiteCount++;
            float aw = Math.Abs(w);
            if (aw == 0f)
            {
                zeroCount++;
                // An update to a zero weight always lands (any nonzero float is representable), so it counts as an
                // active, unflushed update; the zero weight itself has no exponent.
                if (hasUpdates && IsActiveUpdate(updates[i]))
                    activeUpdates++;
                continue;
            }
            if (aw < 1.17549435e-38f)
            {
                subnormalCount++;
            }
            int exp2 = (int)Math.Floor(Math.Log(aw) * invLn2);
            // The logarithm can land one step off at exact powers of two (Log(8) * invLn2 = 2.9999999999999996);
            // both bounds are exact in double, so correct against them.
            if (Math.Pow(2.0, exp2) > aw) exp2--;
            else if (Math.Pow(2.0, exp2 + 1) <= aw) exp2++;
            if (exp2 < minExp2) minExp2 = exp2;
            if (exp2 > maxExp2) maxExp2 = exp2;

            if (hasUpdates)
            {
                float u = updates[i];
                if (IsActiveUpdate(u))
                {
                    activeUpdates++;
                    double halfUlp = Math.Pow(2.0, exp2) * halfUlpFactor;
                    if (Math.Abs((double)u) < halfUlp)
                    {
                        ulpFlushedUpdates++;
                    }
                }
            }
        }

        return new MantissaPrecisionSummary
        {
            LayerName = layerName,
            ParameterCount = n,
            FiniteCount = finiteCount,
            NonFiniteCount = nonFiniteCount,
            TargetMantissaBits = mBits,
            ZeroFraction = finiteCount > 0 ? (double)zeroCount / finiteCount : 0.0,
            SubnormalFraction = finiteCount > 0 ? (double)subnormalCount / finiteCount : 0.0,
            MinExponent2 = minExp2 == int.MaxValue ? 0 : minExp2,
            MaxExponent2 = maxExp2 == int.MinValue ? 0 : maxExp2,
            UlpUnderflowFlushRate = activeUpdates > 0 ? (double)ulpFlushedUpdates / activeUpdates : 0.0,
        };
    }

    /// <summary>
    /// Measures the mean teacher-distribution cross-entropy <c>H(Teacher, Student)</c> and teacher entropy
    /// <c>H(Teacher)</c>, in nats, over rows of <paramref name="vocabSize"/> probabilities (row-major, one row per token).
    /// </summary>
    public static (double CrossEntropyNats, double EntropyNats) MeasureTeacherCrossEntropy(
        ReadOnlySpan<float> teacherProbabilities, ReadOnlySpan<float> studentProbabilities, int vocabSize)
    {
        if (vocabSize < 1)
            throw new ArgumentOutOfRangeException(nameof(vocabSize), "Vocabulary size must be at least 1.");
        if (teacherProbabilities.Length != studentProbabilities.Length || teacherProbabilities.Length % vocabSize != 0)
            throw new ArgumentException("Teacher and student probabilities must be equal-length whole rows of the vocabulary.");
        int rows = teacherProbabilities.Length / vocabSize;
        if (rows == 0)
            return (0.0, 0.0);

        double crossEntropy = 0.0, entropy = 0.0;
        for (int i = 0; i < teacherProbabilities.Length; i++)
        {
            double p = teacherProbabilities[i];
            if (p <= 0.0)
                continue; // 0 * log(anything) contributes nothing.
            crossEntropy -= p * Math.Log(studentProbabilities[i]);
            entropy -= p * Math.Log(p);
        }
        return (crossEntropy / rows, entropy / rows);
    }

    private static bool IsActiveUpdate(float u) => !float.IsNaN(u) && !float.IsInfinity(u) && u != 0f;
}
