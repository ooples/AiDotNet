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
    /// <param name="layerName">The name the summary reports.</param>
    /// <param name="weights">Every parameter of the group; the entropy, RMS and sparsity cover all of them.</param>
    /// <param name="rows">Rows of the redundancy matrix, or 0 when the group has no matrix layout.</param>
    /// <param name="cols">Columns of the redundancy matrix, or 0 when the group has no matrix layout.</param>
    /// <param name="nominalBitsPerWeight">The storage width the entropy is compared with.</param>
    /// <param name="numBins">Histogram bins for the entropy.</param>
    /// <param name="maxSampledRows">The most rows the redundancy samples.</param>
    /// <param name="matrix">
    /// The row-major weight matrix the redundancy is measured on (biases excluded), or empty to measure the first
    /// <paramref name="rows"/> x <paramref name="cols"/> values of <paramref name="weights"/>.
    /// </param>
    public static WeightEntropySummary AnalyzeWeights(
        string layerName,
        ReadOnlySpan<float> weights,
        int rows = 0,
        int cols = 0,
        double nominalBitsPerWeight = 16.0,
        int numBins = 256,
        int maxSampledRows = 64,
        ReadOnlySpan<float> matrix = default)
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

        double? meanRowCos = MeanAbsRowCosine(matrix.IsEmpty ? weights : matrix, rows, cols, maxSampledRows);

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
    /// The mean absolute cosine between sampled rows of a row-major matrix, or null when it has fewer than two rows or
    /// columns (nothing to compare), so an unmeasured group is not reported as perfectly non-redundant.
    /// </summary>
    private static double? MeanAbsRowCosine(ReadOnlySpan<float> weights, int rows, int cols, int maxSampledRows)
    {
        if (rows < 2 || cols < 2 || (long)rows * cols > weights.Length)
            return null;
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
        return pairs > 0 ? cosSum / pairs : null;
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
            // Without updates nothing was examined: null, not a measured rate of zero.
            UlpUnderflowFlushRate = !hasUpdates ? null : activeUpdates > 0 ? (double)ulpFlushedUpdates / activeUpdates : 0.0,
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

    /// <summary>
    /// The mean negative log-likelihood, in nats, of <paramref name="targets"/> under <paramref name="predictions"/>:
    /// per row of <paramref name="classes"/> values (the class axis last) for categorical losses, per element for binary
    /// ones. <paramref name="count"/> is the number of rows (tokens or samples) or elements averaged over.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A loss's own <c>CalculateLoss</c> on flattened vectors is not this: categorical cross-entropy sums over every row
    /// and class, the logits loss normalizes across rows, and the sparse loss reads every label from the first row.
    /// </para>
    /// <para>
    /// The logits kinds accept either representation, because a model trained on logits may return probabilities from
    /// <c>Predict</c> (it re-applies the softmax or sigmoid its training head dropped). Categorical predictions whose every
    /// row is a probability distribution, and binary predictions that all lie in [0, 1], are taken as probabilities;
    /// anything else as logits. Recomputing a logits loss on probabilities would apply the softmax twice.
    /// </para>
    /// </remarks>
    /// <returns>False when the shapes do not fit the kind (no class axis, mismatched lengths, a label out of range).</returns>
    internal static bool TryMeanNegativeLogLikelihood(
        NegativeLogLikelihoodKind kind,
        ReadOnlySpan<double> predictions,
        int classes,
        ReadOnlySpan<double> targets,
        out double meanNll,
        out long count)
    {
        meanNll = double.NaN;
        count = 0;
        if (predictions.IsEmpty)
            return false;
        const double eps = 1e-15;
        double total = 0.0;
        switch (kind)
        {
            case NegativeLogLikelihoodKind.Categorical:
            case NegativeLogLikelihoodKind.CategoricalLogits:
            case NegativeLogLikelihoodKind.SparseCategorical:
            {
                if (classes < 2 || predictions.Length % classes != 0)
                    return false;
                int rows = predictions.Length / classes;
                bool sparse = kind == NegativeLogLikelihoodKind.SparseCategorical;
                if (targets.Length != (sparse ? rows : predictions.Length))
                    return false;
                bool logits = kind == NegativeLogLikelihoodKind.CategoricalLogits && !RowsAreDistributions(predictions, classes);
                for (int r = 0; r < rows; r++)
                {
                    var row = predictions.Slice(r * classes, classes);
                    double logNormalizer = logits ? LogSumExp(row) : 0.0;
                    if (sparse)
                    {
                        double label = Math.Round(targets[r]);
                        if (double.IsNaN(label) || label < 0 || label >= classes)
                            return false;
                        total -= Math.Log(Math.Max(row[(int)label], eps));
                        continue;
                    }
                    var target = targets.Slice(r * classes, classes);
                    for (int c = 0; c < classes; c++)
                    {
                        if (target[c] == 0.0) continue;
                        double logP = logits ? row[c] - logNormalizer : Math.Log(Math.Max(row[c], eps));
                        total -= target[c] * logP;
                    }
                }
                count = rows;
                break;
            }
            case NegativeLogLikelihoodKind.Binary:
            case NegativeLogLikelihoodKind.BinaryLogits:
            {
                if (targets.Length != predictions.Length)
                    return false;
                bool logits = kind == NegativeLogLikelihoodKind.BinaryLogits && !AllInUnitInterval(predictions);
                for (int i = 0; i < predictions.Length; i++)
                {
                    double t = targets[i], z = predictions[i];
                    total += logits
                        // -[t log s(z) + (1 - t) log(1 - s(z))] = softplus(z) - t z, written to stay finite for large |z|.
                        ? Math.Max(z, 0.0) - t * z + Math.Log(1.0 + Math.Exp(-Math.Abs(z)))
                        : -(t * Math.Log(Math.Max(z, eps)) + (1.0 - t) * Math.Log(Math.Max(1.0 - z, eps)));
                }
                count = predictions.Length;
                break;
            }
            default:
                return false;
        }
        meanNll = total / count;
        return true;
    }

    private static bool RowsAreDistributions(ReadOnlySpan<double> values, int classes)
    {
        for (int start = 0; start < values.Length; start += classes)
        {
            double sum = 0.0;
            for (int c = 0; c < classes; c++)
            {
                double v = values[start + c];
                if (!(v >= 0.0 && v <= 1.0)) return false;
                sum += v;
            }
            if (Math.Abs(sum - 1.0) > 1e-3) return false;
        }
        return true;
    }

    private static bool AllInUnitInterval(ReadOnlySpan<double> values)
    {
        foreach (double v in values)
        {
            if (!(v >= 0.0 && v <= 1.0)) return false;
        }
        return true;
    }

    private static double LogSumExp(ReadOnlySpan<double> row)
    {
        double max = double.NegativeInfinity;
        foreach (double v in row) if (v > max) max = v;
        if (double.IsNegativeInfinity(max) || double.IsNaN(max)) return max;
        double sum = 0.0;
        foreach (double v in row) sum += Math.Exp(v - max);
        return max + Math.Log(sum);
    }

    private static bool IsActiveUpdate(float u) => !float.IsNaN(u) && !float.IsInfinity(u) && u != 0f;
}

/// <summary>How <see cref="LossAttributionAnalyzer.TryMeanNegativeLogLikelihood"/> reads predictions and targets.</summary>
internal enum NegativeLogLikelihoodKind
{
    /// <summary>Class probabilities against one-hot or soft targets of the same shape.</summary>
    Categorical,

    /// <summary>Class logits (or the probabilities a model's Predict re-derived from them) against same-shape targets.</summary>
    CategoricalLogits,

    /// <summary>Class probabilities against one class index per row.</summary>
    SparseCategorical,

    /// <summary>Per-element probabilities against 0/1 targets.</summary>
    Binary,

    /// <summary>Per-element logits (or probabilities) against 0/1 targets.</summary>
    BinaryLogits,
}
