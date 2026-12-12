using System.Globalization;
using System.Text;

namespace AiDotNet.Diagnostics;

/// <summary>
/// Measured loss-attribution diagnostics for a trained model: the held-out negative log-likelihood (NLL) and the
/// information the model stores about the evaluation targets, the empirical entropy of the stored FP16 bit patterns of
/// every parameter tensor, per-layer zero-ablation and bit-plane sensitivity, and NLL stratified by target frequency
/// rank and by context position.
/// </summary>
/// <remarks>
/// <para>
/// Every number in this report is measured on the trained model and the held-out data; nothing is estimated from a
/// formula, clipped, or filled with a placeholder. A section that cannot be measured for a model (for example the
/// token-level sections for a model whose loss is not a categorical likelihood, or every evaluation section when no
/// held-out data is available) is <c>null</c>.
/// </para>
/// <para><b>For Beginners:</b> This report answers "where does my model's loss come from?". It tells you how many
/// bits of information about the held-out answers the model has learned, how much each layer matters (by switching it
/// off), how much each bit of each 16-bit weight matters (by scrambling it), and which kinds of tokens (rare or
/// frequent, early or late in the sequence) contribute most of the loss.</para>
/// </remarks>
public sealed class LossAttributionReport
{
    internal LossAttributionReport()
    {
    }

    private readonly List<string> _notes = new();

    /// <summary>Gets the model type the report was measured on.</summary>
    public string ModelName { get; internal set; } = string.Empty;

    /// <summary>
    /// Gets which held-out data the evaluation sections were measured on: <c>"test"</c> (preferred, because the
    /// validation split drives early stopping and best-model selection), <c>"validation"</c> when there is no test
    /// split, <c>"streaming-validation"</c> on the streaming path, or <c>null</c> when no held-out data was available.
    /// </summary>
    public string? EvaluationSplit { get; internal set; }

    /// <summary>
    /// Gets the error that stopped the measurement, or <c>null</c> when it completed. A failure never fails the build:
    /// the model is restored and the sections measured before the failure are kept.
    /// </summary>
    public string? Error { get; internal set; }

    /// <summary>
    /// Gets why sections were skipped or limited (no held-out data, an unsupported loss or output, the logit budget,
    /// ignored targets, excluded tokens, the source of the frequency ranks).
    /// </summary>
    public IReadOnlyList<string> Notes => _notes;

    /// <summary>
    /// Gets the number of held-out samples (leading-dimension rows of the evaluation input) that were evaluated, or
    /// <c>null</c> when no evaluation was performed.
    /// </summary>
    public int? EvaluatedSamples { get; internal set; }

    /// <summary>
    /// Gets the held-out token NLL and stored-information summary, or <c>null</c> when it could not be measured.
    /// </summary>
    public TokenNllSummary? TokenNll { get; internal set; }

    /// <summary>
    /// Gets the empirical entropy of the stored FP16 bit pattern of each parameter tensor, or <c>null</c> when the
    /// measurement was not requested.
    /// </summary>
    public IReadOnlyList<WeightBitEntropy>? WeightBitEntropies { get; internal set; }

    /// <summary>
    /// Gets the per-layer zero-ablation NLL deltas, or <c>null</c> when they could not be measured (the model does
    /// not expose layers, or no token-level evaluation was possible).
    /// </summary>
    public IReadOnlyList<LayerAblationEntry>? LayerAblations { get; internal set; }

    /// <summary>
    /// Gets the per-layer FP16 bit-plane sensitivities, or <c>null</c> when the opt-in probe was not requested or
    /// could not be measured.
    /// </summary>
    public IReadOnlyList<LayerBitPlaneSensitivity>? BitPlaneSensitivities { get; internal set; }

    internal void AddNote(string note)
    {
        if (!string.IsNullOrEmpty(note)) _notes.Add(note);
    }

    /// <summary>
    /// Gets the token NLL stratified by the frequency rank of the target class (rank 0 is the most frequent), or
    /// <c>null</c> when no token-level evaluation was possible. The ranks come from the training targets when the build
    /// holds them (the in-memory path); otherwise (the streaming path) from the evaluated targets themselves, which a
    /// note in <see cref="Notes"/> records. Ties are broken by the smaller class index.
    /// </summary>
    public IReadOnlyList<TokenStratificationEntry>? TokenFrequencyBuckets { get; internal set; }

    /// <summary>
    /// Gets the token NLL stratified by context position (the middle axis of a rank-3
    /// <c>[batch, positions, classes]</c> output), or <c>null</c> for any other output rank (a rank-4 or higher output,
    /// such as an image, has no single position axis).
    /// </summary>
    public IReadOnlyList<TokenStratificationEntry>? ContextPositionBuckets { get; internal set; }

    /// <summary>Formats a human-readable summary of every measured section.</summary>
    /// <returns>A multi-line text summary.</returns>
    public string FormatSummary()
    {
        var c = CultureInfo.InvariantCulture;
        var sb = new StringBuilder();
        sb.AppendLine(string.Format(c, "=== Loss attribution: {0} (samples={1}) ===", ModelName,
            EvaluatedSamples.HasValue ? EvaluatedSamples.Value.ToString(c) : "n/a"));
        if (EvaluationSplit is not null) sb.AppendLine("  split=" + EvaluationSplit);
        if (Error is not null) sb.AppendLine("  error: " + Error);
        foreach (var note in _notes) sb.AppendLine("  note: " + note);
        if (TokenNll is { } t)
        {
            sb.AppendLine(string.Format(c,
                "  tokens={0} V={1} meanNLL={2:F4} nats  information={3:F1} bits ({4:F4} bits/token of {5:F4})",
                t.ScoredTokens, t.VocabularySize, t.MeanNllNats, t.StoredInformationBits,
                t.StoredInformationBitsPerToken, t.UniformBitsPerToken));
        }

        if (WeightBitEntropies is { Count: > 0 } entropies)
        {
            sb.AppendLine("  --- FP16 stored-bit entropy (bits per weight) ---");
            foreach (var e in entropies)
            {
                sb.AppendLine(string.Format(c,
                    "    {0,-32} n={1,9} H={2:F3} H_MM={3:F3} log2(n)={4:F2} sign={5:F3} exp={6:F3} mant={7:F3}",
                    e.Name, e.ParameterCount, e.PlugInEntropyBits, e.MillerMadowEntropyBits, e.SampleSizeBoundBits,
                    e.SignEntropyBits, e.ExponentEntropyBits, e.MantissaEntropyBits));
            }
        }

        if (LayerAblations is { Count: > 0 } ablations)
        {
            sb.AppendLine("  --- Zero-ablation (all parameters of the layer set to 0) ---");
            foreach (var a in ablations)
            {
                sb.AppendLine(string.Format(c, "    L{0:D2} {1,-28} dNLL={2:+0.0000;-0.0000}", a.LayerIndex, a.LayerName, a.DeltaNllNats));
            }
        }

        if (BitPlaneSensitivities is { Count: > 0 } planes)
        {
            sb.AppendLine("  --- FP16 bit-plane sensitivity (raw dNLL / temperature-refit dNLL) ---");
            foreach (var layer in planes)
            {
                sb.Append(string.Format(c, "    L{0:D2} {1,-20}", layer.LayerIndex, layer.LayerName));
                foreach (var b in layer.Bits)
                {
                    sb.Append(string.Format(c, " b{0}:{1:G3}/{2:G3}", b.BitIndex, b.DeltaNllNats, b.BoundedDeltaNllNats));
                }
                sb.AppendLine();
            }
        }

        AppendBuckets(sb, "Target frequency rank", TokenFrequencyBuckets, c);
        AppendBuckets(sb, "Context position", ContextPositionBuckets, c);
        return sb.ToString();
    }

    private static void AppendBuckets(StringBuilder sb, string title, IReadOnlyList<TokenStratificationEntry>? buckets, CultureInfo c)
    {
        if (buckets is not { Count: > 0 }) return;
        sb.AppendLine("  --- " + title + " ---");
        foreach (var b in buckets)
        {
            sb.AppendLine(string.Format(c, "    {0,-20} count={1,8} meanNLL={2:F4} lossShare={3:P1}",
                b.BucketLabel, b.TokenCount, b.MeanNll, b.LossShare));
        }
    }
}

/// <summary>
/// Held-out token NLL and the information the model stores about the evaluation targets.
/// </summary>
/// <remarks>
/// The stored information is <c>sum over scored tokens of (log2 V - NLL / ln 2)</c>: the bits by which the model's
/// code length for the targets beats a uniform code over the <c>V</c> classes. It is never clipped: a model that is
/// worse than uniform has negative stored information.
/// </remarks>
public sealed class TokenNllSummary
{
    internal TokenNllSummary()
    {
    }

    /// <summary>Gets the number of scored target tokens.</summary>
    public long ScoredTokens { get; internal set; }

    /// <summary>
    /// Gets the number of target tokens the configured loss ignores (an all-zero one-hot row, or a class index that
    /// is NaN or outside <c>[0, V)</c> after rounding, such as a padding sentinel), which are not scored.
    /// </summary>
    public long IgnoredTokens { get; internal set; }

    /// <summary>Gets the number of classes <c>V</c> of the categorical output.</summary>
    public int VocabularySize { get; internal set; }

    /// <summary>Gets the sum of the per-token NLL in nats.</summary>
    public double TotalNllNats { get; internal set; }

    /// <summary>Gets the mean per-token NLL in nats.</summary>
    public double MeanNllNats { get; internal set; }

    /// <summary>Gets <c>log2 V</c>, the per-token code length of a uniform predictor in bits.</summary>
    public double UniformBitsPerToken { get; internal set; }

    /// <summary>Gets the unclipped stored information <c>sum(log2 V - NLL / ln 2)</c> in bits.</summary>
    public double StoredInformationBits { get; internal set; }

    /// <summary>Gets the stored information per scored token in bits.</summary>
    public double StoredInformationBitsPerToken { get; internal set; }
}

/// <summary>
/// Exact empirical entropy of the IEEE half-precision (FP16) bit patterns of one parameter tensor.
/// </summary>
/// <remarks>
/// <para>
/// Each weight is rounded to FP16 (round to nearest even), and the entropy is that of the empirical distribution of
/// the resulting 16-bit words, so it ranges over [0, 16] bits per weight. The plug-in estimate is biased low; the
/// Miller-Madow correction adds <c>(K - 1) / (2 n ln 2)</c> bits, where <c>K</c> is the number of distinct patterns
/// and <c>n</c> the number of weights. The plug-in estimate can never exceed <c>log2 n</c>
/// (<see cref="SampleSizeBoundBits"/>), so for a small tensor a value near that bound says the sample is too small to
/// resolve the entropy rather than that the weights are incompressible.
/// </para>
/// </remarks>
public sealed class WeightBitEntropy
{
    internal WeightBitEntropy()
    {
    }

    /// <summary>Gets the parameter tensor name.</summary>
    public string Name { get; internal set; } = string.Empty;

    /// <summary>Gets the number of weights <c>n</c>.</summary>
    public long ParameterCount { get; internal set; }

    /// <summary>Gets the number of distinct FP16 bit patterns <c>K</c>.</summary>
    public int DistinctPatterns { get; internal set; }

    /// <summary>Gets the plug-in (maximum-likelihood) entropy of the 16-bit words, in bits per weight.</summary>
    public double PlugInEntropyBits { get; internal set; }

    /// <summary>Gets the Miller-Madow bias-corrected entropy <c>H + (K - 1) / (2 n ln 2)</c>, in bits per weight.</summary>
    public double MillerMadowEntropyBits { get; internal set; }

    /// <summary>Gets <c>log2 n</c>, the upper bound of the plug-in entropy for <c>n</c> samples.</summary>
    public double SampleSizeBoundBits { get; internal set; }

    /// <summary>Gets the plug-in entropy of the sign bit (at most 1 bit).</summary>
    public double SignEntropyBits { get; internal set; }

    /// <summary>Gets the plug-in entropy of the 5-bit exponent field (at most 5 bits).</summary>
    public double ExponentEntropyBits { get; internal set; }

    /// <summary>Gets the plug-in entropy of the 10-bit mantissa field (at most 10 bits).</summary>
    public double MantissaEntropyBits { get; internal set; }
}

/// <summary>NLL change when every parameter of one layer is set to zero.</summary>
public sealed class LayerAblationEntry
{
    internal LayerAblationEntry()
    {
    }

    /// <summary>Gets the layer's index in the model's layer list.</summary>
    public int LayerIndex { get; internal set; }

    /// <summary>Gets the layer name.</summary>
    public string LayerName { get; internal set; } = string.Empty;

    /// <summary>Gets the number of parameters of the layer.</summary>
    public long ParameterCount { get; internal set; }

    /// <summary>Gets the mean NLL (nats) of the unmodified model.</summary>
    public double BaselineNllNats { get; internal set; }

    /// <summary>Gets the mean NLL (nats) with the layer's parameters set to zero.</summary>
    public double AblatedNllNats { get; internal set; }

    /// <summary>Gets <c>AblatedNllNats - BaselineNllNats</c>.</summary>
    public double DeltaNllNats { get; internal set; }
}

/// <summary>FP16 bit-plane sensitivity of one layer: the NLL cost of randomizing each of the 16 bit positions.</summary>
/// <remarks>
/// The layer's weights are first rounded to FP16; that model is the baseline. For each bit position, that bit of every
/// FP16 weight of the layer is replaced by a fair coin flip (seeded), the held-out NLL is measured, and the exact
/// original weights are restored. The raw NLL increase can be unbounded (a randomized exponent bit can make a weight
/// infinite); the bounded increase refits a single scalar logit temperature on the same evaluation batch for both the
/// baseline and the probe and compares the refit NLLs; for finite logits a refit NLL never exceeds <c>ln V</c>, the NLL
/// at inverse temperature 0.
/// </remarks>
public sealed class LayerBitPlaneSensitivity
{
    internal LayerBitPlaneSensitivity()
    {
    }

    /// <summary>Gets the layer's index in the model's layer list.</summary>
    public int LayerIndex { get; internal set; }

    /// <summary>Gets the layer name.</summary>
    public string LayerName { get; internal set; } = string.Empty;

    /// <summary>Gets the number of weights probed.</summary>
    public long ParameterCount { get; internal set; }

    /// <summary>Gets the mean NLL (nats) with the layer's weights rounded to FP16 and no bit randomized.</summary>
    public double Fp16BaselineNllNats { get; internal set; }

    /// <summary>Gets the mean NLL (nats) of the FP16 baseline after refitting the logit temperature.</summary>
    public double Fp16BaselineRefitNllNats { get; internal set; }

    /// <summary>Gets the refit inverse temperature of the FP16 baseline.</summary>
    public double Fp16BaselineInverseTemperature { get; internal set; }

    /// <summary>Gets the 16 per-bit measurements, bit 0 (mantissa LSB) through bit 15 (sign).</summary>
    public IReadOnlyList<BitPlaneSensitivityEntry> Bits { get; internal set; } = Array.Empty<BitPlaneSensitivityEntry>();
}

/// <summary>NLL cost of randomizing one FP16 bit position of every weight of a layer.</summary>
public sealed class BitPlaneSensitivityEntry
{
    internal BitPlaneSensitivityEntry()
    {
    }

    /// <summary>Gets the bit position: 0-9 mantissa, 10-14 exponent, 15 sign.</summary>
    public int BitIndex { get; internal set; }

    /// <summary>Gets the FP16 field of the bit: <c>mantissa</c>, <c>exponent</c> or <c>sign</c>.</summary>
    public string Field { get; internal set; } = string.Empty;

    /// <summary>Gets the mean NLL (nats) with the bit randomized.</summary>
    public double ProbedNllNats { get; internal set; }

    /// <summary>Gets the raw NLL increase over the FP16 baseline (may be infinite or NaN).</summary>
    public double DeltaNllNats { get; internal set; }

    /// <summary>Gets the mean NLL (nats) with the bit randomized after refitting the logit temperature.</summary>
    public double RefitNllNats { get; internal set; }

    /// <summary>Gets the refit inverse temperature of the probed model.</summary>
    public double RefitInverseTemperature { get; internal set; }

    /// <summary>Gets the temperature-refit NLL increase: <c>RefitNllNats - Fp16BaselineRefitNllNats</c>.</summary>
    public double BoundedDeltaNllNats { get; internal set; }
}

/// <summary>Per-bucket token NLL (by target frequency rank or by context position).</summary>
public sealed class TokenStratificationEntry
{
    internal TokenStratificationEntry()
    {
    }

    /// <summary>Gets the bucket label.</summary>
    public string BucketLabel { get; internal set; } = string.Empty;

    /// <summary>Gets the number of tokens in the bucket.</summary>
    public long TokenCount { get; internal set; }

    /// <summary>Gets the mean NLL (nats) of the bucket, or 0 when the bucket is empty.</summary>
    public double MeanNll { get; internal set; }

    /// <summary>Gets the bucket's share of the total NLL.</summary>
    public double LossShare { get; internal set; }
}
