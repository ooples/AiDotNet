using System.Text;

namespace AiDotNet.Diagnostics;

/// <summary>
/// Structured reverse-attribution diagnostic report that decomposes a language or sequence model's
/// negative log-likelihood (NLL) and perplexity (PPL) into additive, measurable causes:
/// generalization gap, layer-by-layer logit-lens &amp; sublayer ablation deltas, per-layer weight
/// Shannon entropy &amp; redundancy, and token-frequency / context-position error stratification.
/// </summary>
public sealed class LossAttributionReport
{
    /// <summary>Model or checkpoint identifier.</summary>
    public string ModelName { get; init; } = string.Empty;

    /// <summary>Total evaluated token count.</summary>
    public long EvaluatedTokens { get; init; }

    /// <summary>
    /// Overall validation negative log-likelihood (nats/token). When the builder fills the report, NaN unless the
    /// model's loss is a cross-entropy (a negative log-likelihood) and the build produced validation predictions.
    /// </summary>
    public double ValidationNll { get; init; }

    /// <summary>Overall validation perplexity (<c>exp(ValidationNll)</c>, unclamped).</summary>
    public double ValidationPerplexity => Math.Exp(ValidationNll);

    /// <summary>Optional training NLL for computing the train-to-validation generalization gap.</summary>
    public double? TrainingNll { get; init; }

    /// <summary>Optional reference/teacher NLL for computing the total compression/distillation gap.</summary>
    public double? ReferenceNll { get; init; }

    /// <summary>Generalization gap (<c>ValidationNll - TrainingNll</c>) in nats, when <see cref="TrainingNll"/> is available.</summary>
    public double? GeneralizationGapNats => TrainingNll.HasValue ? ValidationNll - TrainingNll.Value : null;

    /// <summary>Total gap vs reference/teacher (<c>ValidationNll - ReferenceNll</c>) in nats, when <see cref="ReferenceNll"/> is available.</summary>
    public double? TotalGapVsReferenceNats => ReferenceNll.HasValue ? ValidationNll - ReferenceNll.Value : null;

    /// <summary>Optional irreducible teacher/reference entropy <c>H(Teacher)</c> in nats.</summary>
    public double? TeacherEntropyNats { get; init; }

    /// <summary>
    /// Optional teacher-distribution cross-entropy <c>H(Teacher, Student)</c> in nats: the student's expected negative
    /// log-likelihood under the teacher's predictive distribution on the evaluated tokens.
    /// </summary>
    public double? TeacherCrossEntropyNats { get; init; }

    /// <summary>
    /// Optional forward KL divergence <c>KL(Teacher || Student) = H(Teacher, Student) - H(Teacher)</c> in nats, or
    /// null unless both <see cref="TeacherCrossEntropyNats"/> and <see cref="TeacherEntropyNats"/> were measured.
    /// </summary>
    public double? KlDivergenceNats =>
        TeacherCrossEntropyNats.HasValue && TeacherEntropyNats.HasValue
            ? TeacherCrossEntropyNats.Value - TeacherEntropyNats.Value
            : null;

    /// <summary>Per-layer logit-lens progression and zero-ablation contribution entries.</summary>
    public IReadOnlyList<LayerContributionEntry> LayerContributions { get; init; } = Array.Empty<LayerContributionEntry>();

    /// <summary>Per-layer weight Shannon entropy, effective rank proxy, and saturation summaries.</summary>
    public IReadOnlyList<WeightEntropySummary> WeightEntropies { get; init; } = Array.Empty<WeightEntropySummary>();

    /// <summary>Per-layer mantissa precision, exponent range, and ULP update-flush rate summaries.</summary>
    public IReadOnlyList<MantissaPrecisionSummary> MantissaPrecisions { get; init; } = Array.Empty<MantissaPrecisionSummary>();

    /// <summary>NLL stratification by token frequency bucket (e.g., top-100 function words vs rare tail).</summary>
    public IReadOnlyList<TokenStratificationEntry> TokenFrequencyBuckets { get; init; } = Array.Empty<TokenStratificationEntry>();

    /// <summary>NLL stratification by context position bucket (e.g., pos 0..63 vs 256..511).</summary>
    public IReadOnlyList<TokenStratificationEntry> ContextPositionBuckets { get; init; } = Array.Empty<TokenStratificationEntry>();

    // The report as plain dictionaries and lists, for ProfileReport.ToDictionary and ToJson.
    internal Dictionary<string, object?> ToDictionary() => new()
    {
        ["modelName"] = ModelName,
        ["evaluatedTokens"] = EvaluatedTokens,
        ["validationNll"] = ValidationNll,
        ["validationPerplexity"] = ValidationPerplexity,
        ["trainingNll"] = TrainingNll,
        ["referenceNll"] = ReferenceNll,
        ["generalizationGapNats"] = GeneralizationGapNats,
        ["totalGapVsReferenceNats"] = TotalGapVsReferenceNats,
        ["teacherEntropyNats"] = TeacherEntropyNats,
        ["teacherCrossEntropyNats"] = TeacherCrossEntropyNats,
        ["klDivergenceNats"] = KlDivergenceNats,
        ["layerContributions"] = LayerContributions.Select(l => new Dictionary<string, object?>
        {
            ["layerIndex"] = l.LayerIndex,
            ["layerName"] = l.LayerName,
            ["logitLensNll"] = l.LogitLensNll,
            ["deltaNllFromPrevious"] = l.DeltaNllFromPrevious,
            ["zeroAblationDeltaNll"] = l.ZeroAblationDeltaNll,
            ["activationRms"] = l.ActivationRms,
        }).ToList(),
        ["weightEntropies"] = WeightEntropies.Select(w => new Dictionary<string, object?>
        {
            ["layerName"] = w.LayerName,
            ["parameterCount"] = w.ParameterCount,
            ["nominalBitsPerWeight"] = w.NominalBitsPerWeight,
            ["empiricalEntropyBits"] = w.EmpiricalEntropyBits,
            ["entropyEfficiency"] = w.EntropyEfficiency,
            ["weightRms"] = w.WeightRms,
            ["maxAbsWeight"] = w.MaxAbsWeight,
            ["nearZeroFraction"] = w.NearZeroFraction,
            ["meanAbsRowCosine"] = w.MeanAbsRowCosine,
            ["codewordFlipRate"] = w.CodewordFlipRate,
            ["relativeUpdateNorm"] = w.RelativeUpdateNorm,
        }).ToList(),
        ["mantissaPrecisions"] = MantissaPrecisions.Select(m => new Dictionary<string, object?>
        {
            ["layerName"] = m.LayerName,
            ["parameterCount"] = m.ParameterCount,
            ["finiteCount"] = m.FiniteCount,
            ["nonFiniteCount"] = m.NonFiniteCount,
            ["targetMantissaBits"] = m.TargetMantissaBits,
            ["zeroFraction"] = m.ZeroFraction,
            ["subnormalFraction"] = m.SubnormalFraction,
            ["minExponent2"] = m.MinExponent2,
            ["maxExponent2"] = m.MaxExponent2,
            ["ulpUnderflowFlushRate"] = m.UlpUnderflowFlushRate,
        }).ToList(),
        ["tokenFrequencyBuckets"] = TokenFrequencyBuckets.Select(StratificationToDictionary).ToList(),
        ["contextPositionBuckets"] = ContextPositionBuckets.Select(StratificationToDictionary).ToList(),
    };

    private static Dictionary<string, object?> StratificationToDictionary(TokenStratificationEntry b) => new()
    {
        ["bucketLabel"] = b.BucketLabel,
        ["tokenCount"] = b.TokenCount,
        ["meanNll"] = b.MeanNll,
        ["perplexity"] = b.Perplexity,
        ["lossShare"] = b.LossShare,
    };

    /// <summary>Formats a concise human-readable reverse-math diagnostic summary.</summary>
    public string FormatSummary()
    {
        var sb = new StringBuilder();
        sb.AppendLine($"=== AiDotNet Loss Attribution Report: {ModelName} (tokens={EvaluatedTokens}) ===");
        sb.AppendLine($"  Validation NLL : {ValidationNll:F4} nats (PPL = {ValidationPerplexity:F2})");
        if (TrainingNll.HasValue)
        {
            sb.AppendLine($"  Training NLL   : {TrainingNll.Value:F4} nats | Gen Gap = {GeneralizationGapNats:F4} nats");
        }
        if (ReferenceNll.HasValue)
        {
            sb.AppendLine($"  Reference NLL  : {ReferenceNll.Value:F4} nats | Total Gap = {TotalGapVsReferenceNats:F4} nats");
        }

        if (LayerContributions.Count > 0)
        {
            sb.AppendLine("  --- Layer Contributions (Logit Lens / Ablation) ---");
            foreach (var lc in LayerContributions)
            {
                sb.AppendLine(
                    $"    L{lc.LayerIndex:D2} {lc.LayerName,-24} | lens_NLL={lc.LogitLensNll,6:F3} (dNLL={lc.DeltaNllFromPrevious,+6:F3}) | zero_ablate_dNLL={lc.ZeroAblationDeltaNll,+6:F3} | rms={lc.ActivationRms:F3}");
            }
        }

        if (WeightEntropies.Count > 0)
        {
            sb.AppendLine("  --- Weight Entropy & Redundancy ---");
            foreach (var we in WeightEntropies)
            {
                sb.AppendLine(
                    $"    {we.LayerName,-28} | params={we.ParameterCount,9} | H={we.EmpiricalEntropyBits:F3}/{we.NominalBitsPerWeight:F1}b ({we.EntropyEfficiency * 100.0:F1}%) | nearZero={we.NearZeroFraction * 100.0:F1}% | rowCos={Measured(we.MeanAbsRowCosine, "F4")}");
            }
        }

        if (MantissaPrecisions.Count > 0)
        {
            sb.AppendLine("  --- Mantissa Precision & ULP Underflow Probe ---");
            foreach (var mp in MantissaPrecisions)
            {
                sb.AppendLine(
                    $"    {mp.LayerName,-28} | mBits={mp.TargetMantissaBits,2} | exp2=[{mp.MinExponent2,4},{mp.MaxExponent2,4}] | ulpFlush={Measured(mp.UlpUnderflowFlushRate * 100.0, "F1", "%")} | subnorm={mp.SubnormalFraction * 100.0:F2}% | nonFin={mp.NonFiniteCount}");
            }
        }

        if (TokenFrequencyBuckets.Count > 0)
        {
            sb.AppendLine("  --- Token Frequency Stratification ---");
            foreach (var tb in TokenFrequencyBuckets)
            {
                sb.AppendLine(
                    $"    {tb.BucketLabel,-20} | count={tb.TokenCount,8} | meanNLL={tb.MeanNll:F4} (PPL={tb.Perplexity,7:F2}) | lossShare={tb.LossShare * 100.0:F1}%");
            }
        }

        if (ContextPositionBuckets.Count > 0)
        {
            sb.AppendLine("  --- Context Position Stratification ---");
            foreach (var pb in ContextPositionBuckets)
            {
                sb.AppendLine(
                    $"    {pb.BucketLabel,-20} | count={pb.TokenCount,8} | meanNLL={pb.MeanNll:F4} (PPL={pb.Perplexity,7:F2}) | lossShare={pb.LossShare * 100.0:F1}%");
            }
        }

        return sb.ToString();
    }

    private static string Measured(double? value, string format, string suffix = "") =>
        value is double v ? v.ToString(format, System.Globalization.CultureInfo.CurrentCulture) + suffix : "not measured";
}

/// <summary>Per-layer logit-lens and zero-ablation contribution measurement.</summary>
public sealed class LayerContributionEntry
{
    public int LayerIndex { get; init; }
    public string LayerName { get; init; } = string.Empty;
    public double LogitLensNll { get; init; }
    public double LogitLensPerplexity => Math.Exp(LogitLensNll);
    public double DeltaNllFromPrevious { get; init; }
    public double ZeroAblationDeltaNll { get; init; }
    public double ActivationRms { get; init; }
}

/// <summary>Per-layer weight Shannon entropy, near-zero sparsity, and row-cosine redundancy summary.</summary>
public sealed class WeightEntropySummary
{
    public string LayerName { get; init; } = string.Empty;
    public long ParameterCount { get; init; }
    public double NominalBitsPerWeight { get; init; }
    public double EmpiricalEntropyBits { get; init; }
    public double EntropyEfficiency => NominalBitsPerWeight > 0.0 ? Math.Min(1.0, EmpiricalEntropyBits / NominalBitsPerWeight) : 0.0;
    public double WeightRms { get; init; }
    public double MaxAbsWeight { get; init; }
    public double NearZeroFraction { get; init; }
    /// <summary>
    /// Mean absolute cosine between sampled rows of the layer's weight matrix (biases excluded), or null when the layer
    /// has no weight matrix with at least two rows and columns, so it was not measured.
    /// </summary>
    public double? MeanAbsRowCosine { get; init; }

    /// <summary>Optional fraction of discrete/quantized codes that changed on the most recent optimizer step.</summary>
    public double? CodewordFlipRate { get; init; }

    /// <summary>Optional relative parameter update norm <c>||DeltaW|| / ||W||</c> on the most recent optimizer step.</summary>
    public double? RelativeUpdateNorm { get; init; }
}

/// <summary>Per-bucket token NLL/PPL stratification entry (by frequency rank or context position).</summary>
public sealed class TokenStratificationEntry
{
    public string BucketLabel { get; init; } = string.Empty;
    public long TokenCount { get; init; }
    public double MeanNll { get; init; }
    public double Perplexity => Math.Exp(MeanNll);
    public double LossShare { get; init; }
}

/// <summary>Per-layer mantissa precision, exponent dynamic range, and ULP update-flush rate summary.</summary>
public sealed class MantissaPrecisionSummary
{
    public string LayerName { get; init; } = string.Empty;
    public long ParameterCount { get; init; }
    public long FiniteCount { get; init; }
    public long NonFiniteCount { get; init; }
    public int TargetMantissaBits { get; init; }
    public double ZeroFraction { get; init; }
    public double SubnormalFraction { get; init; }
    public int MinExponent2 { get; init; }
    public int MaxExponent2 { get; init; }
    /// <summary>
    /// Fraction of active updates smaller than half an ULP of their weight (lost to rounding), or null when no updates
    /// were supplied, so none was examined.
    /// </summary>
    public double? UlpUnderflowFlushRate { get; init; }
}
