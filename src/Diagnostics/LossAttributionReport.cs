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

    /// <summary>Overall validation negative log-likelihood (nats/token).</summary>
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

    /// <summary>Optional forward KL divergence <c>KL(Teacher || Student)</c> in nats (<c>ValidationNll - TeacherEntropyNats</c>).</summary>
    public double? KlDivergenceNats => TeacherEntropyNats.HasValue ? ValidationNll - TeacherEntropyNats.Value : null;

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
                    $"    {we.LayerName,-28} | params={we.ParameterCount,9} | H={we.EmpiricalEntropyBits:F3}/{we.NominalBitsPerWeight:F1}b ({we.EntropyEfficiency * 100.0:F1}%) | nearZero={we.NearZeroFraction * 100.0:F1}% | rowCos={we.MeanAbsRowCosine:F4}");
            }
        }

        if (MantissaPrecisions.Count > 0)
        {
            sb.AppendLine("  --- Mantissa Precision & ULP Underflow Probe ---");
            foreach (var mp in MantissaPrecisions)
            {
                sb.AppendLine(
                    $"    {mp.LayerName,-28} | mBits={mp.TargetMantissaBits,2} | exp2=[{mp.MinExponent2,4},{mp.MaxExponent2,4}] | ulpFlush={mp.UlpUnderflowFlushRate * 100.0:F1}% | subnorm={mp.SubnormalFraction * 100.0:F2}% | nonFin={mp.NonFiniteCount}");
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
    public double MeanAbsRowCosine { get; init; }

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
    public double UlpUnderflowFlushRate { get; init; }
}
