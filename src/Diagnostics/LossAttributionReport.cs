using System.Globalization;
using System.Text;

namespace AiDotNet.Diagnostics;

/// <summary>
/// Structured reverse-attribution diagnostic report that decomposes a language or sequence model's
/// negative log-likelihood (NLL) and perplexity (PPL) into additive, measurable causes:
/// generalization gap, held-out token NLL and the information the model stores about the targets, per-layer
/// zero-ablation deltas, per-layer FP16 bit-plane sensitivity, weight Shannon entropy &amp; redundancy, the exact
/// entropy of the stored FP16 bit patterns, and token-frequency / context-position error stratification.
/// </summary>
/// <remarks>
/// <para>
/// When the builder fills the report every number is measured on the trained model; a section that was not measured
/// stays empty (lists) or null (values), with the reason in <see cref="Notes"/>.
/// </para>
/// <para><b>For Beginners:</b> This report answers "where does my model's loss come from?". It tells you how many
/// bits of information about the held-out answers the model has learned, how much each layer matters (by switching it
/// off), how much each bit of each 16-bit weight matters (by scrambling it), and which kinds of tokens (rare or
/// frequent, early or late in the sequence) contribute most of the loss.</para>
/// </remarks>
public sealed class LossAttributionReport
{
    /// <summary>Model or checkpoint identifier.</summary>
    public string ModelName { get; init; } = string.Empty;

    /// <summary>Total evaluated token count of <see cref="ValidationNll"/>.</summary>
    public long EvaluatedTokens { get; init; }

    /// <summary>
    /// Overall validation negative log-likelihood (nats/token) of the build's own validation predictions. When the
    /// builder fills the report, NaN unless the model's loss is a cross-entropy (a negative log-likelihood) and the build
    /// produced validation predictions. <see cref="TokenNll"/> is the same quantity re-measured on
    /// <see cref="EvaluationSplit"/> with the trained model.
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

    /// <summary>
    /// Which held-out data the measured evaluation sections (<see cref="TokenNll"/>, <see cref="LayerContributions"/>,
    /// <see cref="BitPlaneSensitivities"/> and the stratification buckets) were measured on: <c>"test"</c> (preferred,
    /// because the validation split drives early stopping and best-model selection), <c>"validation"</c> when there is
    /// no test split, <c>"streaming-validation"</c> on the streaming path, or <c>null</c> when no held-out data was
    /// available.
    /// </summary>
    public string? EvaluationSplit { get; init; }

    /// <summary>
    /// The error that stopped the measurement, or <c>null</c> when it completed. A failure never fails the build: the
    /// model is restored and the sections measured before the failure are kept.
    /// </summary>
    public string? Error { get; init; }

    /// <summary>
    /// Why sections were skipped or limited (no held-out data, an unsupported loss or output, the logit budget, ignored
    /// targets, excluded tokens, the source of the frequency ranks).
    /// </summary>
    public IReadOnlyList<string> Notes { get; init; } = Array.Empty<string>();

    /// <summary>
    /// The number of held-out samples (leading-dimension rows of the evaluation input) the measured evaluation ran on,
    /// or <c>null</c> when no evaluation was performed.
    /// </summary>
    public int? EvaluatedSamples { get; init; }

    /// <summary>
    /// The held-out token NLL and stored-information summary on <see cref="EvaluationSplit"/>, or <c>null</c> when it
    /// could not be measured.
    /// </summary>
    public TokenNllSummary? TokenNll { get; init; }

    /// <summary>
    /// Per-layer contribution entries: the NLL change when every parameter of the layer is set to zero
    /// (<see cref="LayerContributionEntry.ZeroAblationDeltaNll"/>), measured for up to
    /// <c>ProfilingConfig.LossAttributionMaxLayers</c> parameterized layers. Empty when not measured.
    /// </summary>
    public IReadOnlyList<LayerContributionEntry> LayerContributions { get; init; } = Array.Empty<LayerContributionEntry>();

    /// <summary>Per-layer weight Shannon entropy, effective rank proxy, and saturation summaries.</summary>
    public IReadOnlyList<WeightEntropySummary> WeightEntropies { get; init; } = Array.Empty<WeightEntropySummary>();

    /// <summary>
    /// The exact empirical entropy of the stored FP16 bit pattern of each parameter tensor (every top-level layer's
    /// tensors, extra trainable layers and tensors, and registered components), or <c>null</c> when it was not measured.
    /// </summary>
    public IReadOnlyList<WeightBitEntropy>? WeightBitEntropies { get; init; }

    /// <summary>Per-layer mantissa precision, exponent range, and ULP update-flush rate summaries.</summary>
    public IReadOnlyList<MantissaPrecisionSummary> MantissaPrecisions { get; init; } = Array.Empty<MantissaPrecisionSummary>();

    /// <summary>
    /// The per-layer FP16 bit-plane sensitivities, or <c>null</c> when the opt-in probe was not requested or could not
    /// be measured.
    /// </summary>
    public IReadOnlyList<LayerBitPlaneSensitivity>? BitPlaneSensitivities { get; init; }

    /// <summary>
    /// NLL stratification by the frequency rank of the target class (rank 0 is the most frequent). The ranks come from
    /// the training targets when the build holds them, otherwise from the evaluated targets themselves (recorded in
    /// <see cref="Notes"/>); ties are broken by the smaller class index. Empty when not measured.
    /// </summary>
    public IReadOnlyList<TokenStratificationEntry> TokenFrequencyBuckets { get; init; } = Array.Empty<TokenStratificationEntry>();

    /// <summary>
    /// NLL stratification by context position (the middle axis of a rank-3 <c>[batch, positions, classes]</c> output).
    /// Empty when not measured, including for any other output rank.
    /// </summary>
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
        ["evaluationSplit"] = EvaluationSplit,
        ["error"] = Error,
        ["notes"] = Notes.ToList(),
        ["evaluatedSamples"] = EvaluatedSamples,
        ["tokenNll"] = TokenNll is not { } t ? null : new Dictionary<string, object?>
        {
            ["scoredTokens"] = t.ScoredTokens,
            ["ignoredTokens"] = t.IgnoredTokens,
            ["vocabularySize"] = t.VocabularySize,
            ["totalNllNats"] = t.TotalNllNats,
            ["meanNllNats"] = t.MeanNllNats,
            ["uniformBitsPerToken"] = t.UniformBitsPerToken,
            ["storedInformationBits"] = t.StoredInformationBits,
            ["storedInformationBitsPerToken"] = t.StoredInformationBitsPerToken,
        },
        ["layerContributions"] = LayerContributions.Select(l => new Dictionary<string, object?>
        {
            ["layerIndex"] = l.LayerIndex,
            ["layerName"] = l.LayerName,
            ["parameterCount"] = l.ParameterCount,
            ["logitLensNll"] = l.LogitLensNll,
            ["deltaNllFromPrevious"] = l.DeltaNllFromPrevious,
            ["baselineNll"] = l.BaselineNll,
            ["zeroAblatedNll"] = l.ZeroAblatedNll,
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
        ["weightBitEntropies"] = WeightBitEntropies?.Select(e => new Dictionary<string, object?>
        {
            ["name"] = e.Name,
            ["parameterCount"] = e.ParameterCount,
            ["distinctPatterns"] = e.DistinctPatterns,
            ["plugInEntropyBits"] = e.PlugInEntropyBits,
            ["millerMadowEntropyBits"] = e.MillerMadowEntropyBits,
            ["sampleSizeBoundBits"] = e.SampleSizeBoundBits,
            ["signEntropyBits"] = e.SignEntropyBits,
            ["exponentEntropyBits"] = e.ExponentEntropyBits,
            ["mantissaEntropyBits"] = e.MantissaEntropyBits,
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
        ["bitPlaneSensitivities"] = BitPlaneSensitivities?.Select(p => new Dictionary<string, object?>
        {
            ["layerIndex"] = p.LayerIndex,
            ["layerName"] = p.LayerName,
            ["parameterCount"] = p.ParameterCount,
            ["fp16BaselineNllNats"] = p.Fp16BaselineNllNats,
            ["fp16BaselineRefitNllNats"] = p.Fp16BaselineRefitNllNats,
            ["fp16BaselineInverseTemperature"] = p.Fp16BaselineInverseTemperature,
            ["bits"] = p.Bits.Select(b => new Dictionary<string, object?>
            {
                ["bitIndex"] = b.BitIndex,
                ["field"] = b.Field,
                ["probedNllNats"] = b.ProbedNllNats,
                ["deltaNllNats"] = b.DeltaNllNats,
                ["refitNllNats"] = b.RefitNllNats,
                ["refitInverseTemperature"] = b.RefitInverseTemperature,
                ["boundedDeltaNllNats"] = b.BoundedDeltaNllNats,
            }).ToList(),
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
        var c = CultureInfo.InvariantCulture;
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

        if (EvaluationSplit is not null || EvaluatedSamples.HasValue)
        {
            sb.AppendLine(string.Format(c, "  Evaluation     : split={0} samples={1}", EvaluationSplit ?? "n/a",
                EvaluatedSamples.HasValue ? EvaluatedSamples.Value.ToString(c) : "n/a"));
        }
        if (Error is not null) sb.AppendLine("  error: " + Error);
        foreach (var note in Notes) sb.AppendLine("  note: " + note);
        if (TokenNll is { } t)
        {
            sb.AppendLine(string.Format(c,
                "  tokens={0} V={1} meanNLL={2:F4} nats  information={3:F1} bits ({4:F4} bits/token of {5:F4})",
                t.ScoredTokens, t.VocabularySize, t.MeanNllNats, t.StoredInformationBits,
                t.StoredInformationBitsPerToken, t.UniformBitsPerToken));
        }

        if (LayerContributions.Count > 0)
        {
            sb.AppendLine("  --- Layer Contributions (zero-ablation: all parameters of the layer set to 0) ---");
            foreach (var lc in LayerContributions)
            {
                sb.AppendLine(string.Format(c,
                    "    L{0:D2} {1,-24} | params={2,9} | zero_ablate_dNLL={3:+0.0000;-0.0000} | lens_NLL={4} | rms={5}",
                    lc.LayerIndex, lc.LayerName, lc.ParameterCount, lc.ZeroAblationDeltaNll,
                    Measured(lc.LogitLensNll, "F3"), Measured(lc.ActivationRms, "F3")));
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

        if (WeightBitEntropies is { Count: > 0 } bitEntropies)
        {
            sb.AppendLine("  --- FP16 stored-bit entropy (bits per weight) ---");
            foreach (var e in bitEntropies)
            {
                sb.AppendLine(string.Format(c,
                    "    {0,-32} n={1,9} H={2:F3} H_MM={3:F3} log2(n)={4:F2} sign={5:F3} exp={6:F3} mant={7:F3}",
                    e.Name, e.ParameterCount, e.PlugInEntropyBits, e.MillerMadowEntropyBits, e.SampleSizeBoundBits,
                    e.SignEntropyBits, e.ExponentEntropyBits, e.MantissaEntropyBits));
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

/// <summary>
/// The measured evaluation sections of a <see cref="LossAttributionReport"/> while they are being measured: filled
/// section by section, so the sections measured before a failure are kept, then frozen into the report.
/// </summary>
internal sealed class LossAttributionMeasurement
{
    private readonly List<string> _notes = new();

    public string ModelName { get; set; } = string.Empty;
    public string? EvaluationSplit { get; set; }
    public string? Error { get; set; }
    public IReadOnlyList<string> Notes => _notes;
    public int? EvaluatedSamples { get; set; }
    public TokenNllSummary? TokenNll { get; set; }
    public IReadOnlyList<WeightBitEntropy>? WeightBitEntropies { get; set; }
    public List<LayerContributionEntry>? LayerContributions { get; set; }
    public List<LayerBitPlaneSensitivity>? BitPlaneSensitivities { get; set; }
    public IReadOnlyList<TokenStratificationEntry>? TokenFrequencyBuckets { get; set; }
    public IReadOnlyList<TokenStratificationEntry>? ContextPositionBuckets { get; set; }

    public void AddNote(string note)
    {
        if (!string.IsNullOrEmpty(note)) _notes.Add(note);
    }

    /// <summary>The report with these measured sections and the given build-prediction and weight sections.</summary>
    public LossAttributionReport ToReport(
        double validationNll = double.NaN,
        double? trainingNll = null,
        long evaluatedTokens = 0,
        IReadOnlyList<WeightEntropySummary>? weightEntropies = null,
        IReadOnlyList<MantissaPrecisionSummary>? mantissaPrecisions = null) => new()
        {
            ModelName = ModelName,
            EvaluatedTokens = evaluatedTokens,
            ValidationNll = validationNll,
            TrainingNll = trainingNll,
            EvaluationSplit = EvaluationSplit,
            Error = Error,
            Notes = _notes.ToArray(),
            EvaluatedSamples = EvaluatedSamples,
            TokenNll = TokenNll,
            LayerContributions = LayerContributions?.ToArray() ?? Array.Empty<LayerContributionEntry>(),
            WeightEntropies = weightEntropies ?? Array.Empty<WeightEntropySummary>(),
            WeightBitEntropies = WeightBitEntropies,
            MantissaPrecisions = mantissaPrecisions ?? Array.Empty<MantissaPrecisionSummary>(),
            BitPlaneSensitivities = BitPlaneSensitivities?.ToArray(),
            TokenFrequencyBuckets = TokenFrequencyBuckets ?? Array.Empty<TokenStratificationEntry>(),
            ContextPositionBuckets = ContextPositionBuckets ?? Array.Empty<TokenStratificationEntry>(),
        };
}

/// <summary>Per-layer contribution measurement: the NLL change when the layer's parameters are set to zero.</summary>
public sealed class LayerContributionEntry
{
    /// <summary>The layer's index in the model's layer list.</summary>
    public int LayerIndex { get; init; }

    /// <summary>The layer name.</summary>
    public string LayerName { get; init; } = string.Empty;

    /// <summary>The number of parameters of the layer.</summary>
    public long ParameterCount { get; init; }

    /// <summary>The logit-lens NLL (nats) read out after this layer, or null when it was not measured.</summary>
    public double? LogitLensNll { get; init; }

    /// <summary><c>exp(LogitLensNll)</c>, or null when the logit-lens NLL was not measured.</summary>
    public double? LogitLensPerplexity => LogitLensNll.HasValue ? Math.Exp(LogitLensNll.Value) : null;

    /// <summary>The logit-lens NLL change from the previous layer, or null when it was not measured.</summary>
    public double? DeltaNllFromPrevious { get; init; }

    /// <summary>The mean NLL (nats) of the unmodified model.</summary>
    public double BaselineNll { get; init; }

    /// <summary>The mean NLL (nats) with every parameter of the layer set to zero.</summary>
    public double ZeroAblatedNll { get; init; }

    /// <summary><c>ZeroAblatedNll - BaselineNll</c>: the NLL the layer's parameters remove.</summary>
    public double ZeroAblationDeltaNll { get; init; }

    /// <summary>The RMS of the layer's output activations, or null when it was not measured.</summary>
    public double? ActivationRms { get; init; }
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
    /// <summary>The mean NLL (nats) of the bucket, or 0 when the bucket is empty.</summary>
    public double MeanNll { get; init; }
    public double Perplexity => Math.Exp(MeanNll);
    /// <summary>The bucket's share of the total NLL.</summary>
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
