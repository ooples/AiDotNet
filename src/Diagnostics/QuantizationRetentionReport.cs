using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Globalization;
using System.Linq;
using System.Text;

namespace AiDotNet.Diagnostics;

/// <summary>
/// Structured post-quantization retention and residual spectral diagnostic report.
/// </summary>
/// <remarks>
/// <para>
/// Decomposes quantization quality degradation into:
/// (1) overall baseline vs. quantized loss and unclamped retention ratio,
/// (2) per-layer swap-in attribution (loss recovered when restoring each layer's full-precision weights),
/// (3) layer-group / projection-family attribution (joint vs. additive recovery per layer family), and
/// (4) residual singular-value spectrum of <c>(W_ref - W_q) H^(1/2)</c> (relative Frobenius error,
/// relative Hessian-weighted error, Roy-Vetterli spectral effective rank, and top-k singular-value energy fractions).
/// </para>
/// <para><b>For Beginners:</b> After quantizing a model, this report tells you how much quality was retained,
/// which individual layers and layer families caused most of the loss increase, and whether the quantization
/// error matrix is low-rank (concentrated in a few singular directions) or spread across all dimensions.</para>
/// </remarks>
public sealed class QuantizationRetentionReport
{
    private IReadOnlyList<LayerRetentionAttribution> _layerAttributions =
        Array.AsReadOnly(Array.Empty<LayerRetentionAttribution>());

    private IReadOnlyList<GroupRetentionAttribution> _groupAttributions =
        Array.AsReadOnly(Array.Empty<GroupRetentionAttribution>());

    private IReadOnlyList<ResidualSpectralSummary> _layerResiduals =
        Array.AsReadOnly(Array.Empty<ResidualSpectralSummary>());

    /// <summary>Gets the model or architecture identifier.</summary>
    public string ModelName { get; init; } = string.Empty;

    /// <summary>Gets the number of evaluation samples used for output-space attribution (0 when weight-only).</summary>
    public int EvaluatedSamples { get; init; }

    /// <summary>Gets the name of the loss or divergence metric evaluated (e.g., <c>"KL"</c>, <c>"MSE"</c>, <c>"WeightMSE"</c>).</summary>
    public string MetricName { get; init; } = string.Empty;

    /// <summary>Gets the measured baseline (full-precision) loss on the evaluation set.</summary>
    public double BaselineLoss { get; init; }

    /// <summary>Gets the measured quantized model loss on the evaluation set.</summary>
    public double QuantizedLoss { get; init; }

    /// <summary>Gets the unclamped loss increase (<c>QuantizedLoss - BaselineLoss</c>).</summary>
    public double LossDelta => QuantizedLoss - BaselineLoss;

    /// <summary>
    /// Gets the unclamped retention ratio comparing baseline and quantized quality
    /// (<c>BaselineLoss / QuantizedLoss</c> when both are positive, or <c>exp(-LossDelta)</c> for KL/NLL
    /// divergence when <see cref="BaselineLoss"/> is zero). Never clamped to <c>[0, 1]</c>.
    /// </summary>
    public double RetentionRatio { get; init; }

    /// <summary>
    /// Gets the measured forward KL divergence <c>KL(p_ref || p_q)</c> in nats on output logits when
    /// output-space KL evaluation was performed, or <c>null</c> otherwise.
    /// </summary>
    public double? KlDivergenceNats { get; init; }

    /// <summary>Gets per-layer swap-in retention attributions ordered by <see cref="LayerRetentionAttribution.DeltaLoss"/> descending.</summary>
    public IReadOnlyList<LayerRetentionAttribution> LayerAttributions
    {
        get => _layerAttributions;
        init => _layerAttributions = value is null
            ? Array.AsReadOnly(Array.Empty<LayerRetentionAttribution>())
            : Array.AsReadOnly(value.ToArray());
    }

    /// <summary>Gets projection-family / layer-group attributions ordered by <see cref="GroupRetentionAttribution.DeltaLoss"/> descending.</summary>
    public IReadOnlyList<GroupRetentionAttribution> GroupAttributions
    {
        get => _groupAttributions;
        init => _groupAttributions = value is null
            ? Array.AsReadOnly(Array.Empty<GroupRetentionAttribution>())
            : Array.AsReadOnly(value.ToArray());
    }

    /// <summary>Gets per-layer residual spectral summaries.</summary>
    public IReadOnlyList<ResidualSpectralSummary> LayerResiduals
    {
        get => _layerResiduals;
        init => _layerResiduals = value is null
            ? Array.AsReadOnly(Array.Empty<ResidualSpectralSummary>())
            : Array.AsReadOnly(value.ToArray());
    }

    /// <summary>Gets the aggregate residual spectral summary across all quantized layers, or <c>null</c> when unavailable.</summary>
    public ResidualSpectralSummary? OverallResidual { get; init; }

    /// <summary>
    /// Gets the error message if diagnostics stopped early or covered only part of the evaluation samples, or
    /// <c>null</c> when measurement completed.
    /// </summary>
    public string? Error { get; init; }

    /// <summary>
    /// Formats a concise multi-line diagnostic summary covering overall retention, top layer attributions,
    /// layer-group attributions, and residual spectral statistics.
    /// </summary>
    /// <returns>A human-readable diagnostic summary string.</returns>
    public string FormatSummary()
    {
        var sb = new StringBuilder();
        var inv = CultureInfo.InvariantCulture;
        sb.AppendLine(string.Format(inv, "Quantization Retention Report ({0})", string.IsNullOrEmpty(ModelName) ? "Model" : ModelName));
        sb.AppendLine(string.Format(
            inv,
            "  Metric: {0} | Samples: {1} | Baseline: {2:G6} | Quantized: {3:G6} | Delta: {4} | Retention: {5:P2}",
            string.IsNullOrEmpty(MetricName) ? "N/A" : MetricName,
            EvaluatedSamples,
            BaselineLoss,
            QuantizedLoss,
            FormatSigned(LossDelta, "G6"),
            RetentionRatio));

        if (KlDivergenceNats.HasValue)
        {
            sb.AppendLine(string.Format(inv, "  Output KL (nats): {0:G6}", KlDivergenceNats.Value));
        }

        if (OverallResidual is not null)
        {
            sb.AppendLine(string.Format(
                inv,
                "  Overall Residual: RelFrob={0:G5}, RelHess={1:G5}, eRank={2:F2}",
                OverallResidual.RelativeFrobeniusError,
                OverallResidual.RelativeHessianError,
                OverallResidual.EffectiveRank));
        }

        if (GroupAttributions.Count > 0)
        {
            sb.AppendLine("  Group Attribution:");
            foreach (var g in GroupAttributions)
            {
                sb.AppendLine(string.Format(
                    inv,
                    "    {0} ({1} layers, {2} params): Delta={3}, SumLayerDelta={4}, Restored={5:G5}",
                    g.GroupName,
                    g.LayerCount,
                    g.ParameterCount,
                    FormatSigned(g.DeltaLoss, "G5"),
                    FormatSigned(g.SummedLayerDeltaLoss, "G5"),
                    g.RestoredLoss));
            }
        }

        if (LayerAttributions.Count > 0)
        {
            sb.AppendLine("  Top Layer Swap-In Attributions:");
            int shown = Math.Min(10, LayerAttributions.Count);
            for (int i = 0; i < shown; i++)
            {
                var l = LayerAttributions[i];
                sb.AppendLine(string.Format(
                    inv,
                    "    [{0}] {1} ({2}, {3} params): Delta={4}, Restored={5:G5}",
                    l.LayerIndex,
                    l.LayerName,
                    l.GroupName,
                    l.ParameterCount,
                    FormatSigned(l.DeltaLoss, "G5"),
                    l.RestoredLoss));
            }
        }

        if (!string.IsNullOrEmpty(Error))
        {
            sb.AppendLine(string.Format(inv, "  Error: {0}", Error));
        }

        return sb.ToString();
    }

    private static string FormatSigned(double value, string format)
    {
        var inv = CultureInfo.InvariantCulture;
        string formatted = value.ToString(format, inv);
        return value > 0.0 && !double.IsNaN(value) ? "+" + formatted : formatted;
    }
}

/// <summary>
/// Single-layer swap-in retention attribution: the loss recovered when restoring one layer's
/// full-precision weights inside an otherwise quantized model.
/// </summary>
public sealed class LayerRetentionAttribution
{
    /// <summary>Gets the zero-based layer index within the model.</summary>
    public int LayerIndex { get; init; }

    /// <summary>Gets the layer name.</summary>
    public string LayerName { get; init; } = string.Empty;

    /// <summary>Gets the normalized layer-family or projection-group name.</summary>
    public string GroupName { get; init; } = string.Empty;

    /// <summary>Gets the number of parameters in this layer.</summary>
    public long ParameterCount { get; init; }

    /// <summary>Gets the model loss after swapping only this layer back to full precision.</summary>
    public double RestoredLoss { get; init; }

    /// <summary>Gets the loss reduction achieved by restoring this layer (<c>QuantizedLoss - RestoredLoss</c>).</summary>
    public double DeltaLoss { get; init; }

    /// <summary>Gets <see cref="DeltaLoss"/> divided by total quantization loss delta (unclamped; 0 when total delta is 0).</summary>
    public double RelativeContribution { get; init; }
}

/// <summary>
/// Aggregated retention attribution for a layer family or projection group (e.g., attention projections or dense layers).
/// </summary>
public sealed class GroupRetentionAttribution
{
    /// <summary>Gets the normalized group or projection-family name.</summary>
    public string GroupName { get; init; } = string.Empty;

    /// <summary>Gets the number of layers in this group.</summary>
    public int LayerCount { get; init; }

    /// <summary>Gets the total parameter count across all layers in this group.</summary>
    public long ParameterCount { get; init; }

    /// <summary>Gets the model loss when all layers in this group are simultaneously restored to full precision.</summary>
    public double RestoredLoss { get; init; }

    /// <summary>Gets the joint loss reduction (<c>QuantizedLoss - RestoredLoss</c>) from restoring this group.</summary>
    public double DeltaLoss { get; init; }

    /// <summary>Gets the sum of individual single-layer <see cref="LayerRetentionAttribution.DeltaLoss"/> values in this group.</summary>
    public double SummedLayerDeltaLoss { get; init; }

    /// <summary>Gets <see cref="DeltaLoss"/> divided by total quantization loss delta (unclamped; 0 when total delta is 0).</summary>
    public double RelativeContribution { get; init; }
}

/// <summary>
/// Singular-value spectral summary of a quantization weight residual <c>(W_ref - W_q) H^(1/2)</c>.
/// </summary>
/// <remarks>
/// <para>
/// Effective rank follows Roy and Vetterli (2007), <c>eRank = exp(-sum_i p_i ln p_i)</c> where
/// <c>p_i = s_i / sum_j s_j</c> over positive singular values <c>s_i</c>. Top-k singular-value energy fractions
/// report <c>sum_{i=1..min(k,r)} s_i^2 / ||E||_F^2</c> for <c>k in {1, 4, 16, 64}</c>.
/// </para>
/// </remarks>
public sealed class ResidualSpectralSummary
{
    private IReadOnlyDictionary<int, double> _topSingularValueEnergyFractions =
        new ReadOnlyDictionary<int, double>(new Dictionary<int, double>());

    /// <summary>Gets the zero-based layer index, or <c>-1</c> for an aggregate or standalone matrix.</summary>
    public int LayerIndex { get; init; } = -1;

    /// <summary>Gets the layer name (or <c>"Overall"</c> for an aggregate summary).</summary>
    public string LayerName { get; init; } = string.Empty;

    /// <summary>Gets the matrix row count used for spectral analysis.</summary>
    public int Rows { get; init; }

    /// <summary>Gets the matrix column count used for spectral analysis.</summary>
    public int Columns { get; init; }

    /// <summary>Gets the relative Frobenius error <c>||W_ref - W_q||_F / (||W_ref||_F + eps)</c>.</summary>
    public double RelativeFrobeniusError { get; init; }

    /// <summary>Gets the relative Hessian-weighted error <c>||(W_ref - W_q) H^(1/2)||_F / (||W_ref H^(1/2)||_F + eps)</c>.</summary>
    public double RelativeHessianError { get; init; }

    /// <summary>Gets the Roy-Vetterli spectral effective rank <c>exp(-sum_i p_i ln p_i)</c> of the weighted residual.</summary>
    /// <remarks>
    /// Exact when every singular value is computed. A matrix too large for that has only its leading singular values
    /// computed; the energy of the others is then taken as spread evenly over the remaining dimensions. That is the
    /// largest effective rank the computed values allow, so for such a matrix this is an estimate from above.
    /// </remarks>
    public double EffectiveRank { get; init; }

    /// <summary>
    /// Gets the cumulative squared-singular-value energy fractions captured by the top <c>k</c>
    /// singular values for <c>k in {1, 4, 16, 64}</c>.
    /// </summary>
    public IReadOnlyDictionary<int, double> TopSingularValueEnergyFractions
    {
        get => _topSingularValueEnergyFractions;
        init
        {
            var copy = new Dictionary<int, double>();
            if (value is not null)
            {
                foreach (var kvp in value)
                {
                    copy[kvp.Key] = kvp.Value;
                }
            }

            _topSingularValueEnergyFractions = new ReadOnlyDictionary<int, double>(copy);
        }
    }
}
