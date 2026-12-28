using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using AiDotNet.Validation;

namespace AiDotNet.Deployment.Optimization.Quantization.Calibration;

/// <summary>
/// Represents a single candidate quantization format for a parameter group in a Multiple-Choice Knapsack Problem (MCKP).
/// </summary>
public sealed class MixedPrecisionOption
{
    /// <summary>
    /// Initializes a new instance of <see cref="MixedPrecisionOption"/>.
    /// </summary>
    /// <param name="formatName">Human-readable format identifier (for example, <c>"INT2"</c>, <c>"INT4"</c>, <c>"FP16"</c>).</param>
    /// <param name="bytes">Total serialized byte cost of storing the group in this format (must be non-negative and finite).</param>
    /// <param name="deltaKl">Measured distortion or KL divergence increase for this format (must be finite).</param>
    public MixedPrecisionOption(string formatName, double bytes, double deltaKl)
    {
        Guard.NotNullOrWhiteSpace(formatName);
        if (double.IsNaN(bytes) || double.IsInfinity(bytes) || bytes < 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(bytes), bytes, "Bytes must be non-negative and finite.");
        }
        if (double.IsNaN(deltaKl) || double.IsInfinity(deltaKl))
        {
            throw new ArgumentOutOfRangeException(nameof(deltaKl), deltaKl, "DeltaKl must be finite.");
        }

        FormatName = formatName;
        Bytes = bytes;
        DeltaKl = deltaKl;
    }

    /// <summary>Gets the human-readable format identifier.</summary>
    public string FormatName { get; }

    /// <summary>Gets the serialized byte cost of this option.</summary>
    public double Bytes { get; }

    /// <summary>Gets the measured distortion or KL divergence increase of this option.</summary>
    public double DeltaKl { get; }
}

/// <summary>
/// Represents a parameter group (layer, KV cache slice, or tensor block) with mutually exclusive candidate formats.
/// </summary>
public sealed class MixedPrecisionGroup
{
    /// <summary>
    /// Initializes a new instance of <see cref="MixedPrecisionGroup"/>.
    /// </summary>
    /// <param name="groupName">Unique name of the parameter group.</param>
    /// <param name="options">Non-empty list of candidate quantization formats.</param>
    public MixedPrecisionGroup(string groupName, IReadOnlyList<MixedPrecisionOption> options)
    {
        Guard.NotNullOrWhiteSpace(groupName);
        Guard.NotNull(options);
        if (options.Count == 0)
        {
            throw new ArgumentException("A mixed-precision group must contain at least one option.", nameof(options));
        }

        GroupName = groupName;
        Options = options;
    }

    /// <summary>Gets the name of the parameter group.</summary>
    public string GroupName { get; }

    /// <summary>Gets the candidate quantization formats for this group.</summary>
    public IReadOnlyList<MixedPrecisionOption> Options { get; }
}

/// <summary>
/// Result of solving a mixed-precision Multiple-Choice Knapsack Problem (MCKP) under a hard byte budget.
/// </summary>
public sealed class MixedPrecisionKnapsackSolution
{
    /// <summary>
    /// Initializes a new instance of <see cref="MixedPrecisionKnapsackSolution"/>.
    /// </summary>
    public MixedPrecisionKnapsackSolution(
        double budgetBytes,
        double totalBytes,
        double totalDeltaKl,
        double lpRelaxationLowerBound,
        double optimalityGapAbs,
        double optimalityGapPct,
        bool certifiedExactIntegerOptimum,
        int branchAndBoundNodesVisited,
        int[] selectedOptionIndices,
        IReadOnlyList<string> selectedFormats)
    {
        Guard.NotNull(selectedOptionIndices);
        Guard.NotNull(selectedFormats);

        BudgetBytes = budgetBytes;
        TotalBytes = totalBytes;
        TotalDeltaKl = totalDeltaKl;
        LpRelaxationLowerBound = lpRelaxationLowerBound;
        OptimalityGapAbs = optimalityGapAbs;
        OptimalityGapPct = optimalityGapPct;
        CertifiedExactIntegerOptimum = certifiedExactIntegerOptimum;
        BranchAndBoundNodesVisited = branchAndBoundNodesVisited;
        SelectedOptionIndices = selectedOptionIndices;
        SelectedFormats = selectedFormats;
    }

    /// <summary>Gets the target byte budget.</summary>
    public double BudgetBytes { get; }

    /// <summary>Gets the total bytes used by the selected formats.</summary>
    public double TotalBytes { get; }

    /// <summary>Gets the total distortion / KL divergence of the selected formats.</summary>
    public double TotalDeltaKl { get; }

    /// <summary>Gets the exact LP-relaxation lower bound on total distortion.</summary>
    public double LpRelaxationLowerBound { get; }

    /// <summary>Gets the absolute optimality gap (<c>TotalDeltaKl - LpRelaxationLowerBound</c>).</summary>
    public double OptimalityGapAbs { get; }

    /// <summary>Gets the percentage optimality gap relative to <see cref="TotalDeltaKl"/>.</summary>
    public double OptimalityGapPct { get; }

    /// <summary>Gets whether Branch-and-Bound completed without hitting the node limit and certified global integer optimality.</summary>
    public bool CertifiedExactIntegerOptimum { get; }

    /// <summary>Gets the number of Branch-and-Bound search nodes visited.</summary>
    public int BranchAndBoundNodesVisited { get; }

    /// <summary>Gets the selected option index for each input group.</summary>
    public int[] SelectedOptionIndices { get; }

    /// <summary>Gets the selected format name for each input group.</summary>
    public IReadOnlyList<string> SelectedFormats { get; }
}

/// <summary>
/// Exact Multiple-Choice Knapsack Problem (MCKP) solver over measured <c>(Bytes, DeltaKl)</c> format tables.
/// </summary>
/// <remarks>
/// <para>
/// Combines two classical optimization stages:
/// <list type="number">
/// <item><description>Exact LP-relaxation via steepest-slope greedy over per-group lower convex hulls (Sinha &amp; Zoltners 1979).</description></item>
/// <item><description>Exact Branch-and-Bound refinement with suffix LP-bound pruning to certify a globally optimal integer assignment.</description></item>
/// </list>
/// </para>
/// </remarks>
public static class MixedPrecisionKnapsackSolver
{
    private sealed class HullPoint
    {
        public HullPoint(int origIdx, double bytes, double deltaKl)
        {
            OrigIdx = origIdx;
            Bytes = bytes;
            DeltaKl = deltaKl;
        }

        public int OrigIdx { get; }
        public double Bytes { get; }
        public double DeltaKl { get; }
    }

    private readonly struct Segment
    {
        public Segment(int group, int nextHullPos, double deltaBytes, double deltaKlGain, double slope)
        {
            Group = group;
            NextHullPos = nextHullPos;
            DeltaBytes = deltaBytes;
            DeltaKlGain = deltaKlGain;
            Slope = slope;
        }

        public int Group { get; }
        public int NextHullPos { get; }
        public double DeltaBytes { get; }
        public double DeltaKlGain { get; }
        public double Slope { get; }
    }

    private readonly struct SuffixSegment
    {
        public SuffixSegment(double deltaBytes, double deltaKlGain, double slope)
        {
            DeltaBytes = deltaBytes;
            DeltaKlGain = deltaKlGain;
            Slope = slope;
        }

        public double DeltaBytes { get; }
        public double DeltaKlGain { get; }
        public double Slope { get; }
    }

    /// <summary>
    /// Solves the exact LP relaxation of the Multiple-Choice Knapsack Problem via steepest-slope greedy over
    /// per-group lower convex hulls (Sinha &amp; Zoltners 1979) and returns a feasible integer starting solution.
    /// </summary>
    /// <param name="groups">Parameter groups with candidate formats.</param>
    /// <param name="budgetBytes">Hard byte budget.</param>
    /// <returns>
    /// A tuple containing the exact LP lower bound, feasible integer bytes used, feasible integer distortion,
    /// and the selected option indices for each group.
    /// </returns>
    public static (double LpLowerBound, double FeasibleBytes, double FeasibleKl, int[] GreedyIndices)
        SolveLpRelaxation(IReadOnlyList<MixedPrecisionGroup> groups, double budgetBytes)
    {
        Guard.NotNull(groups);
        if (groups.Count == 0)
        {
            return (0.0, 0.0, 0.0, Array.Empty<int>());
        }

        int groupCount = groups.Count;
        var hulls = new List<HullPoint>[groupCount];
        var pos = new int[groupCount];
        double baseBytes = 0.0;
        double baseKl = 0.0;

        for (int g = 0; g < groupCount; g++)
        {
            hulls[g] = BuildLowerConvexHull(groups[g].Options);
            pos[g] = 0;
            baseBytes += hulls[g][0].Bytes;
            baseKl += hulls[g][0].DeltaKl;
        }

        if (baseBytes > budgetBytes + 1e-9)
        {
            throw new InvalidOperationException(
                $"Mixed-precision knapsack problem is infeasible: minimum bytes {baseBytes:F2} exceed budget {budgetBytes:F2}.");
        }

        var segments = new List<Segment>();
        for (int g = 0; g < groupCount; g++)
        {
            var hull = hulls[g];
            for (int j = 0; j + 1 < hull.Count; j++)
            {
                double db = hull[j + 1].Bytes - hull[j].Bytes;
                double dg = hull[j].DeltaKl - hull[j + 1].DeltaKl;
                segments.Add(new Segment(g, j + 1, db, dg, dg / db));
            }
        }

        segments.Sort((a, b) => b.Slope.CompareTo(a.Slope));

        double usedBytes = baseBytes;
        double currentKl = baseKl;
        double lpKl = baseKl;
        bool lpFractionalDone = false;

        for (int i = 0; i < segments.Count; i++)
        {
            var s = segments[i];
            if (usedBytes + s.DeltaBytes <= budgetBytes + 1e-9)
            {
                pos[s.Group] = s.NextHullPos;
                usedBytes += s.DeltaBytes;
                currentKl -= s.DeltaKlGain;
                if (!lpFractionalDone)
                {
                    lpKl = currentKl;
                }
            }
            else if (!lpFractionalDone)
            {
                double frac = Clamp01((budgetBytes - usedBytes) / s.DeltaBytes);
                lpKl = currentKl - frac * s.DeltaKlGain;
                lpFractionalDone = true;
            }
        }

        var selectedOrigIndices = new int[groupCount];
        for (int g = 0; g < groupCount; g++)
        {
            selectedOrigIndices[g] = hulls[g][pos[g]].OrigIdx;
        }

        // Greedy integer polish: test remaining non-hull or smaller-delta upgrades that fit within slack.
        bool improved = true;
        while (improved)
        {
            improved = false;
            int bestGroup = -1;
            int bestOptIdx = -1;
            double bestGain = 0.0;

            for (int g = 0; g < groupCount; g++)
            {
                var cur = groups[g].Options[selectedOrigIndices[g]];
                var opts = groups[g].Options;
                for (int o = 0; o < opts.Count; o++)
                {
                    var cand = opts[o];
                    double db = cand.Bytes - cur.Bytes;
                    double dg = cur.DeltaKl - cand.DeltaKl;
                    if (dg > bestGain + 1e-15 && usedBytes + db <= budgetBytes + 1e-9)
                    {
                        bestGain = dg;
                        bestGroup = g;
                        bestOptIdx = o;
                    }
                }
            }

            if (bestGroup >= 0)
            {
                var oldOpt = groups[bestGroup].Options[selectedOrigIndices[bestGroup]];
                var newOpt = groups[bestGroup].Options[bestOptIdx];
                usedBytes += newOpt.Bytes - oldOpt.Bytes;
                currentKl -= oldOpt.DeltaKl - newOpt.DeltaKl;
                selectedOrigIndices[bestGroup] = bestOptIdx;
                improved = true;
            }
        }

        return (lpKl, usedBytes, currentKl, selectedOrigIndices);
    }

    /// <summary>
    /// Solves the mixed-precision Multiple-Choice Knapsack Problem to certified global integer optimality using
    /// LP-relaxation lower bounds and Branch-and-Bound with suffix LP-bound pruning.
    /// </summary>
    /// <param name="groups">Parameter groups with candidate formats.</param>
    /// <param name="budgetBytes">Hard byte budget.</param>
    /// <param name="maxBnbNodes">Maximum Branch-and-Bound search nodes to visit (default: 200,000).</param>
    /// <returns>The solved assignment with LP lower bound and optimality certificate.</returns>
    public static MixedPrecisionKnapsackSolution SolveExact(
        IReadOnlyList<MixedPrecisionGroup> groups,
        double budgetBytes,
        int maxBnbNodes = 200_000)
    {
        Guard.NotNull(groups);
        if (maxBnbNodes < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxBnbNodes), maxBnbNodes, "maxBnbNodes must be at least 1.");
        }
        if (groups.Count == 0)
        {
            return new MixedPrecisionKnapsackSolution(
                budgetBytes, 0.0, 0.0, 0.0, 0.0, 0.0, true, 0, Array.Empty<int>(), Array.Empty<string>());
        }

        int groupCount = groups.Count;
        var (lpLb, bestBytes, bestKl, bestIdx) = SolveLpRelaxation(groups, budgetBytes);

        if (bestKl - lpLb <= 1e-12)
        {
            return BuildSolution(groups, budgetBytes, bestBytes, bestKl, lpLb, true, 1, bestIdx);
        }

        var cleanOpts = new List<HullPoint>[groupCount];
        var suffixMinBytes = new double[groupCount + 1];
        var suffixMinKl = new double[groupCount + 1];

        for (int g = 0; g < groupCount; g++)
        {
            var sorted = groups[g].Options
                .Select((o, idx) => new HullPoint(idx, o.Bytes, o.DeltaKl))
                .OrderBy(p => p.Bytes)
                .ThenBy(p => p.DeltaKl)
                .ToList();

            var nonDom = new List<HullPoint>(sorted.Count);
            for (int i = 0; i < sorted.Count; i++)
            {
                var p = sorted[i];
                if (nonDom.Count == 0)
                {
                    nonDom.Add(p);
                    continue;
                }
                var last = nonDom[nonDom.Count - 1];
                if (Math.Abs(p.Bytes - last.Bytes) <= 1e-12) continue;
                if (p.DeltaKl >= last.DeltaKl - 1e-15) continue;
                nonDom.Add(p);
            }
            cleanOpts[g] = nonDom;
        }

        for (int g = groupCount - 1; g >= 0; g--)
        {
            suffixMinBytes[g] = suffixMinBytes[g + 1] + cleanOpts[g][0].Bytes;
            suffixMinKl[g] = suffixMinKl[g + 1] + cleanOpts[g][cleanOpts[g].Count - 1].DeltaKl;
        }

        int nodes = 0;
        bool aborted = false;
        var curIdx = new int[groupCount];
        Array.Copy(bestIdx, curIdx, groupCount);

        void Dfs(int g, double usedB, double usedKl)
        {
            if (aborted) return;
            nodes++;
            if (nodes > maxBnbNodes)
            {
                aborted = true;
                return;
            }
            if (usedB + suffixMinBytes[g] > budgetBytes + 1e-9) return;
            if (usedKl + suffixMinKl[g] >= bestKl - 1e-13) return;

            if (g == groupCount)
            {
                if (usedKl < bestKl - 1e-13)
                {
                    bestKl = usedKl;
                    bestBytes = usedB;
                    Array.Copy(curIdx, bestIdx, groupCount);
                }
                return;
            }

            if (groupCount - g >= 2 && groupCount - g <= 64)
            {
                double remBudget = budgetBytes - usedB;
                double remLb = FastSuffixLpLb(cleanOpts, g, remBudget);
                if (usedKl + remLb >= bestKl - 1e-13) return;
            }

            var opts = cleanOpts[g];
            for (int j = opts.Count - 1; j >= 0; j--)
            {
                double nb = usedB + opts[j].Bytes;
                if (nb + suffixMinBytes[g + 1] > budgetBytes + 1e-9) continue;
                curIdx[g] = opts[j].OrigIdx;
                Dfs(g + 1, nb, usedKl + opts[j].DeltaKl);
            }
        }

        Dfs(0, 0.0, 0.0);

        return BuildSolution(groups, budgetBytes, bestBytes, bestKl, lpLb, !aborted, nodes, bestIdx);
    }

    private static List<HullPoint> BuildLowerConvexHull(IReadOnlyList<MixedPrecisionOption> opts)
    {
        var sorted = opts
            .Select((o, idx) => new HullPoint(idx, o.Bytes, o.DeltaKl))
            .OrderBy(p => p.Bytes)
            .ThenBy(p => p.DeltaKl)
            .ToList();

        var nonDom = new List<HullPoint>(sorted.Count);
        for (int i = 0; i < sorted.Count; i++)
        {
            var p = sorted[i];
            if (nonDom.Count == 0)
            {
                nonDom.Add(p);
                continue;
            }
            var last = nonDom[nonDom.Count - 1];
            if (Math.Abs(p.Bytes - last.Bytes) <= 1e-12) continue;
            if (p.DeltaKl >= last.DeltaKl - 1e-15) continue;
            nonDom.Add(p);
        }

        var hull = new List<HullPoint>(nonDom.Count);
        for (int i = 0; i < nonDom.Count; i++)
        {
            var p = nonDom[i];
            while (hull.Count >= 2)
            {
                var a = hull[hull.Count - 2];
                var b = hull[hull.Count - 1];
                double slopeAb = (b.DeltaKl - a.DeltaKl) / (b.Bytes - a.Bytes);
                double slopeBp = (p.DeltaKl - b.DeltaKl) / (p.Bytes - b.Bytes);
                if (slopeBp <= slopeAb + 1e-15)
                {
                    hull.RemoveAt(hull.Count - 1);
                }
                else
                {
                    break;
                }
            }
            hull.Add(p);
        }

        return hull;
    }

    private static double FastSuffixLpLb(List<HullPoint>[] cleanOpts, int startG, double remBudget)
    {
        int groupCount = cleanOpts.Length;
        double baseB = 0.0;
        double baseKl = 0.0;
        var segs = new List<SuffixSegment>((groupCount - startG) * 3);

        for (int g = startG; g < groupCount; g++)
        {
            var nd = cleanOpts[g];
            var hull = new List<HullPoint>(nd.Count);
            for (int i = 0; i < nd.Count; i++)
            {
                var p = nd[i];
                while (hull.Count >= 2)
                {
                    var a = hull[hull.Count - 2];
                    var b = hull[hull.Count - 1];
                    if ((p.DeltaKl - b.DeltaKl) / (p.Bytes - b.Bytes) <= (b.DeltaKl - a.DeltaKl) / (b.Bytes - a.Bytes) + 1e-15)
                    {
                        hull.RemoveAt(hull.Count - 1);
                    }
                    else
                    {
                        break;
                    }
                }
                hull.Add(p);
            }

            baseB += hull[0].Bytes;
            baseKl += hull[0].DeltaKl;
            for (int j = 0; j + 1 < hull.Count; j++)
            {
                double db = hull[j + 1].Bytes - hull[j].Bytes;
                double dg = hull[j].DeltaKl - hull[j + 1].DeltaKl;
                segs.Add(new SuffixSegment(db, dg, dg / db));
            }
        }

        if (baseB > remBudget + 1e-9) return double.PositiveInfinity;
        segs.Sort((a, b) => b.Slope.CompareTo(a.Slope));

        double used = baseB;
        double kl = baseKl;
        for (int i = 0; i < segs.Count; i++)
        {
            var s = segs[i];
            if (used + s.DeltaBytes <= remBudget + 1e-9)
            {
                used += s.DeltaBytes;
                kl -= s.DeltaKlGain;
            }
            else
            {
                double frac = Clamp01((remBudget - used) / s.DeltaBytes);
                kl -= frac * s.DeltaKlGain;
                break;
            }
        }

        return kl;
    }

    private static MixedPrecisionKnapsackSolution BuildSolution(
        IReadOnlyList<MixedPrecisionGroup> groups,
        double budget,
        double usedB,
        double kl,
        double lpLb,
        bool exact,
        int nodes,
        int[] sel)
    {
        double gapAbs = Math.Max(0.0, kl - lpLb);
        double gapPct = kl > 1e-15 ? 100.0 * gapAbs / kl : 0.0;
        var fmts = new string[groups.Count];
        for (int g = 0; g < groups.Count; g++)
        {
            fmts[g] = groups[g].Options[sel[g]].FormatName;
        }

        return new MixedPrecisionKnapsackSolution(budget, usedB, kl, lpLb, gapAbs, gapPct, exact, nodes, sel, fmts);
    }

    private static double Clamp01(double value) => value < 0.0 ? 0.0 : (value > 1.0 ? 1.0 : value);
}

/// <summary>
/// Computes normalized token-level KL calibration weights that up-weight reasoning, arithmetic, numeric, and
/// final-answer tokens (<c>answerWeight &gt; reasoningWeight &gt; fillerWeight</c>) with mean weight equal to 1.0.
/// </summary>
public static class ReasoningTraceKlWeighter
{
    private static readonly Regex NumOrOpRegex = new(@"^[\d\.\+\-\*\/=<>%#\(\)]+$", RegexOptions.Compiled);
    private static readonly HashSet<string> ReasoningMarkers = new(StringComparer.OrdinalIgnoreCase)
    {
        "therefore", "thus", "hence", "because", "so", "equals", "total", "sum", "difference",
        "product", "step", "answer", "####", "=>", "if", "then", "prove", "let"
    };

    /// <summary>
    /// Computes normalized per-token KL weights whose arithmetic mean is 1.0.
    /// </summary>
    /// <param name="tokenTexts">Sequence of decoded token strings.</param>
    /// <param name="reasoningWeight">Relative weight for numeric, operator, and logical-connector tokens.</param>
    /// <param name="answerWeight">Relative weight for final-answer zone tokens (at and after <c>"####"</c>).</param>
    /// <param name="fillerWeight">Relative weight for standard prose tokens.</param>
    /// <returns>Normalized per-token weight array of length <c>tokenTexts.Count</c>.</returns>
    public static double[] ComputeTokenWeights(
        IReadOnlyList<string> tokenTexts,
        double reasoningWeight = 3.0,
        double answerWeight = 5.0,
        double fillerWeight = 1.0)
    {
        Guard.NotNull(tokenTexts);
        if (reasoningWeight <= 0.0 || double.IsNaN(reasoningWeight) || double.IsInfinity(reasoningWeight))
        {
            throw new ArgumentOutOfRangeException(nameof(reasoningWeight), reasoningWeight, "Weight must be positive and finite.");
        }
        if (answerWeight <= 0.0 || double.IsNaN(answerWeight) || double.IsInfinity(answerWeight))
        {
            throw new ArgumentOutOfRangeException(nameof(answerWeight), answerWeight, "Weight must be positive and finite.");
        }
        if (fillerWeight <= 0.0 || double.IsNaN(fillerWeight) || double.IsInfinity(fillerWeight))
        {
            throw new ArgumentOutOfRangeException(nameof(fillerWeight), fillerWeight, "Weight must be positive and finite.");
        }

        int n = tokenTexts.Count;
        var weights = new double[n];
        if (n == 0) return weights;

        bool inAnswerZone = false;
        double sum = 0.0;
        for (int i = 0; i < n; i++)
        {
            string t = (tokenTexts[i] ?? string.Empty).Trim();
            if (t.IndexOf("####", StringComparison.Ordinal) >= 0)
            {
                inAnswerZone = true;
            }

            double w = fillerWeight;
            if (inAnswerZone)
            {
                w = answerWeight;
            }
            else if (t.Length > 0 && (NumOrOpRegex.IsMatch(t) || ReasoningMarkers.Contains(t)))
            {
                w = reasoningWeight;
            }

            weights[i] = w;
            sum += w;
        }

        double norm = n / Math.Max(sum, 1e-30);
        for (int i = 0; i < n; i++)
        {
            weights[i] *= norm;
        }
        return weights;
    }

    /// <summary>
    /// Computes the weighted average KL divergence over token-level KL values and weights.
    /// </summary>
    /// <param name="tokenKls">Per-token KL divergence values.</param>
    /// <param name="tokenWeights">Corresponding per-token weights.</param>
    /// <returns>The weighted mean KL divergence, or 0 when empty.</returns>
    public static double ComputeWeightedKl(ReadOnlySpan<double> tokenKls, ReadOnlySpan<double> tokenWeights)
    {
        int n = Math.Min(tokenKls.Length, tokenWeights.Length);
        if (n == 0) return 0.0;

        double num = 0.0;
        double den = 0.0;
        for (int i = 0; i < n; i++)
        {
            num += tokenKls[i] * tokenWeights[i];
            den += tokenWeights[i];
        }

        return den > 0.0 ? num / den : 0.0;
    }
}
