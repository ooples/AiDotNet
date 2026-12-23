using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Diagnostics;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Validation;

namespace AiDotNet.Deployment.Optimization.Quantization.Calibration;

/// <summary>
/// General-purpose post-quantization retention attribution and residual spectral analyzer.
/// </summary>
/// <remarks>
/// Measures overall baseline vs. quantized loss and unclamped retention ratio, single-layer and
/// projection-family swap-in loss recovery, and singular-value spectral statistics of the
/// quantization residual <c>(W_ref - W_q) H^(1/2)</c> using standard eigendecomposition and
/// randomized subspace iteration.
/// </remarks>
/// <typeparam name="T">The numeric type used by the model.</typeparam>
internal static class QuantizationRetentionAnalyzer<T>
{
    private const int MaxDiagnosticSamples = 16;
    private const int ExactGramLimit = 128;
    private const int SubspaceTargetRank = 64;
    private const int SubspaceOversampling = 16;
    private const double NormEpsilon = 1e-12;
    private static readonly int[] EnergyBuckets = { 1, 4, 16, 64 };

    /// <summary>
    /// Analyzes quantization retention, per-layer and group swap-in attribution, and residual
    /// spectral structure between <paramref name="baselineModel"/> and <paramref name="quantizedModel"/>.
    /// </summary>
    internal static QuantizationRetentionReport Analyze<TInput, TOutput>(
        IFullModel<T, TInput, TOutput> baselineModel,
        IFullModel<T, TInput, TOutput> quantizedModel,
        QuantizationConfiguration config,
        IEnumerable<TInput>? evaluationSamples = null,
        Func<IFullModel<T, TInput, TOutput>, double>? lossEvaluator = null)
    {
        Guard.NotNull(baselineModel);
        Guard.NotNull(quantizedModel);
        Guard.NotNull(config);

        string modelName = baselineModel.GetType().Name;
        var baseParams = InterfaceGuard.Parameterizable(baselineModel).GetParameters();
        var quantParams = InterfaceGuard.Parameterizable(quantizedModel).GetParameters();

        var baseDoubles = TransformQuantizationHelper.ToDoubles(baseParams);
        var quantDoubles = TransformQuantizationHelper.ToDoubles(quantParams);
        int totalParams = Math.Min(baseDoubles.Length, quantDoubles.Length);
        if (totalParams == 0)
        {
            return new QuantizationRetentionReport
            {
                ModelName = modelName,
                MetricName = "None",
                RetentionRatio = 1.0
            };
        }

        var profiler = new LayerSensitivityProfiler<T>(config);
        var slices = profiler.ExtractLayerSlices(baselineModel, totalParams);

        // Prepare evaluation function (explicit loss evaluator > output-space divergence > weight-space MSE).
        var samples = new List<TInput>();
        var baselineOutputs = new List<double[]>();
        int topK = config.QATTopKLogitCount;
        string metricName;
        double baselineLoss;
        double quantizedLoss;
        double? klNats = null;
        string? coverageError = null;
        Func<double[], double> evaluateParams;

        if (lossEvaluator is not null)
        {
            metricName = "Loss";
            baselineLoss = lossEvaluator(baselineModel);
            quantizedLoss = lossEvaluator(quantizedModel);
            evaluateParams = candidate => EvaluateWithCustomLoss(quantizedModel, candidate, lossEvaluator);
        }
        else
        {
            int attemptedSamples = 0;
            if (evaluationSamples is not null)
            {
                int limit = Math.Min(Math.Max(1, config.NumCalibrationSamples), MaxDiagnosticSamples);
                foreach (var sample in evaluationSamples.Take(limit))
                {
                    attemptedSamples++;
                    var outArr = TransformQuantizationHelper.FlattenOutput<T, TOutput>(baselineModel.Predict(sample));
                    if (outArr.Length > 0)
                    {
                        samples.Add(sample);
                        baselineOutputs.Add(outArr);
                    }
                }
            }

            // Every swap-in is scored on the samples the quantized model was scored on, so the deltas compare like with like
            // and EvaluatedSamples is the number that contributed. The metric follows from the samples that remain: one that
            // is dropped must not decide it, so a drop that changes the metric scores the rest again.
            bool useKl = false;
            double measuredKl = double.NaN;
            quantizedLoss = double.NaN;
            while (samples.Count > 0)
            {
                useKl = topK > 0 && baselineOutputs.All(o => o.Length >= 2);
                var incomparable = new List<int>();
                quantizedLoss = EvaluateOutputDivergence(quantizedModel, quantDoubles, samples, baselineOutputs, useKl ? topK : 0, out measuredKl, incomparable);
                for (int i = incomparable.Count - 1; i >= 0; i--)
                {
                    samples.RemoveAt(incomparable[i]);
                    baselineOutputs.RemoveAt(incomparable[i]);
                }

                if (incomparable.Count == 0 || useKl == (topK > 0 && baselineOutputs.All(o => o.Length >= 2))) break;
            }

            if (samples.Count > 0)
            {
                int effectiveTopK = useKl ? topK : 0;
                metricName = useKl ? "KL" : "MSE";
                baselineLoss = 0.0;
                if (useKl && !double.IsNaN(measuredKl) && !double.IsInfinity(measuredKl))
                {
                    klNats = measuredKl;
                }

                evaluateParams = candidate => EvaluateOutputDivergence(quantizedModel, candidate, samples, baselineOutputs, effectiveTopK, out _);
            }
            else
            {
                metricName = "WeightMSE";
                baselineLoss = 0.0;
                quantizedLoss = ComputeRelativeWeightMse(baseDoubles, quantDoubles, totalParams);
                evaluateParams = candidate => ComputeRelativeWeightMse(baseDoubles, candidate, totalParams);
            }

            if (samples.Count < attemptedSamples)
            {
                coverageError = $"Partial coverage: {samples.Count} of {attemptedSamples} evaluation samples gave a finite, "
                    + "shape-matched comparison; the rest are excluded from every score.";
            }
        }

        double totalLossDelta = quantizedLoss - baselineLoss;
        double retentionRatio = ComputeUnclampedRetentionRatio(baselineLoss, quantizedLoss, metricName);

        // 1. Per-layer swap-in attribution (restore one layer at a time from baseline into quantized).
        var layerAttributions = new List<LayerRetentionAttribution>(slices.Count);
        var candidateBuffer = new double[totalParams];
        var sliceGroups = new Dictionary<string, List<LayerSensitivityProfiler<T>.LayerSlice>>(StringComparer.Ordinal);
        var groupSummedDeltas = new Dictionary<string, double>(StringComparer.Ordinal);

        for (int s = 0; s < slices.Count; s++)
        {
            var slice = slices[s];
            string groupName = InferGroupName(slice.Name, slice.Category);
            if (!sliceGroups.TryGetValue(groupName, out var grpList))
            {
                grpList = new List<LayerSensitivityProfiler<T>.LayerSlice>();
                sliceGroups[groupName] = grpList;
                groupSummedDeltas[groupName] = 0.0;
            }
            grpList.Add(slice);

            Array.Copy(quantDoubles, 0, candidateBuffer, 0, totalParams);
            Array.Copy(baseDoubles, slice.Offset, candidateBuffer, slice.Offset, slice.Count);

            double restoredLoss = evaluateParams(candidateBuffer);
            double deltaLoss = quantizedLoss - restoredLoss;
            double relContrib = Math.Abs(totalLossDelta) > NormEpsilon ? deltaLoss / totalLossDelta : 0.0;
            groupSummedDeltas[groupName] += deltaLoss;

            layerAttributions.Add(new LayerRetentionAttribution
            {
                LayerIndex = slice.Index,
                LayerName = slice.Name,
                GroupName = groupName,
                ParameterCount = slice.Count,
                RestoredLoss = restoredLoss,
                DeltaLoss = deltaLoss,
                RelativeContribution = relContrib
            });
        }

        layerAttributions.Sort((a, b) => b.DeltaLoss.CompareTo(a.DeltaLoss));

        // 2. Group / projection-family joint swap-in attribution.
        var groupAttributions = new List<GroupRetentionAttribution>(sliceGroups.Count);
        foreach (var kvp in sliceGroups)
        {
            string groupName = kvp.Key;
            var grpSlices = kvp.Value;
            long grpParams = 0;
            Array.Copy(quantDoubles, 0, candidateBuffer, 0, totalParams);
            for (int i = 0; i < grpSlices.Count; i++)
            {
                var sl = grpSlices[i];
                grpParams += sl.Count;
                Array.Copy(baseDoubles, sl.Offset, candidateBuffer, sl.Offset, sl.Count);
            }

            double restoredLoss = grpSlices.Count == 1
                ? layerAttributions.First(l => l.LayerIndex == grpSlices[0].Index).RestoredLoss
                : evaluateParams(candidateBuffer);
            double deltaLoss = quantizedLoss - restoredLoss;
            double relContrib = Math.Abs(totalLossDelta) > NormEpsilon ? deltaLoss / totalLossDelta : 0.0;

            groupAttributions.Add(new GroupRetentionAttribution
            {
                GroupName = groupName,
                LayerCount = grpSlices.Count,
                ParameterCount = grpParams,
                RestoredLoss = restoredLoss,
                DeltaLoss = deltaLoss,
                SummedLayerDeltaLoss = groupSummedDeltas[groupName],
                RelativeContribution = relContrib
            });
        }

        groupAttributions.Sort((a, b) => b.DeltaLoss.CompareTo(a.DeltaLoss));

        // 3. Per-layer and overall residual spectral analysis.
        var layerResiduals = new List<ResidualSpectralSummary>(slices.Count);
        double totalRefSq = 0.0;
        double totalErrSq = 0.0;
        double weightedERankSum = 0.0;
        double weightedErrWeightSum = 0.0;
        var aggTopEnergy = new Dictionary<int, double>();
        foreach (int k in EnergyBuckets) aggTopEnergy[k] = 0.0;

        for (int s = 0; s < slices.Count; s++)
        {
            var slice = slices[s];
            ResolveMatrixShape(slice, out int rows, out int cols);
            int matCount = rows * cols;
            var refMat = new double[matCount];
            var qMat = new double[matCount];
            Array.Copy(baseDoubles, slice.Offset, refMat, 0, matCount);
            Array.Copy(quantDoubles, slice.Offset, qMat, 0, matCount);

            var summary = AnalyzeResidualMatrix(refMat, qMat, rows, cols, layerIndex: slice.Index, layerName: slice.Name);
            layerResiduals.Add(summary);

            double sliceRefSq = 0.0;
            double sliceErrSq = 0.0;
            int end = slice.Offset + matCount;
            for (int i = slice.Offset; i < end; i++)
            {
                double rv = baseDoubles[i];
                double d = rv - quantDoubles[i];
                sliceRefSq += rv * rv;
                sliceErrSq += d * d;
            }

            totalRefSq += sliceRefSq;
            totalErrSq += sliceErrSq;
            if (sliceErrSq > 0.0)
            {
                weightedERankSum += summary.EffectiveRank * sliceErrSq;
                weightedErrWeightSum += sliceErrSq;
                foreach (int k in EnergyBuckets)
                {
                    if (summary.TopSingularValueEnergyFractions.TryGetValue(k, out double frac))
                    {
                        aggTopEnergy[k] += frac * sliceErrSq;
                    }
                }
            }
        }

        var overallTopEnergy = new Dictionary<int, double>(EnergyBuckets.Length);
        foreach (int k in EnergyBuckets)
        {
            overallTopEnergy[k] = weightedErrWeightSum > 0.0 ? aggTopEnergy[k] / weightedErrWeightSum : 0.0;
        }

        double overallRelFrob = Math.Sqrt(totalErrSq) / (Math.Sqrt(totalRefSq) + NormEpsilon);
        var overallResidual = new ResidualSpectralSummary
        {
            LayerIndex = -1,
            LayerName = "Overall",
            Rows = slices.Count,
            Columns = totalParams,
            RelativeFrobeniusError = overallRelFrob,
            RelativeHessianError = overallRelFrob,
            EffectiveRank = weightedErrWeightSum > 0.0 ? weightedERankSum / weightedErrWeightSum : 0.0,
            TopSingularValueEnergyFractions = overallTopEnergy
        };

        return new QuantizationRetentionReport
        {
            ModelName = modelName,
            EvaluatedSamples = samples.Count,
            MetricName = metricName,
            BaselineLoss = baselineLoss,
            QuantizedLoss = quantizedLoss,
            RetentionRatio = retentionRatio,
            KlDivergenceNats = klNats,
            LayerAttributions = layerAttributions,
            GroupAttributions = groupAttributions,
            LayerResiduals = layerResiduals,
            OverallResidual = overallResidual,
            Error = coverageError
        };
    }

    /// <summary>
    /// Computes the residual spectral summary of <c>(W_ref - W_q) H^(1/2)</c> for a 2D weight matrix.
    /// </summary>
    /// <param name="referenceWeights">Row-major full-precision weights of length <c>rows * columns</c>.</param>
    /// <param name="quantizedWeights">Row-major quantized weights of length <c>rows * columns</c>.</param>
    /// <param name="rows">Number of matrix rows.</param>
    /// <param name="columns">Number of matrix columns.</param>
    /// <param name="hessianSqrtDiag">Optional diagonal entries of <c>H^(1/2)</c> of length <paramref name="columns"/>.</param>
    /// <param name="hessianSqrtMatrix">Optional dense <c>[columns, columns]</c> factor <c>H^(1/2)</c>.</param>
    /// <param name="layerIndex">Layer index metadata.</param>
    /// <param name="layerName">Layer name metadata.</param>
    internal static ResidualSpectralSummary AnalyzeResidualMatrix(
        double[] referenceWeights,
        double[] quantizedWeights,
        int rows,
        int columns,
        double[]? hessianSqrtDiag = null,
        double[,]? hessianSqrtMatrix = null,
        int layerIndex = -1,
        string layerName = "")
    {
        Guard.NotNull(referenceWeights);
        Guard.NotNull(quantizedWeights);
        if (rows <= 0 || columns <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(rows), "Matrix dimensions must be positive.");
        }

        int total = rows * columns;
        if (referenceWeights.Length < total || quantizedWeights.Length < total)
        {
            throw new ArgumentException("Weight arrays must have length at least rows * columns.");
        }

        var diff = new double[total];
        double refFrobSq = 0.0;
        double errFrobSq = 0.0;
        for (int i = 0; i < total; i++)
        {
            double rv = referenceWeights[i];
            double dv = rv - quantizedWeights[i];
            diff[i] = dv;
            refFrobSq += rv * rv;
            errFrobSq += dv * dv;
        }

        double relFrob = Math.Sqrt(errFrobSq) / (Math.Sqrt(refFrobSq) + NormEpsilon);

        // Form weighted residual E = (W_ref - W_q) H^(1/2) and weighted reference W_ref H^(1/2).
        double[] weightedErr;
        double relHess;
        if (hessianSqrtMatrix is not null)
        {
            if (hessianSqrtMatrix.GetLength(0) != columns || hessianSqrtMatrix.GetLength(1) != columns)
            {
                throw new ArgumentException("hessianSqrtMatrix must be [columns, columns].", nameof(hessianSqrtMatrix));
            }

            weightedErr = MultiplyRight(diff, rows, columns, hessianSqrtMatrix);
            var weightedRef = MultiplyRight(referenceWeights, rows, columns, hessianSqrtMatrix);
            double wErrSq = SumSquares(weightedErr);
            double wRefSq = SumSquares(weightedRef);
            relHess = Math.Sqrt(wErrSq) / (Math.Sqrt(wRefSq) + NormEpsilon);
        }
        else if (hessianSqrtDiag is not null)
        {
            if (hessianSqrtDiag.Length != columns)
            {
                throw new ArgumentException("hessianSqrtDiag must have length equal to columns.", nameof(hessianSqrtDiag));
            }

            weightedErr = new double[total];
            double wErrSq = 0.0;
            double wRefSq = 0.0;
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * columns;
                for (int c = 0; c < columns; c++)
                {
                    double h = hessianSqrtDiag[c];
                    double we = diff[rowOff + c] * h;
                    double wr = referenceWeights[rowOff + c] * h;
                    weightedErr[rowOff + c] = we;
                    wErrSq += we * we;
                    wRefSq += wr * wr;
                }
            }

            relHess = Math.Sqrt(wErrSq) / (Math.Sqrt(wRefSq) + NormEpsilon);
        }
        else
        {
            weightedErr = diff;
            relHess = relFrob;
        }

        double totalWeightedEnergy = SumSquares(weightedErr);
        var topFractions = new Dictionary<int, double>(EnergyBuckets.Length);
        if (totalWeightedEnergy <= 1e-30)
        {
            foreach (int k in EnergyBuckets) topFractions[k] = 0.0;
            return new ResidualSpectralSummary
            {
                LayerIndex = layerIndex,
                LayerName = layerName,
                Rows = rows,
                Columns = columns,
                RelativeFrobeniusError = relFrob,
                RelativeHessianError = relHess,
                EffectiveRank = 0.0,
                TopSingularValueEnergyFractions = topFractions
            };
        }

        double[] singularValues = ComputeSingularValuesDescending(weightedErr, rows, columns);
        double eRank = ComputeEffectiveRank(singularValues, Math.Min(rows, columns), totalWeightedEnergy);

        double cumEnergy = 0.0;
        int nextIdx = 0;
        for (int b = 0; b < EnergyBuckets.Length; b++)
        {
            int k = EnergyBuckets[b];
            int limit = Math.Min(k, singularValues.Length);
            while (nextIdx < limit)
            {
                double sv = singularValues[nextIdx++];
                cumEnergy += sv * sv;
            }

            double frac = cumEnergy / totalWeightedEnergy;
            if (frac > 1.0 && frac < 1.0 + 1e-9) frac = 1.0;
            topFractions[k] = frac;
        }

        return new ResidualSpectralSummary
        {
            LayerIndex = layerIndex,
            LayerName = layerName,
            Rows = rows,
            Columns = columns,
            RelativeFrobeniusError = relFrob,
            RelativeHessianError = relHess,
            EffectiveRank = eRank,
            TopSingularValueEnergyFractions = topFractions
        };
    }

    /// <summary>
    /// Normalizes a layer name into a projection-family / group identifier by stripping instance indices.
    /// </summary>
    internal static string InferGroupName(string layerName, LayerCategory category)
    {
        if (string.IsNullOrWhiteSpace(layerName))
        {
            return category.ToString();
        }

        // If dot-separated path (e.g., "layers.0.self_attn.q_proj"), take the last non-numeric segment.
        if (layerName.IndexOf('.') >= 0)
        {
            var parts = layerName.Split('.');
            for (int i = parts.Length - 1; i >= 0; i--)
            {
                string part = StripTrailingIndex(parts[i]);
                if (!string.IsNullOrEmpty(part))
                {
                    return part;
                }
            }
        }

        string stripped = StripTrailingIndex(layerName);
        return string.IsNullOrEmpty(stripped) ? category.ToString() : stripped;
    }

    private static string StripTrailingIndex(string name)
    {
        int end = name.Length;
        while (end > 0)
        {
            char ch = name[end - 1];
            if (char.IsDigit(ch) || ch == '_' || ch == '-' || ch == '[' || ch == ']')
            {
                end--;
            }
            else
            {
                break;
            }
        }

        return end > 0 ? name.Substring(0, end) : string.Empty;
    }

    private static double ComputeUnclampedRetentionRatio(double baselineLoss, double quantizedLoss, string metricName)
    {
        if (baselineLoss > NormEpsilon && quantizedLoss > NormEpsilon)
        {
            return baselineLoss / quantizedLoss;
        }

        if (string.Equals(metricName, "KL", StringComparison.Ordinal))
        {
            return Math.Exp(-(quantizedLoss - baselineLoss));
        }

        return 1.0 - (quantizedLoss - baselineLoss);
    }

    private static double ComputeRelativeWeightMse(double[] reference, double[] candidate, int length)
    {
        double errSq = 0.0;
        double refSq = 0.0;
        for (int i = 0; i < length; i++)
        {
            double rv = reference[i];
            double d = rv - candidate[i];
            errSq += d * d;
            refSq += rv * rv;
        }

        return errSq / (refSq + NormEpsilon);
    }

    private static double EvaluateWithCustomLoss<TInput, TOutput>(
        IFullModel<T, TInput, TOutput> templateModel,
        double[] candidateDoubles,
        Func<IFullModel<T, TInput, TOutput>, double> lossEvaluator)
    {
        IFullModel<T, TInput, TOutput>? swapped = null;
        try
        {
            swapped = CreateSwappedModel(templateModel, candidateDoubles);
            return lossEvaluator(swapped);
        }
        finally
        {
            (swapped as IDisposable)?.Dispose();
        }
    }

    /// <summary>
    /// Mean divergence of a candidate's outputs from the baseline's. With <paramref name="incomparable"/>, the indices of
    /// samples without a finite loss are collected there and the mean covers the others; without it, one such sample
    /// makes the result NaN, because a mean over a different subset is not comparable with the quantized loss.
    /// </summary>
    private static double EvaluateOutputDivergence<TInput, TOutput>(
        IFullModel<T, TInput, TOutput> templateModel,
        double[] candidateDoubles,
        List<TInput> samples,
        List<double[]> baselineOutputs,
        int topK,
        out double averageKlNats,
        List<int>? incomparable = null)
    {
        IFullModel<T, TInput, TOutput>? swapped = null;
        averageKlNats = double.NaN;
        try
        {
            swapped = CreateSwappedModel(templateModel, candidateDoubles);
            double totalLoss = 0.0;
            double totalKl = 0.0;
            int validCount = 0;
            int klCount = 0;

            for (int i = 0; i < samples.Count; i++)
            {
                var studentOut = TransformQuantizationHelper.FlattenOutput<T, TOutput>(swapped.Predict(samples[i]));
                double loss = TransformQuantizationHelper.OutputLoss(baselineOutputs[i], studentOut, topK);
                if (studentOut.Length != baselineOutputs[i].Length || double.IsNaN(loss) || double.IsInfinity(loss))
                {
                    if (incomparable is null)
                    {
                        return double.NaN;
                    }

                    incomparable.Add(i);
                    continue;
                }

                totalLoss += loss;
                validCount++;

                if (topK > 0 && baselineOutputs[i].Length >= 2)
                {
                    double kl = ComputeSoftmaxKl(baselineOutputs[i], studentOut);
                    if (!double.IsNaN(kl) && !double.IsInfinity(kl))
                    {
                        totalKl += kl;
                        klCount++;
                    }
                }
            }

            if (klCount > 0 && klCount == validCount)
            {
                averageKlNats = totalKl / klCount;
            }

            return validCount > 0 ? totalLoss / validCount : double.NaN;
        }
        finally
        {
            (swapped as IDisposable)?.Dispose();
        }
    }

    private static IFullModel<T, TInput, TOutput> CreateSwappedModel<TInput, TOutput>(
        IFullModel<T, TInput, TOutput> templateModel,
        double[] candidateDoubles)
    {
        var candidateParams = TransformQuantizationHelper.FromPadded<T>(candidateDoubles, candidateDoubles.Length);
        var copy = templateModel.DeepCopy();
        try
        {
            InterfaceGuard.Parameterizable(copy).SetParameters(candidateParams);
            return copy;
        }
        catch (Exception ex) when (ex is not OperationCanceledException && ex is not OutOfMemoryException)
        {
            (copy as IDisposable)?.Dispose();
            return InterfaceGuard.Parameterizable(templateModel).WithParameters(candidateParams);
        }
    }

    private static double ComputeSoftmaxKl(double[] refLogits, double[] qLogits)
    {
        int n = refLogits.Length;
        double maxR = refLogits[0];
        double maxQ = qLogits[0];
        for (int i = 1; i < n; i++)
        {
            if (refLogits[i] > maxR) maxR = refLogits[i];
            if (qLogits[i] > maxQ) maxQ = qLogits[i];
        }

        double sumR = 0.0;
        double sumQ = 0.0;
        for (int i = 0; i < n; i++)
        {
            sumR += Math.Exp(refLogits[i] - maxR);
            sumQ += Math.Exp(qLogits[i] - maxQ);
        }

        double logZR = maxR + Math.Log(sumR);
        double logZQ = maxQ + Math.Log(sumQ);
        double kl = 0.0;
        for (int i = 0; i < n; i++)
        {
            double logPr = refLogits[i] - logZR;
            double logPq = qLogits[i] - logZQ;
            double pr = Math.Exp(logPr);
            if (pr > 0.0)
            {
                kl += pr * (logPr - logPq);
            }
        }

        return kl;
    }

    private static void ResolveMatrixShape(LayerSensitivityProfiler<T>.LayerSlice slice, out int rows, out int cols)
    {
        if (slice.Layer is not null)
        {
            var weights = slice.Layer.GetWeights();
            if (weights is not null && weights.Length > 0 && weights.Length <= slice.Count && weights.Shape.Length >= 2)
            {
                rows = weights.Shape[0];
                cols = weights.Length / rows;
                if (rows > 0 && cols > 0 && rows * cols <= slice.Count)
                {
                    return;
                }
            }
        }

        int count = slice.Count;
        int root = (int)Math.Floor(Math.Sqrt(count));
        for (int r = root; r >= 2; r--)
        {
            if (count % r == 0)
            {
                rows = r;
                cols = count / r;
                return;
            }
        }

        rows = 1;
        cols = count;
    }

    private static double[] MultiplyRight(double[] a, int rows, int cols, double[,] b)
    {
        var result = new double[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * cols;
            for (int k = 0; k < cols; k++)
            {
                double aik = a[rowOff + k];
                if (aik == 0.0) continue;
                for (int c = 0; c < cols; c++)
                {
                    result[rowOff + c] += aik * b[k, c];
                }
            }
        }

        return result;
    }

    private static double SumSquares(double[] values)
    {
        double sum = 0.0;
        for (int i = 0; i < values.Length; i++)
        {
            double v = values[i];
            sum += v * v;
        }

        return sum;
    }

    /// <summary>
    /// Computes singular values of <paramref name="matrix"/> (<paramref name="rows"/> x <paramref name="cols"/>)
    /// sorted descending. Exact via cyclic Jacobi on the smaller Gram matrix when <c>min(rows, cols) &lt;= 128</c>,
    /// and deterministic randomized subspace iteration (top 64 singular values) for larger matrices.
    /// </summary>
    internal static double[] ComputeSingularValuesDescending(double[] matrix, int rows, int cols)
    {
        int d = Math.Min(rows, cols);
        if (d <= ExactGramLimit)
        {
            var gram = new double[d * d];
            if (rows <= cols)
            {
                // G = M M^T (rows x rows)
                for (int i = 0; i < rows; i++)
                {
                    int iOff = i * cols;
                    for (int j = i; j < rows; j++)
                    {
                        int jOff = j * cols;
                        double dot = 0.0;
                        for (int k = 0; k < cols; k++) dot += matrix[iOff + k] * matrix[jOff + k];
                        gram[i * rows + j] = dot;
                        gram[j * rows + i] = dot;
                    }
                }
            }
            else
            {
                // G = M^T M (cols x cols)
                for (int r = 0; r < rows; r++)
                {
                    int rOff = r * cols;
                    for (int i = 0; i < cols; i++)
                    {
                        double mi = matrix[rOff + i];
                        if (mi == 0.0) continue;
                        int gOff = i * cols;
                        for (int j = i; j < cols; j++) gram[gOff + j] += mi * matrix[rOff + j];
                    }
                }

                for (int i = 0; i < cols; i++)
                {
                    for (int j = 0; j < i; j++) gram[i * cols + j] = gram[j * cols + i];
                }
            }

            return SingularValuesFromSymmetricGram(gram, d);
        }

        // Randomized subspace iteration (Halko-Martinsson-Tropp 2011) for large matrices.
        int l = Math.Min(d, SubspaceTargetRank + SubspaceOversampling);
        var rng = RandomHelper.CreateSeededRandom(42);
        var q = new double[rows * l];
        // Y = M * Omega (rows x l)
        var omega = new double[cols * l];
        for (int i = 0; i < omega.Length; i++) omega[i] = NextStandardNormal(rng);
        MatMul(matrix, rows, cols, omega, l, q);
        OrthonormalizeColumnsInPlace(q, rows, l);

        // 2 power iterations: Z = M^T Q, Q = M Z
        var z = new double[cols * l];
        for (int iter = 0; iter < 2; iter++)
        {
            MatMulTransposeA(matrix, rows, cols, q, l, z);
            OrthonormalizeColumnsInPlace(z, cols, l);
            MatMul(matrix, rows, cols, z, l, q);
            OrthonormalizeColumnsInPlace(q, rows, l);
        }

        // B = Q^T M (l x cols), then G = B B^T (l x l)
        var b = new double[l * cols];
        MatMulTransposeA(q, rows, l, matrix, cols, b);
        var smallGram = new double[l * l];
        for (int i = 0; i < l; i++)
        {
            int iOff = i * cols;
            for (int j = i; j < l; j++)
            {
                int jOff = j * cols;
                double dot = 0.0;
                for (int k = 0; k < cols; k++) dot += b[iOff + k] * b[jOff + k];
                smallGram[i * l + j] = dot;
                smallGram[j * l + i] = dot;
            }
        }

        var allS = SingularValuesFromSymmetricGram(smallGram, l);
        int keep = Math.Min(SubspaceTargetRank, allS.Length);
        var topS = new double[keep];
        Array.Copy(allS, 0, topS, 0, keep);
        return topS;
    }

    private static double[] SingularValuesFromSymmetricGram(double[] gram, int n)
    {
        if (n == 1)
        {
            return new[] { Math.Sqrt(Math.Max(0.0, gram[0])) };
        }

        double scale = 0.0;
        for (int i = 0; i < gram.Length; i++)
        {
            double av = Math.Abs(gram[i]);
            if (av > scale) scale = av;
        }

        if (scale <= 0.0)
        {
            return new double[n];
        }

        double tol = 1e-15 * scale;

        // Cyclic Jacobi eigendecomposition of symmetric n x n matrix.
        int maxSweeps = 50;
        for (int sweep = 0; sweep < maxSweeps; sweep++)
        {
            double maxOff = 0.0;
            for (int p = 0; p < n - 1; p++)
            {
                int pOff = p * n;
                for (int q = p + 1; q < n; q++)
                {
                    double apq = Math.Abs(gram[pOff + q]);
                    if (apq > maxOff) maxOff = apq;
                }
            }

            if (maxOff <= tol) break;

            for (int p = 0; p < n - 1; p++)
            {
                int pOff = p * n;
                for (int q = p + 1; q < n; q++)
                {
                    double apq = gram[pOff + q];
                    if (Math.Abs(apq) <= tol) continue;

                    double app = gram[pOff + p];
                    double aqq = gram[q * n + q];
                    double tau = (aqq - app) / (2.0 * apq);
                    double t = tau >= 0.0
                        ? 1.0 / (tau + Math.Sqrt(1.0 + tau * tau))
                        : -1.0 / (-tau + Math.Sqrt(1.0 + tau * tau));
                    double c = 1.0 / Math.Sqrt(1.0 + t * t);
                    double s = t * c;

                    gram[pOff + p] = app - t * apq;
                    gram[q * n + q] = aqq + t * apq;
                    gram[pOff + q] = 0.0;
                    gram[q * n + p] = 0.0;

                    for (int r = 0; r < n; r++)
                    {
                        if (r == p || r == q) continue;
                        double arp = gram[r * n + p];
                        double arq = gram[r * n + q];
                        double nrp = c * arp - s * arq;
                        double nrq = s * arp + c * arq;
                        gram[r * n + p] = nrp;
                        gram[pOff + r] = nrp;
                        gram[r * n + q] = nrq;
                        gram[q * n + r] = nrq;
                    }
                }
            }
        }

        var sv = new double[n];
        for (int i = 0; i < n; i++)
        {
            double eig = gram[i * n + i];
            sv[i] = eig > 0.0 ? Math.Sqrt(eig) : 0.0;
        }

        Array.Sort(sv, (a, b) => b.CompareTo(a));
        return sv;
    }

    private static double ComputeEffectiveRank(double[] singularValues, int fullRankDimension, double totalEnergy)
    {
        double sum = 0.0;
        double capturedEnergy = 0.0;
        for (int i = 0; i < singularValues.Length; i++)
        {
            double s = singularValues[i];
            if (s > 0.0)
            {
                sum += s;
                capturedEnergy += s * s;
            }
        }

        int remainingDims = Math.Max(0, fullRankDimension - singularValues.Length);
        double tailEnergy = remainingDims > 0 ? Math.Max(0.0, totalEnergy - capturedEnergy) : 0.0;
        double tailSv = remainingDims > 0 && tailEnergy > 1e-30
            ? Math.Sqrt(tailEnergy / remainingDims)
            : 0.0;
        sum += remainingDims * tailSv;

        if (sum <= 1e-30) return 0.0;

        double entropy = 0.0;
        double invSum = 1.0 / sum;
        for (int i = 0; i < singularValues.Length; i++)
        {
            double s = singularValues[i];
            if (s <= 0.0) continue;
            double p = s * invSum;
            if (p > 1e-30)
            {
                entropy -= p * Math.Log(p);
            }
        }

        if (remainingDims > 0 && tailSv > 0.0)
        {
            double pTail = tailSv * invSum;
            if (pTail > 1e-30)
            {
                entropy -= remainingDims * pTail * Math.Log(pTail);
            }
        }

        return Math.Exp(entropy);
    }

    private static double NextStandardNormal(Random rng)
    {
        double u1 = Math.Max(1e-12, rng.NextDouble());
        double u2 = rng.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    private static void MatMul(double[] a, int m, int k, double[] b, int n, double[] c)
    {
        Array.Clear(c, 0, m * n);
        for (int i = 0; i < m; i++)
        {
            int aOff = i * k;
            int cOff = i * n;
            for (int p = 0; p < k; p++)
            {
                double aip = a[aOff + p];
                if (aip == 0.0) continue;
                int bOff = p * n;
                for (int j = 0; j < n; j++) c[cOff + j] += aip * b[bOff + j];
            }
        }
    }

    private static void MatMulTransposeA(double[] a, int m, int k, double[] b, int n, double[] c)
    {
        // A is m x k -> A^T is k x m; B is m x n -> C is k x n
        Array.Clear(c, 0, k * n);
        for (int p = 0; p < m; p++)
        {
            int aOff = p * k;
            int bOff = p * n;
            for (int i = 0; i < k; i++)
            {
                double api = a[aOff + i];
                if (api == 0.0) continue;
                int cOff = i * n;
                for (int j = 0; j < n; j++) c[cOff + j] += api * b[bOff + j];
            }
        }
    }

    private static void OrthonormalizeColumnsInPlace(double[] mat, int rows, int cols)
    {
        for (int j = 0; j < cols; j++)
        {
            double original = ColumnNorm(mat, rows, cols, j);
            for (int prev = 0; prev < j; prev++)
            {
                double dot = 0.0;
                for (int r = 0; r < rows; r++) dot += mat[r * cols + prev] * mat[r * cols + j];
                for (int r = 0; r < rows; r++) mat[r * cols + j] -= dot * mat[r * cols + prev];
            }

            // Relative to the column's own size, so the basis does not depend on the matrix's scale. What is left of a
            // column that depends on the earlier ones is rounding error: it is dropped, not normalized.
            double norm = ColumnNorm(mat, rows, cols, j);
            bool independent = norm > 1e-12 * original;
            for (int r = 0; r < rows; r++) mat[r * cols + j] = independent ? mat[r * cols + j] / norm : 0.0;
        }
    }

    // The largest entry is divided out first: the squares of entries below 1e-162 are zero.
    private static double ColumnNorm(double[] mat, int rows, int cols, int column)
    {
        double largest = 0.0;
        for (int r = 0; r < rows; r++) largest = Math.Max(largest, Math.Abs(mat[r * cols + column]));
        if (largest == 0.0) return 0.0;

        double sum = 0.0;
        for (int r = 0; r < rows; r++)
        {
            double v = mat[r * cols + column] / largest;
            sum += v * v;
        }

        return largest * Math.Sqrt(sum);
    }
}
