using System.Collections.Generic;
using System.Linq;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.Deployment.Optimization.Quantization.Calibration;

/// <summary>
/// Sensitivity measurement and assigned bit width for a single model layer or parameter block.
/// </summary>
public class LayerSensitivityScore
{
    /// <summary>
    /// Gets or sets the name of the profiled layer.
    /// </summary>
    public string LayerName { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the zero-based layer index within the model.
    /// </summary>
    public int LayerIndex { get; set; }

    /// <summary>
    /// Gets or sets the starting index of this layer's parameters in the model's flat parameter vector.
    /// </summary>
    public int ParameterOffset { get; set; }

    /// <summary>
    /// Gets or sets the number of parameters in this layer.
    /// </summary>
    public long ParameterCount { get; set; }

    /// <summary>
    /// Gets or sets the measured swap-in quantization sensitivity (output KL-Top / MSE divergence when only
    /// this layer is quantized, or relative weight reconstruction MSE when calibration outputs are unavailable).
    /// </summary>
    public double Sensitivity { get; set; }

    /// <summary>
    /// Gets or sets whether this layer is a bookend layer (first or last parameterized layer in the model).
    /// </summary>
    public bool IsBookend { get; set; }

    /// <summary>
    /// Gets or sets the bit width assigned by the sensitivity-guided allocator.
    /// </summary>
    public int AssignedBitWidth { get; set; }
}

/// <summary>
/// Profiles per-layer quantization sensitivity via single-layer swap-in perturbations and computes a
/// budget-preserving non-uniform per-layer bit-width allocation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Quantizing every layer to the same bit width wastes precision on tolerant middle
/// layers while starving sensitive outlier or bookend (input/output) layers. This profiler quantizes one layer
/// at a time, measures how much the model's output shifts (via KL-Top divergence or MSE on calibration samples),
/// and reallocates bits from low-sensitivity layers to high-sensitivity layers while keeping the weighted average
/// bit width at or below <see cref="QuantizationConfiguration.EffectiveBitWidth"/>.</para>
/// </remarks>
/// <typeparam name="T">The numeric type used by the model.</typeparam>
public class LayerSensitivityProfiler<T>
{
    private const int MaxSensitivitySamples = 16;
    private const double BookendPriorityMultiplier = 1.25;

    private readonly QuantizationConfiguration _config;

    /// <summary>
    /// Initializes a new instance of <see cref="LayerSensitivityProfiler{T}"/>.
    /// </summary>
    /// <param name="config">Quantization configuration supplying target bit width, bounds, and calibration settings.</param>
    public LayerSensitivityProfiler(QuantizationConfiguration config)
    {
        Guard.NotNull(config);
        _config = config;
    }

    /// <summary>
    /// Measures swap-in quantization sensitivity for each parameterized layer (or logical parameter block) in
    /// <paramref name="model"/>.
    /// </summary>
    /// <typeparam name="TInput">The model input type.</typeparam>
    /// <typeparam name="TOutput">The model output type.</typeparam>
    /// <param name="model">The trained full-precision model to profile.</param>
    /// <param name="calibrationData">Optional calibration samples used to measure output-space divergence.</param>
    /// <returns>An ordered list of per-layer sensitivity scores.</returns>
    public IReadOnlyList<LayerSensitivityScore> ProfileModel<TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model,
        IEnumerable<TInput>? calibrationData = null)
    {
        Guard.NotNull(model);

        var parameterizable = InterfaceGuard.Parameterizable(model);
        var baseParams = parameterizable.GetParameters();
        var baseDoubles = TransformQuantizationHelper.ToDoubles(baseParams);
        int totalParams = baseDoubles.Length;

        if (totalParams == 0)
        {
            return Array.Empty<LayerSensitivityScore>();
        }

        var slices = ExtractLayerSlices(model, totalParams);
        if (slices.Count == 0)
        {
            return Array.Empty<LayerSensitivityScore>();
        }

        int probeBits = Math.Max(2, Math.Min(16, _config.EffectiveBitWidth));
        int topK = _config.QATTopKLogitCount;

        // Collect baseline outputs on a bounded subset of calibration samples if available.
        var samples = new List<TInput>();
        var baselineOutputs = new List<double[]>();
        if (calibrationData is not null)
        {
            int limit = Math.Min(Math.Max(1, _config.NumCalibrationSamples), MaxSensitivitySamples);
            foreach (var sample in calibrationData.Take(limit))
            {
                try
                {
                    var output = model.Predict(sample);
                    var flat = TransformQuantizationHelper.FlattenOutput<T, TOutput>(output);
                    if (flat.Length > 0)
                    {
                        samples.Add(sample);
                        baselineOutputs.Add(flat);
                    }
                }
                catch (Exception ex) when (ex is not OperationCanceledException && ex is not OutOfMemoryException)
                {
                    // Skip samples that cannot be evaluated on this model.
                }
            }
        }

        var scores = new List<LayerSensitivityScore>(slices.Count);
        var candidateDoubles = new double[totalParams];

        for (int s = 0; s < slices.Count; s++)
        {
            var slice = slices[s];
            Array.Copy(baseDoubles, candidateDoubles, totalParams);

            double weightRelMse = QuantizeSliceInPlace(
                candidateDoubles,
                slice.Offset,
                slice.Count,
                probeBits,
                _config.UseSymmetricQuantization,
                _config.MinScaleFactor);

            double sensitivity = weightRelMse;
            if (samples.Count > 0)
            {
                double outputSensitivity = MeasureSwapInOutputDivergence(
                    model,
                    candidateDoubles,
                    samples,
                    baselineOutputs,
                    topK);
                if (!double.IsNaN(outputSensitivity) && !double.IsInfinity(outputSensitivity))
                {
                    sensitivity = outputSensitivity;
                }
            }

            scores.Add(new LayerSensitivityScore
            {
                LayerName = slice.Name,
                LayerIndex = slice.Index,
                ParameterOffset = slice.Offset,
                ParameterCount = slice.Count,
                Sensitivity = Math.Max(0.0, sensitivity),
                IsBookend = s == 0 || s == slices.Count - 1,
                AssignedBitWidth = probeBits
            });
        }

        return scores;
    }

    /// <summary>
    /// Computes a budget-preserving non-uniform per-layer bit-width allocation from measured sensitivity scores.
    /// </summary>
    /// <param name="scores">Per-layer sensitivity measurements.</param>
    /// <param name="targetBitWidth">Target average bit width (total allocated bits will not exceed <c>targetBitWidth * totalParams</c>).</param>
    /// <param name="minBitWidth">Minimum allowed bit width per layer.</param>
    /// <param name="maxBitWidth">Maximum allowed bit width per layer.</param>
    /// <returns>A dictionary mapping each layer name to its allocated bit width.</returns>
    public IReadOnlyDictionary<string, int> AllocateBitWidths(
        IReadOnlyList<LayerSensitivityScore> scores,
        int targetBitWidth,
        int minBitWidth,
        int maxBitWidth)
    {
        Guard.NotNull(scores);
        if (minBitWidth < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(minBitWidth), minBitWidth, "minBitWidth must be at least 2.");
        }
        if (maxBitWidth < minBitWidth)
        {
            throw new ArgumentOutOfRangeException(nameof(maxBitWidth), maxBitWidth, "maxBitWidth must be greater than or equal to minBitWidth.");
        }
        if (targetBitWidth < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(targetBitWidth), targetBitWidth, "targetBitWidth must be at least 2.");
        }

        var result = new Dictionary<string, int>(scores.Count);
        if (scores.Count == 0)
        {
            return result;
        }

        int clampedTarget = Math.Max(minBitWidth, Math.Min(maxBitWidth, targetBitWidth));
        int n = scores.Count;
        var bits = new int[n];
        var counts = new long[n];
        var priority = new double[n];
        long totalParams = 0;

        for (int i = 0; i < n; i++)
        {
            bits[i] = clampedTarget;
            counts[i] = Math.Max(1L, scores[i].ParameterCount);
            totalParams += counts[i];
            double baseSens = Math.Max(0.0, scores[i].Sensitivity);
            priority[i] = scores[i].IsBookend ? baseSens * BookendPriorityMultiplier : baseSens;
        }

        long maxTotalBits = (long)clampedTarget * totalParams;

        // Discrete marginal-distortion water-filling: transfer bits from lowest marginal-cost donor layers
        // to highest marginal-benefit recipient layers while strictly preserving totalBits <= maxTotalBits.
        // Under uniform quantization noise ~ 4^(-b), upgrading layer r from b to b+1 reduces distortion by
        // priority[r] * (4^(-b) - 4^(-(b+1))) = priority[r] * 3 * 4^(-(b+1)).
        // Downgrading donor d from b to b-1 increases distortion by
        // priority[d] * (4^(-(b-1)) - 4^(-b)) = priority[d] * 3 * 4^(-b).
        if (n >= 2 && minBitWidth < maxBitWidth)
        {
            int maxIterations = n * (maxBitWidth - minBitWidth) * 2;
            for (int iter = 0; iter < maxIterations; iter++)
            {
                // Pick recipient with highest marginal distortion reduction per bit.
                int bestRecipient = -1;
                double bestGainPerBit = 0.0;
                for (int r = 0; r < n; r++)
                {
                    if (bits[r] >= maxBitWidth) continue;
                    double gain = priority[r] * 3.0 * Math.Pow(4.0, -(bits[r] + 1));
                    double gainPerBit = gain / counts[r];
                    if (gainPerBit > bestGainPerBit)
                    {
                        bestGainPerBit = gainPerBit;
                        bestRecipient = r;
                    }
                }

                if (bestRecipient < 0 || bestGainPerBit <= 0.0)
                {
                    break;
                }

                long currentUsedBits = 0;
                for (int i = 0; i < n; i++) currentUsedBits += (long)bits[i] * counts[i];
                long slackBits = maxTotalBits - currentUsedBits;
                long neededBits = counts[bestRecipient] - slackBits;

                if (neededBits <= 0)
                {
                    bits[bestRecipient]++;
                    continue;
                }

                // Collect lowest marginal-cost donors (excluding recipient) to fund neededBits.
                var donorCandidates = new List<(int Index, double CostPerBit)>(n - 1);
                for (int d = 0; d < n; d++)
                {
                    if (d == bestRecipient || bits[d] <= minBitWidth) continue;
                    double cost = priority[d] * 3.0 * Math.Pow(4.0, -bits[d]);
                    donorCandidates.Add((d, cost / counts[d]));
                }

                donorCandidates.Sort((a, b) =>
                {
                    int cmp = a.CostPerBit.CompareTo(b.CostPerBit);
                    return cmp != 0 ? cmp : a.Index.CompareTo(b.Index);
                });

                long freedBits = 0;
                double totalAddedDistortion = 0.0;
                var chosenDonors = new List<int>();

                // Allow multiple 1-bit decrements across donors if needed, tracking trial bit widths.
                var trialBits = (int[])bits.Clone();
                bool progressed = true;
                while (freedBits < neededBits && progressed)
                {
                    progressed = false;
                    int bestDonor = -1;
                    double bestDonorCostPerBit = double.PositiveInfinity;
                    for (int d = 0; d < n; d++)
                    {
                        if (d == bestRecipient || trialBits[d] <= minBitWidth) continue;
                        double cost = priority[d] * 3.0 * Math.Pow(4.0, -trialBits[d]);
                        double costPerBit = cost / counts[d];
                        if (costPerBit < bestDonorCostPerBit)
                        {
                            bestDonorCostPerBit = costPerBit;
                            bestDonor = d;
                        }
                    }

                    if (bestDonor >= 0)
                    {
                        double donorCost = priority[bestDonor] * 3.0 * Math.Pow(4.0, -trialBits[bestDonor]);
                        trialBits[bestDonor]--;
                        freedBits += counts[bestDonor];
                        totalAddedDistortion += donorCost;
                        chosenDonors.Add(bestDonor);
                        progressed = true;
                    }
                }

                double recipientGain = priority[bestRecipient] * 3.0 * Math.Pow(4.0, -(bits[bestRecipient] + 1));
                if (freedBits >= neededBits && recipientGain > totalAddedDistortion * (1.0 + 1e-12))
                {
                    trialBits[bestRecipient]++;
                    bits = trialBits;
                }
                else
                {
                    break;
                }
            }
        }

        for (int i = 0; i < n; i++)
        {
            scores[i].AssignedBitWidth = bits[i];
            result[scores[i].LayerName] = bits[i];
        }

        return result;
    }

    /// <summary>
    /// Writes a per-layer bit-width allocation into <see cref="QuantizationConfiguration.CustomLayerParams"/>.
    /// Existing <see cref="LayerQuantizationParams.Skip"/> flags are preserved.
    /// </summary>
    /// <param name="config">The target configuration to update.</param>
    /// <param name="allocation">Per-layer bit widths produced by <see cref="AllocateBitWidths"/>.</param>
    public void ApplyAllocation(QuantizationConfiguration config, IReadOnlyDictionary<string, int> allocation)
    {
        Guard.NotNull(config);
        Guard.NotNull(allocation);

        foreach (var kvp in allocation)
        {
            if (config.CustomLayerParams.TryGetValue(kvp.Key, out var existing))
            {
                if (!existing.Skip)
                {
                    existing.BitWidth = kvp.Value;
                }
            }
            else
            {
                config.CustomLayerParams[kvp.Key] = new LayerQuantizationParams
                {
                    BitWidth = kvp.Value
                };
            }
        }
    }

    /// <summary>
    /// Profiles <paramref name="model"/>, computes a budget-preserving non-uniform bit-width allocation using the
    /// configured bounds, and applies it to the configuration's <see cref="QuantizationConfiguration.CustomLayerParams"/>.
    /// </summary>
    /// <typeparam name="TInput">The model input type.</typeparam>
    /// <typeparam name="TOutput">The model output type.</typeparam>
    /// <param name="model">The trained model to profile.</param>
    /// <param name="calibrationData">Optional calibration data for output-space sensitivity measurement.</param>
    /// <returns>The profiled layer scores with <see cref="LayerSensitivityScore.AssignedBitWidth"/> populated.</returns>
    public IReadOnlyList<LayerSensitivityScore> ProfileAndApply<TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model,
        IEnumerable<TInput>? calibrationData = null)
    {
        var scores = ProfileModel(model, calibrationData);
        if (scores.Count == 0)
        {
            return scores;
        }

        int minBits = _config.SensitivityMinBitWidth;
        int maxBits = Math.Max(minBits, _config.SensitivityMaxBitWidth);
        int targetBits = Math.Max(minBits, Math.Min(maxBits, _config.EffectiveBitWidth));

        var allocation = AllocateBitWidths(scores, targetBits, minBits, maxBits);
        ApplyAllocation(_config, allocation);
        return scores;
    }

    /// <summary>
    /// Quantizes a flat parameter vector using per-layer bit widths from <see cref="QuantizationConfiguration.GetBitWidthForLayer{T}"/>.
    /// Layers skipped via <see cref="QuantizationConfiguration.SkipLayers"/> or <see cref="LayerQuantizationParams.Skip"/>
    /// are left in full precision.
    /// </summary>
    internal static Vector<T> QuantizeByLayerBitWidths(
        Vector<T> parameters,
        ILayeredModel<T> layeredModel,
        QuantizationConfiguration config)
    {
        var values = TransformQuantizationHelper.ToDoubles(parameters);
        int totalParams = values.Length;
        if (totalParams == 0)
        {
            return parameters;
        }

        var layerInfos = layeredModel.GetAllLayerInfo();
        foreach (var info in layerInfos)
        {
            if (info.ParameterCount <= 0) continue;
            if (config.SkipLayers.Contains(info.Name)) continue;
            if (config.CustomLayerParams.TryGetValue(info.Name, out var custom) && custom.Skip) continue;

            int offset = Math.Max(0, info.ParameterOffset);
            int count = (int)Math.Min(info.ParameterCount, totalParams - offset);
            if (count <= 0) continue;

            int bits = Math.Max(2, Math.Min(16, config.GetBitWidthForLayer(info)));
            QuantizeSliceInPlace(values, offset, count, bits, config.UseSymmetricQuantization, config.MinScaleFactor);
        }

        return TransformQuantizationHelper.FromPadded<T>(values, totalParams);
    }

    private List<LayerSlice> ExtractLayerSlices<TInput, TOutput>(IFullModel<T, TInput, TOutput> model, int totalParams)
    {
        var slices = new List<LayerSlice>();

        if (model is ILayeredModel<T> layeredModel)
        {
            var layerInfos = layeredModel.GetAllLayerInfo();
            foreach (var info in layerInfos)
            {
                if (info.ParameterCount <= 0) continue;
                int offset = Math.Max(0, info.ParameterOffset);
                int count = (int)Math.Min(info.ParameterCount, totalParams - offset);
                if (count <= 0) continue;

                string name = string.IsNullOrWhiteSpace(info.Name)
                    ? $"layer_{info.Index}"
                    : info.Name;
                slices.Add(new LayerSlice(name, info.Index, offset, count));
            }
        }

        if (slices.Count == 0)
        {
            int blockSize = Math.Max(1, _config.GroupSize);
            if (totalParams <= blockSize)
            {
                slices.Add(new LayerSlice("model_weights", 0, 0, totalParams));
            }
            else
            {
                int idx = 0;
                for (int offset = 0; offset < totalParams; offset += blockSize)
                {
                    int count = Math.Min(blockSize, totalParams - offset);
                    slices.Add(new LayerSlice($"block_{idx}", idx, offset, count));
                    idx++;
                }
            }
        }

        return slices;
    }

    private static double QuantizeSliceInPlace(
        double[] values,
        int offset,
        int count,
        int bitWidth,
        bool symmetric,
        double minScaleFactor)
    {
        double minVal = double.MaxValue;
        double maxVal = double.MinValue;
        double absMax = 0.0;
        double sumSq = 0.0;

        int end = offset + count;
        for (int i = offset; i < end; i++)
        {
            double v = values[i];
            if (v < minVal) minVal = v;
            if (v > maxVal) maxVal = v;
            double av = Math.Abs(v);
            if (av > absMax) absMax = av;
            sumSq += v * v;
        }

        double qMin;
        double qMax;
        double scale;
        int zeroPoint;

        if (symmetric)
        {
            qMax = TransformQuantizationHelper.SymmetricQMax(bitWidth);
            qMin = -qMax;
            scale = Math.Max(absMax / qMax, minScaleFactor);
            zeroPoint = 0;
        }
        else
        {
            qMin = 0.0;
            qMax = (1 << Math.Min(bitWidth, 16)) - 1;
            scale = Math.Max((maxVal - minVal) / Math.Max(1.0, qMax), minScaleFactor);
            zeroPoint = (int)MathHelper.Clamp(Math.Round(-minVal / scale), qMin, qMax);
        }

        double errSq = 0.0;
        for (int i = offset; i < end; i++)
        {
            double orig = values[i];
            double q = MathHelper.Clamp(Math.Round(orig / scale) + zeroPoint, qMin, qMax);
            double deq = (q - zeroPoint) * scale;
            values[i] = deq;
            double d = orig - deq;
            errSq += d * d;
        }

        return errSq / (sumSq + 1e-12);
    }

    private static double MeasureSwapInOutputDivergence<TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model,
        double[] candidateDoubles,
        List<TInput> samples,
        List<double[]> baselineOutputs,
        int topK)
    {
        try
        {
            var candidateParams = TransformQuantizationHelper.FromPadded<T>(candidateDoubles, candidateDoubles.Length);
            IFullModel<T, TInput, TOutput> swappedModel;
            try
            {
                swappedModel = model.DeepCopy();
                InterfaceGuard.Parameterizable(swappedModel).SetParameters(candidateParams);
            }
            catch (Exception ex) when (ex is not OperationCanceledException && ex is not OutOfMemoryException)
            {
                swappedModel = InterfaceGuard.Parameterizable(model).WithParameters(candidateParams);
            }

            double totalLoss = 0.0;
            int validCount = 0;
            for (int i = 0; i < samples.Count; i++)
            {
                var studentOut = TransformQuantizationHelper.FlattenOutput<T, TOutput>(swappedModel.Predict(samples[i]));
                double loss = TransformQuantizationHelper.OutputLoss(baselineOutputs[i], studentOut, topK);
                if (!double.IsNaN(loss) && !double.IsInfinity(loss))
                {
                    totalLoss += loss;
                    validCount++;
                }
            }

            return validCount > 0 ? totalLoss / validCount : double.NaN;
        }
        catch (Exception ex) when (ex is not OperationCanceledException && ex is not OutOfMemoryException)
        {
            return double.NaN;
        }
    }

    private readonly struct LayerSlice
    {
        internal LayerSlice(string name, int index, int offset, int count)
        {
            Name = name;
            Index = index;
            Offset = offset;
            Count = count;
        }

        internal string Name { get; }
        internal int Index { get; }
        internal int Offset { get; }
        internal int Count { get; }
    }
}
