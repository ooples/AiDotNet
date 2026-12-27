using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Finance.Base;

/// <summary>
/// The window bookkeeping of autoregressive forecasting on <c>[batch, time, features]</c> tensors: sliding the
/// input window forward over the predictions just made, and stitching the predicted chunks into one forecast.
/// Both run as slices and one concatenation along the time axis.
/// </summary>
/// <remarks>
/// <para>
/// The results are detached: they are data for the next forward pass, not part of a gradient graph. An index that
/// the element-by-element copy would have read or written out of range is reported with the exception that copy
/// raised (<see cref="ArgumentOutOfRangeException"/>; <see cref="ArgumentException"/> for a prediction that is not
/// rank 3), before any tensor is built.
/// </para>
/// <para><b>For Beginners:</b> a forecaster that predicts a few steps at a time reaches further into the future by
/// feeding its predictions back in: drop the oldest steps of the window, append the newest predictions, predict
/// again. At the end the chunks are joined into one sequence.</para>
/// </remarks>
internal static class ForecastWindowOps
{
    private static bool IsDirectTensor<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// The next input window <c>[batch, length, features]</c>: steps <c>steps .. length - 1</c> of
    /// <paramref name="input"/> followed by the first <paramref name="steps"/> steps of
    /// <paramref name="predictions"/>.
    /// </summary>
    /// <param name="input">The current window <c>[batch, at least length, features]</c>.</param>
    /// <param name="predictions">The predictions <c>[at least batch, at least steps, at least features]</c>.</param>
    /// <param name="length">The window length.</param>
    /// <param name="steps">How many steps the window moves forward, from 0 to <paramref name="length"/>.</param>
    internal static Tensor<T> ShiftWindow<T>(Tensor<T> input, Tensor<T>? predictions, int length, int steps)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        // Predictions are read only when the window moves: with steps == 0 they may be null, as before.
        if (predictions is null && steps != 0) throw new ArgumentNullException(nameof(predictions));

        int batch = input.Shape[0], features = input.Shape[2];
        if (batch <= 0 || features <= 0)
            return new Tensor<T>([batch, length, features]);

        int keep = length - steps;
        if (steps < 0)
            throw new ArgumentOutOfRangeException(nameof(steps), "The window cannot move backwards.");
        if (keep < 0)
            throw new ArgumentOutOfRangeException(nameof(steps), "The window cannot move further than its length.");
        if (keep > 0 && input.Shape[1] < length)
            throw new ArgumentOutOfRangeException(nameof(input), "The input is shorter than the window.");
        if (steps > 0)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (predictions.Rank != 3)
                throw new ArgumentException("Predictions must be rank 3 [batch, time, features].", nameof(predictions));
            if (predictions.Shape[0] < batch || predictions.Shape[1] < steps || predictions.Shape[2] < features)
                throw new ArgumentOutOfRangeException(nameof(predictions), "The predictions do not cover the shifted steps.");
        }

        if (length == 0)
            return new Tensor<T>([batch, length, features]);

        var engine = AiDotNetEngine.Current;
        if (engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && IsDirectTensor(input)
            && (steps == 0 || (predictions is not null && IsDirectTensor(predictions))))
        {
            var result = new Tensor<T>(new[] { batch, length, features });
            var dst = result.AsWritableSpan();
            var inSpan = input.AsSpan();
            int inStrideT = features;
            int inStrideB = input.Shape[1] * inStrideT;
            int outStrideB = length * features;

            if (steps == 0)
            {
                // The input's feature stride is its own feature count, so each batch row's leading window is
                // one contiguous run: copy it whole, or all batches at once when the time extents match.
                if (inStrideB == outStrideB)
                {
                    inSpan.Slice(0, batch * outStrideB).CopyTo(dst);
                }
                else
                {
                    for (int b = 0; b < batch; b++)
                    {
                        inSpan.Slice(b * inStrideB, outStrideB).CopyTo(dst.Slice(b * outStrideB, outStrideB));
                    }
                }

                return result;
            }

            var predTensor = predictions ?? throw new ArgumentNullException(nameof(predictions));
            var predSpan = predTensor.AsSpan();
            int predStrideT = predTensor.Shape[2];
            int predStrideB = predTensor.Shape[1] * predStrideT;

            if (predStrideT == features)
            {
                int keepLen = keep * features;
                int stepLen = steps * features;
                int keepSrcOff = steps * features;
                for (int b = 0; b < batch; b++)
                {
                    int outB = b * outStrideB;
                    if (keep > 0)
                    {
                        inSpan.Slice(b * inStrideB + keepSrcOff, keepLen).CopyTo(dst.Slice(outB, keepLen));
                    }

                    predSpan.Slice(b * predStrideB, stepLen).CopyTo(dst.Slice(outB + keepLen, stepLen));
                }
            }
            else
            {
                for (int b = 0; b < batch; b++)
                {
                    int inB = b * inStrideB;
                    int predB = b * predStrideB;
                    int outB = b * outStrideB;
                    for (int t = 0; t < keep; t++)
                    {
                        inSpan.Slice(inB + (steps + t) * inStrideT, features).CopyTo(dst.Slice(outB + t * features, features));
                    }

                    for (int t = 0; t < steps; t++)
                    {
                        predSpan.Slice(predB + t * predStrideT, features).CopyTo(dst.Slice(outB + (keep + t) * features, features));
                    }
                }
            }

            return result;
        }

        using var noGrad = new NoGradScope<T>();
        if (steps == 0)
            return engine.TensorSlice(input, [0, 0, 0], [batch, length, features]).Contiguous();
        var newest = engine.TensorSlice(predictions ?? throw new ArgumentNullException(nameof(predictions)), [0, 0, 0], [batch, steps, features]);
        if (keep == 0)
            return newest.Contiguous();
        return engine.TensorConcatenate([engine.TensorSlice(input, [0, steps, 0], [batch, keep, features]), newest], 1);
    }

    /// <summary>
    /// The window after a forecast of <paramref name="steps"/> steps, in the rank of <paramref name="window"/>. When the
    /// forecast is longer than the window, the window becomes the forecast's newest steps.
    /// </summary>
    internal static Tensor<T> MoveWindow<T>(Tensor<T> window, Tensor<T> forecast, int length, int steps, int features)
    {
        if (window is null) throw new ArgumentNullException(nameof(window));
        var engine = AiDotNetEngine.Current;
        var rows = window.Rank == 3 ? window : engine.Reshape(window, new[] { 1, window.Length / features, features });
        var predicted = WithTimeAxis(forecast, rows.Shape[0], features);
        if (steps > length)
        {
            predicted = engine.TensorNarrow(predicted, 1, steps - length, length).Contiguous();
            steps = length;
        }
        var moved = ShiftWindow(rows, predicted, length, steps);
        return window.Rank == 3 ? moved : engine.Reshape(moved, new[] { length, features });
    }

    /// <summary>A flat or single-row forecast as <c>[batch, time, features]</c>; another layout is returned as it is.</summary>
    private static Tensor<T> WithTimeAxis<T>(Tensor<T> forecast, int batch, int features)
    {
        if (forecast is null) throw new ArgumentNullException(nameof(forecast));
        int row = batch * features;
        return forecast.Rank > 2 || row <= 0 || forecast.Length % row != 0
            ? forecast
            : AiDotNetEngine.Current.Reshape(forecast, new[] { batch, forecast.Length / row, features });
    }

    /// <summary>
    /// The first <paramref name="steps"/> steps of the forecast for <paramref name="window"/>, as
    /// <c>[batch, time, features]</c>; with fewer steps in it, all of it, and <paramref name="steps"/> becomes their number.
    /// </summary>
    internal static Tensor<T> LeadingSteps<T>(Tensor<T> forecast, Tensor<T> window, ref int steps, int features)
    {
        forecast = WithTimeAxis(forecast, window.Rank == 3 ? window.Shape[0] : 1, features);
        if (forecast.Rank != 3 || forecast.Shape[2] != features) return forecast;
        const int time = 1;
        steps = Math.Min(steps, forecast.Shape[time]);
        if (steps < 1) throw new InvalidOperationException("The forecast has no steps.");
        return steps == forecast.Shape[time] ? forecast : AiDotNetEngine.Current.TensorNarrow(forecast, time, 0, steps).Contiguous();
    }

    /// <summary>
    /// One forecast <c>[batch, totalSteps, features]</c> from predicted chunks: the leading steps of each chunk in
    /// order until <paramref name="totalSteps"/> are filled, zero where the chunks run out. The batch size is that
    /// of the first chunk; with no chunks the result is <c>[1, totalSteps, features]</c> of zeros.
    /// </summary>
    /// <param name="predictions">Chunks <c>[at least batch, steps, at least features]</c>.</param>
    /// <param name="totalSteps">The forecast length.</param>
    /// <param name="features">The feature count of the forecast.</param>
    internal static Tensor<T> ConcatenateLeadingSteps<T>(IReadOnlyList<Tensor<T>> predictions, int totalSteps, int features)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (predictions.Count == 0)
            return new Tensor<T>([1, totalSteps, features]);

        int batch = predictions[0].Shape[0];
        var engine = AiDotNetEngine.Current;
        if (engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && totalSteps >= 0 && batch > 0 && features > 0)
        {
            bool allDirect = true;
            int probeFilled = 0;
            for (int i = 0; i < predictions.Count; i++)
            {
                var chunk = predictions[i];
                int take = Math.Min(chunk.Shape[1], totalSteps - probeFilled);
                if (take <= 0)
                {
                    continue;
                }

                if (chunk.Rank != 3)
                {
                    throw new ArgumentException("Predictions must be rank 3 [batch, time, features].", nameof(predictions));
                }

                if (chunk.Shape[0] < batch || chunk.Shape[2] < features)
                {
                    throw new ArgumentOutOfRangeException(nameof(predictions), "A prediction is smaller than the forecast.");
                }

                if (!IsDirectTensor(chunk))
                {
                    allDirect = false;
                    break;
                }

                probeFilled += take;
            }

            if (allDirect)
            {
                var result = new Tensor<T>(new[] { batch, totalSteps, features });
                if (probeFilled > 0)
                {
                    var dst = result.AsWritableSpan();
                    int outStrideB = totalSteps * features;
                    for (int b = 0; b < batch; b++)
                    {
                        int outB = b * outStrideB;
                        int dstStep = 0;
                        for (int i = 0; i < predictions.Count; i++)
                        {
                            var chunk = predictions[i];
                            int take = Math.Min(chunk.Shape[1], totalSteps - dstStep);
                            if (take <= 0)
                            {
                                continue;
                            }

                            var src = chunk.AsSpan();
                            int srcStrideT = chunk.Shape[2];
                            int srcB = b * chunk.Shape[1] * srcStrideT;
                            int outStepOff = outB + dstStep * features;
                            if (srcStrideT == features)
                            {
                                src.Slice(srcB, take * features).CopyTo(dst.Slice(outStepOff, take * features));
                            }
                            else
                            {
                                for (int t = 0; t < take; t++)
                                {
                                    src.Slice(srcB + t * srcStrideT, features).CopyTo(dst.Slice(outStepOff + t * features, features));
                                }
                            }

                            dstStep += take;
                        }
                    }
                }

                return result;
            }
        }

        using var noGrad = new NoGradScope<T>();
        var parts = new List<Tensor<T>>();
        int filled = 0;
        foreach (var chunk in predictions)
        {
            int take = Math.Min(chunk.Shape[1], totalSteps - filled);
            if (take <= 0 || batch <= 0 || features <= 0)
                continue;
            if (chunk.Rank != 3)
                throw new ArgumentException("Predictions must be rank 3 [batch, time, features].", nameof(predictions));
            if (chunk.Shape[0] < batch || chunk.Shape[2] < features)
                throw new ArgumentOutOfRangeException(nameof(predictions), "A prediction is smaller than the forecast.");
            parts.Add(engine.TensorSlice(chunk, [0, 0, 0], [batch, take, features]));
            filled += take;
        }

        if (parts.Count == 0)
            return new Tensor<T>([batch, totalSteps, features]);   // only when no chunk contributes a step
        if (filled < totalSteps)
            parts.Add(new Tensor<T>([batch, totalSteps - filled, features]));
        return parts.Count == 1 ? parts[0].Contiguous() : engine.TensorConcatenate(parts.ToArray(), 1);
    }
}
