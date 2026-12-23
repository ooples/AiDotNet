using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// Whole-tensor building blocks shared by the windowed sound-event detectors (AST, AudioMAE, BEATs,
/// CLAP, EAT, PANNs, HTS-AT, FDY-SED, CRNN, AudioSep, AudioLDM classifier, rule-based detector).
/// </summary>
/// <remarks>
/// Every detector slices audio into overlapping windows, scores each window with a sigmoid, keeps the
/// classes at or above a threshold, merges overlapping detections and summarises them per class. These
/// helpers express each step with engine operations instead of per-element loops, with the same
/// results as the sequential code they replace.
/// </remarks>
internal static class AudioEventDetectionOps
{
    private static bool CanUseDirectCpu<T>(IEngine engine)
        => engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool CanUseDirectCpuReal<T>(IEngine engine)
        => CanUseDirectCpu<T>(engine) && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    private static bool IsDense<T>(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Element-wise logistic sigmoid, detached from the gradient tape (the detectors' post-processing
    /// always produced a fresh tensor that never joined the tape).
    /// </summary>
    internal static Tensor<T> SigmoidDetached<T>(IEngine engine, Tensor<T> logits)
    {
        using var noGrad = new NoGradScope<T>();
        return engine.Sigmoid(logits);
    }

    /// <summary>
    /// Returns <paramref name="count"/> scores: the sigmoid of the first
    /// <c>min(output.Length, count)</c> elements of <paramref name="output"/> (row-major), zero after.
    /// </summary>
    internal static T[] SigmoidScores<T>(IEngine engine, Tensor<T> output, int count)
    {
        var scores = new T[count];
        int n = Math.Min(output.Length, count);
        if (n <= 0) return scores;

        if (engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && IsDense(output)
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(output.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref dRef, i) = 1.0 / (1.0 + Math.Exp(-Unsafe.Add(ref sRef, i)));
                }
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(output.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scores.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    Unsafe.Add(ref dRef, i) = (float)(1.0 / (1.0 + Math.Exp(-Unsafe.Add(ref sRef, i))));
                }
            }

            return scores;
        }

        using var noGrad = new NoGradScope<T>();
        var flat = Flatten(engine, output);
        var head = n == flat.Length ? flat : engine.TensorSlice(flat, new[] { 0 }, new[] { n });
        engine.Sigmoid(head).CopyTo(scores.AsSpan(0, n));
        return scores;
    }

    /// <summary>
    /// A log mel spectrogram as [frames, bins], whatever leading axes it carries.
    /// </summary>
    internal static Tensor<T> Frames<T>(IEngine engine, Tensor<T> melSpec)
    {
        int bins = melSpec.Shape[melSpec.Shape.Length - 1];
        return engine.Reshape(melSpec, new[] { melSpec.Length / bins, bins });
    }

    /// <summary>
    /// The input a frame-wise layer stack is given for one window: the flattened window when
    /// <paramref name="flatWindow"/> or when the first layer has already been sized for the flattened window (a
    /// <c>Predict</c> on a flattened mel window resolved its lazy input width to frames x bins, and its weights are
    /// not resized), the window's [frames, bins] otherwise.
    /// </summary>
    internal static Tensor<T> WindowInput<T>(IEngine engine, IReadOnlyList<ILayer<T>> layers, Tensor<T> melSpec, bool flatWindow)
    {
        var frames = Frames(engine, melSpec);
        if (flatWindow) return Flatten(engine, melSpec);
        if (frames.Shape[0] > 1 && layers.Count > 0
            && layers[0] is AiDotNet.NeuralNetworks.Layers.LayerBase<T> { IsShapeResolved: true } first
            && first.GetInputShape() is { Length: > 0 } inputShape
            && inputShape[inputShape.Length - 1] == frames.Length)
            return Flatten(engine, melSpec);
        return frames;
    }

    /// <summary>
    /// A window's <paramref name="count"/> scores from frame-level presence probabilities [..., frames, classes]:
    /// the largest probability of each class over the window's frames, zero for classes past the output.
    /// </summary>
    /// <remarks>
    /// Only an output whose last axis holds exactly <paramref name="count"/> classes is read as class-last frames. Any
    /// other layout (a window-level vector such as an ONNX graph's [1, classes, 1], or a custom stack's own output)
    /// keeps the row-major reading of its first <paramref name="count"/> elements: taking a trailing singleton axis
    /// as the class axis would max-pool every class into the first score.
    /// </remarks>
    internal static T[] WindowScores<T>(IEngine engine, Tensor<T> frameProbabilities, int count)
    {
        using var noGrad = new NoGradScope<T>();
        int classes = frameProbabilities.Shape.Length == 0 ? 0 : frameProbabilities.Shape[frameProbabilities.Shape.Length - 1];
        if (classes != count || frameProbabilities.Length == count)
            return HeadScores(engine, frameProbabilities, count);
        var perFrame = engine.Reshape(frameProbabilities, new[] { frameProbabilities.Length / classes, classes });
        return HeadScores(engine, engine.ReduceMax(perFrame, new[] { 0 }, keepDims: false), count);
    }

    /// <summary>
    /// Returns <paramref name="count"/> scores: the first <c>min(output.Length, count)</c> elements of
    /// <paramref name="output"/> (row-major), zero after (a fresh array).
    /// </summary>
    internal static T[] HeadScores<T>(IEngine engine, Tensor<T> output, int count)
    {
        if (count == 0) return Array.Empty<T>();
        if (CanUseDirectCpu<T>(engine) && IsDense(output))
        {
            var scores = new T[count];
            int n = Math.Min(output.Length, count);
            if (n > 0)
            {
                output.AsSpan().Slice(0, n).CopyTo(scores.AsSpan(0, n));
            }

            return scores;
        }

        return AudioEngineOps.FitLength(engine, output, count).ToArray();
    }

    /// <summary>Row-major flatten to a rank-1 tensor.</summary>
    internal static Tensor<T> Flatten<T>(IEngine engine, Tensor<T> x)
        => x.Shape.Length == 1 ? x : engine.Reshape(x, new[] { x.Length });

    /// <summary>Refuses an overlap that would leave no step from one window to the next.</summary>
    internal static void CheckWindowOverlap(double overlap)
    {
        if (!(overlap >= 0 && overlap < 1)) throw new ArgumentOutOfRangeException("WindowOverlap", overlap, "WindowOverlap must lie in [0, 1).");
    }

    /// <summary>
    /// Splits audio into windows of <paramref name="windowSamples"/> every <paramref name="hopSamples"/>
    /// samples. A trailing remainder of more than <paramref name="minTailSamples"/> samples becomes one more
    /// zero-padded window; audio shorter than one window (and not kept by that rule) becomes a single
    /// zero-padded window.
    /// </summary>
    internal static List<Tensor<T>> SplitIntoWindows<T>(IEngine engine, Tensor<T> audio, int windowSamples, int hopSamples, double minTailSamples)
    {
        if (CanUseDirectCpu<T>(engine) && IsDense(audio) && windowSamples >= 0 && hopSamples > 0)
        {
            int total = audio.Length;
            int fullCount = total >= windowSamples ? ((total - windowSamples) / hopSamples) + 1 : 0;
            var src = audio.AsSpan();
            var winShape = new[] { windowSamples };
            var direct = new List<Tensor<T>>(fullCount + 1);
            int lastStartDirect = 0;
            for (int start = 0; start + windowSamples <= total; start += hopSamples)
            {
                var buf = new T[windowSamples];
                if (windowSamples > 0)
                {
                    src.Slice(start, windowSamples).CopyTo(buf);
                }

                direct.Add(new Tensor<T>(buf, winShape));
                lastStartDirect = start + hopSamples;
            }

            int remStart = direct.Count > 0 ? lastStartDirect : 0;
            int rem = total - remStart;
            if (rem > minTailSamples)
            {
                int take = Math.Min(rem, windowSamples);
                var buf = new T[windowSamples];
                if (take > 0)
                {
                    src.Slice(remStart, take).CopyTo(buf.AsSpan(0, take));
                }

                direct.Add(new Tensor<T>(buf, winShape));
            }
            else if (direct.Count == 0 && total > 0)
            {
                int take = Math.Min(total, windowSamples);
                var buf = new T[windowSamples];
                if (take > 0)
                {
                    src.Slice(0, take).CopyTo(buf.AsSpan(0, take));
                }

                direct.Add(new Tensor<T>(buf, winShape));
            }

            return direct;
        }

        var windows = new List<Tensor<T>>();
        var flat = Flatten(engine, audio);
        int lastStart = 0;
        for (int start = 0; start + windowSamples <= audio.Length; start += hopSamples)
        {
            windows.Add(windowSamples > 0
                ? engine.TensorSlice(flat, new[] { start }, new[] { windowSamples })
                : new Tensor<T>(new[] { windowSamples }));
            lastStart = start + hopSamples;
        }

        int remainingStart = windows.Count > 0 ? lastStart : 0;
        int remainingSamples = audio.Length - remainingStart;
        if (remainingSamples > minTailSamples)
        {
            int take = Math.Min(remainingSamples, windowSamples);
            windows.Add(ZeroPadTo(engine, engine.TensorSlice(flat, new[] { remainingStart }, new[] { take }), windowSamples));
        }
        else if (windows.Count == 0 && audio.Length > 0)
        {
            windows.Add(ZeroPadTo(engine, flat, windowSamples));
        }

        return windows;
    }

    /// <summary>Appends zeros to a rank-1 tensor so it has <paramref name="length"/> elements.</summary>
    internal static Tensor<T> ZeroPadTo<T>(IEngine engine, Tensor<T> x, int length)
    {
        if (CanUseDirectCpu<T>(engine) && IsDense(x) && length >= 0)
        {
            var buf = new T[length];
            int take = Math.Min(x.Length, length);
            if (take > 0)
            {
                x.AsSpan().Slice(0, take).CopyTo(buf.AsSpan(0, take));
            }

            return new Tensor<T>(buf, new[] { length });
        }

        if (x.Length >= length) return x.Length == length ? x.Clone() : engine.TensorSlice(x, new[] { 0 }, new[] { length });
        return engine.Concat(new[] { x, new Tensor<T>(new[] { length - x.Length }) }, 0);
    }

    /// <summary>
    /// Indices <c>i &lt; min(scores.Length, count)</c> with <c>scores[i] &gt;= threshold</c>, ascending.
    /// NaN scores never qualify.
    /// </summary>
    internal static int[] IndicesAtOrAbove<T>(IEngine engine, T[] scores, int count, T threshold)
    {
        int n = Math.Min(scores.Length, count);
        if (n <= 0) return Array.Empty<int>();

        if (CanUseDirectCpuReal<T>(engine))
        {
            return IndicesAtOrAboveSpan(scores.AsSpan(0, n), threshold);
        }

        var values = new Tensor<T>(n == scores.Length ? scores : scores.AsSpan(0, n).ToArray(), new[] { n });
        var mask = engine.TensorGreaterEqual(values, Tensor<T>.CreateDefault(new[] { n }, threshold));
        return engine.TensorNonzero(mask).ToArray();
    }

    /// <summary>
    /// Indices <c>i &lt; min(scores.Length, count)</c> (row-major) with <c>scores[i] &gt;= threshold</c>,
    /// ascending. NaN scores never qualify.
    /// </summary>
    internal static int[] IndicesAtOrAbove<T>(IEngine engine, Tensor<T> scores, int count, T threshold)
    {
        int n = Math.Min(scores.Length, count);
        if (n <= 0) return Array.Empty<int>();

        if (CanUseDirectCpuReal<T>(engine) && IsDense(scores))
        {
            return IndicesAtOrAboveSpan(scores.AsSpan().Slice(0, n), threshold);
        }

        var flat = Flatten(engine, scores);
        var head = n == flat.Length ? flat : engine.TensorSlice(flat, new[] { 0 }, new[] { n });
        var mask = engine.TensorGreaterEqual(head, Tensor<T>.CreateDefault(new[] { n }, threshold));
        return engine.TensorNonzero(mask).ToArray();
    }

    private static int[] IndicesAtOrAboveSpan<T>(ReadOnlySpan<T> span, T threshold)
    {
        int n = span.Length;
        int matched = 0;
        if (typeof(T) == typeof(double))
        {
            ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            double thr = Unsafe.As<T, double>(ref threshold);
            for (int i = 0; i < n; i++)
            {
                if (Unsafe.Add(ref sRef, i) >= thr) matched++;
            }

            if (matched == 0) return Array.Empty<int>();
            var result = new int[matched];
            int w = 0;
            for (int i = 0; i < n; i++)
            {
                if (Unsafe.Add(ref sRef, i) >= thr) result[w++] = i;
            }

            return result;
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            float thr = Unsafe.As<T, float>(ref threshold);
            for (int i = 0; i < n; i++)
            {
                if (Unsafe.Add(ref sRef, i) >= thr) matched++;
            }

            if (matched == 0) return Array.Empty<int>();
            var result = new int[matched];
            int w = 0;
            for (int i = 0; i < n; i++)
            {
                if (Unsafe.Add(ref sRef, i) >= thr) result[w++] = i;
            }

            return result;
        }
    }

    /// <summary>
    /// The first <c>min(scores.Length, classCount)</c> scores (row-major) as a rank-1 tensor of
    /// <paramref name="classCount"/> elements, zero-padded.
    /// </summary>
    internal static Tensor<T> ScoreRow<T>(IEngine engine, Tensor<T> scores, int classCount)
    {
        int n = Math.Min(scores.Length, classCount);
        if (n <= 0) return new Tensor<T>(new[] { classCount });
        if (CanUseDirectCpu<T>(engine) && IsDense(scores))
        {
            var buf = new T[classCount];
            scores.AsSpan().Slice(0, n).CopyTo(buf.AsSpan(0, n));
            return new Tensor<T>(buf, new[] { classCount });
        }

        var flat = Flatten(engine, scores);
        return ZeroPadTo(engine, n == flat.Length ? flat : engine.TensorSlice(flat, new[] { 0 }, new[] { n }), classCount);
    }

    /// <summary>Wraps one window's class scores as a rank-1 tensor of <paramref name="classCount"/> elements.</summary>
    internal static Tensor<T> ScoreRow<T>(T[] scores, int classCount)
    {
        var row = new T[classCount];
        Array.Copy(scores, row, Math.Min(classCount, scores.Length));
        return new Tensor<T>(row, new[] { classCount });
    }

    /// <summary>Stacks per-window score rows into a [windows, classCount] tensor.</summary>
    internal static Tensor<T> StackScoreRows<T>(IEngine engine, List<Tensor<T>> rows, int classCount)
    {
        if (rows.Count == 0) return new Tensor<T>(new[] { 0, classCount });
        if (CanUseDirectCpu<T>(engine))
        {
            bool allDense = true;
            for (int i = 0; i < rows.Count; i++)
            {
                if (!IsDense(rows[i]) || rows[i].Length != classCount)
                {
                    allDense = false;
                    break;
                }
            }

            if (allDense)
            {
                var buf = new T[rows.Count * classCount];
                var dst = buf.AsSpan();
                for (int i = 0; i < rows.Count; i++)
                {
                    rows[i].AsSpan().CopyTo(dst.Slice(i * classCount, classCount));
                }

                return new Tensor<T>(buf, new[] { rows.Count, classCount });
            }
        }

        return engine.TensorStack(rows.ToArray(), 0);
    }

    /// <summary>
    /// Merges detections of the same class that overlap or are separated by at most
    /// <paramref name="gap"/> seconds. A merged event spans the first start to the furthest end and takes
    /// the confidence and peak time of its highest-confidence member - the latest one on ties when
    /// <paramref name="latestWinsTies"/> is true, the earliest otherwise - exactly as the pairwise
    /// sequential merge did. Output is ordered by start time (stable).
    /// </summary>
    internal static List<AudioEvent<T>> MergeEvents<T>(IEngine engine, List<AudioEvent<T>> events, double gap, bool latestWinsTies = true)
    {
        if (events.Count == 0) return events;
        var merged = new List<AudioEvent<T>>();
        foreach (var group in events.GroupBy(e => e.EventType))
        {
            var sorted = group.OrderBy(e => e.StartTime).ToList();
            var segmentOf = new int[sorted.Count];
            var segmentStarts = new List<int> { 0 };
            var segmentEnds = new List<double> { sorted[0].EndTime };
            for (int i = 1; i < sorted.Count; i++)
            {
                int s = segmentStarts.Count - 1;
                if (sorted[i].StartTime <= segmentEnds[s] + gap)
                {
                    segmentEnds[s] = Math.Max(segmentEnds[s], sorted[i].EndTime);
                }
                else
                {
                    segmentStarts.Add(i);
                    segmentEnds.Add(sorted[i].EndTime);
                }
                segmentOf[i] = segmentStarts.Count - 1;
            }

            var confs = new T[sorted.Count];
            for (int i = 0; i < sorted.Count; i++) confs[i] = sorted[i].Confidence;
            int[] winners = ArgMaxPerSegment(engine, confs, segmentOf, segmentStarts.Count, latestWinsTies);
            for (int s = 0; s < segmentStarts.Count; s++)
            {
                int first = segmentStarts[s];
                int end = s + 1 < segmentStarts.Count ? segmentStarts[s + 1] : sorted.Count;
                if (end - first == 1)
                {
                    merged.Add(sorted[first]);
                    continue;
                }
                var winner = sorted[winners[s]];
                merged.Add(new AudioEvent<T>
                {
                    EventType = sorted[first].EventType,
                    StartTime = sorted[first].StartTime,
                    EndTime = segmentEnds[s],
                    Confidence = winner.Confidence,
                    PeakTime = winner.PeakTime
                });
            }
        }
        return merged.OrderBy(e => e.StartTime).ToList();
    }

    /// <summary>
    /// For each segment id in <c>[0, segmentCount)</c>, the index of the last (or, when
    /// <paramref name="last"/> is false, the first) element holding the segment's maximum value.
    /// Computed with scatter-max over the values and then over positions masked to the maxima, so it
    /// does not depend on any tie order inside the engine.
    /// </summary>
    internal static int[] ArgMaxPerSegment<T>(IEngine engine, T[] values, int[] segmentOf, int segmentCount, bool last)
    {
        if (CanUseDirectCpuReal<T>(engine) && values.Length == segmentOf.Length && segmentCount > 0)
        {
            int nLen = values.Length;
            var direct = new int[segmentCount];
            bool[] seen = ArrayPool<bool>.Shared.Rent(segmentCount);
            try
            {
                Array.Clear(seen, 0, segmentCount);
                if (typeof(T) == typeof(double))
                {
                    double[] bestVals = ArrayPool<double>.Shared.Rent(segmentCount);
                    try
                    {
                        ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                        for (int i = 0; i < nLen; i++)
                        {
                            int s = segmentOf[i];
                            if ((uint)s >= (uint)segmentCount) goto Fallback;
                            double val = Unsafe.Add(ref vRef, i);
                            if (double.IsNaN(val)) goto Fallback;
                            if (!seen[s] || val > bestVals[s] || (last && val == bestVals[s]))
                            {
                                seen[s] = true;
                                bestVals[s] = val;
                                direct[s] = i;
                            }
                        }

                        return direct;
                    }
                    finally
                    {
                        ArrayPool<double>.Shared.Return(bestVals);
                    }
                }
                else
                {
                    float[] bestVals = ArrayPool<float>.Shared.Rent(segmentCount);
                    try
                    {
                        ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                        for (int i = 0; i < nLen; i++)
                        {
                            int s = segmentOf[i];
                            if ((uint)s >= (uint)segmentCount) goto Fallback;
                            float val = Unsafe.Add(ref vRef, i);
                            if (float.IsNaN(val)) goto Fallback;
                            if (!seen[s] || val > bestVals[s] || (last && val == bestVals[s]))
                            {
                                seen[s] = true;
                                bestVals[s] = val;
                                direct[s] = i;
                            }
                        }

                        return direct;
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(bestVals);
                    }
                }
            }
            finally
            {
                ArrayPool<bool>.Shared.Return(seen);
            }
        }

    Fallback:
        int n = values.Length;
        var v = new Tensor<T>(values, new[] { n });
        var seg = new Tensor<int>(segmentOf, new[] { n });
        var segMax = engine.ScatterMax(v, seg, out _, 0, segmentCount);
        var isMax = engine.TensorEquals(v, engine.TensorIndexSelect(segMax, seg, 0));
        // Rank r(i) = i + 1 to prefer later indices, n - i to prefer earlier ones; both are >= 1, so a
        // masked-out element (rank 0) never wins.
        var rank = last ? engine.TensorArange<int>(1, n + 1) : engine.TensorArange<int>(n, 0, -1);
        int[] best = engine.ScatterMax(engine.TensorMultiply(isMax.Cast<int>(), rank), seg, out _, 0, segmentCount).ToArray();
        var result = new int[segmentCount];
        for (int s = 0; s < segmentCount; s++) result[s] = last ? best[s] - 1 : n - best[s];
        return result;
    }

    private sealed class EventAccumulator
    {
        public int Count;
        public double TotalDuration;
        public double SumConfidence;
        public double MaxConfidence;
    }

    /// <summary>
    /// Per-class statistics: count, total duration, mean and maximum confidence.
    /// </summary>
    internal static Dictionary<string, EventStatistics<T>> ComputeEventStatistics<T>(IEngine engine, IReadOnlyList<AudioEvent<T>> events)
    {
        var stats = new Dictionary<string, EventStatistics<T>>();
        if (events.Count == 0) return stats;

        if (CanUseDirectCpuReal<T>(engine) && GradientTape<double>.Current is null)
        {
            var accum = new Dictionary<string, EventAccumulator>();
            bool isDouble = typeof(T) == typeof(double);
            for (int i = 0; i < events.Count; i++)
            {
                var ev = events[i];
                if (ev.EventType is null) goto Fallback;
                T confT = ev.Confidence;
                double conf = isDouble ? Unsafe.As<T, double>(ref confT) : Unsafe.As<T, float>(ref confT);
                if (double.IsNaN(conf)) goto Fallback;
                if (!accum.TryGetValue(ev.EventType, out var acc))
                {
                    acc = new EventAccumulator
                    {
                        Count = 1,
                        TotalDuration = ev.Duration,
                        SumConfidence = conf,
                        MaxConfidence = conf
                    };
                    accum[ev.EventType] = acc;
                }
                else
                {
                    acc.Count++;
                    acc.TotalDuration += ev.Duration;
                    acc.SumConfidence += conf;
                    if (conf > acc.MaxConfidence) acc.MaxConfidence = conf;
                }
            }

            foreach (var kv in accum)
            {
                var acc = kv.Value;
                double avg = acc.SumConfidence / acc.Count;
                double max = acc.MaxConfidence;
                T avgT;
                T maxT;
                if (isDouble)
                {
                    avgT = Unsafe.As<double, T>(ref avg);
                    maxT = Unsafe.As<double, T>(ref max);
                }
                else
                {
                    float avgF = (float)avg;
                    float maxF = (float)max;
                    avgT = Unsafe.As<float, T>(ref avgF);
                    maxT = Unsafe.As<float, T>(ref maxF);
                }

                stats[kv.Key] = new EventStatistics<T>
                {
                    Count = acc.Count,
                    TotalDuration = acc.TotalDuration,
                    AverageConfidence = avgT,
                    MaxConfidence = maxT
                };
            }

            return stats;
        }

    Fallback:
        var groups = events.GroupBy(e => e.EventType).Select(g => g.ToList()).ToList();
        var confidences = groups.SelectMany(g => g.Select(e => e.Confidence)).ToArray();
        var groupOf = groups.SelectMany((g, gi) => Enumerable.Repeat(gi, g.Count)).ToArray();
        var c = new Tensor<T>(confidences, new[] { confidences.Length });
        var ids = new Tensor<int>(groupOf, new[] { groupOf.Length });
        T[] means = engine.ScatterMean(c.Cast<double>(), ids, out _, 0, groups.Count).Cast<T>().ToArray();
        T[] maxima = engine.ScatterMax(c, ids, out _, 0, groups.Count).ToArray();
        for (int g = 0; g < groups.Count; g++)
        {
            var list = groups[g];
            stats[list[0].EventType] = new EventStatistics<T>
            {
                Count = list.Count,
                TotalDuration = list.Sum(e => e.Duration),
                AverageConfidence = means[g],
                MaxConfidence = maxima[g]
            };
        }
        return stats;
    }

    /// <summary>
    /// The events of a window with their own times: an event that the clip's probability confirms lasts for as long as its frames' probabilities
    /// stay above the threshold.
    /// </summary>
    /// <param name="clip">Every event's probability in the window.</param>
    /// <param name="frames">Every event's probability in every frame, frame by frame.</param>
    /// <param name="labels">The events' names.</param>
    /// <param name="startTime">Where the window starts, in seconds.</param>
    /// <param name="step">Seconds from one frame to the next.</param>
    /// <param name="totalDuration">Where the recording ends, in seconds.</param>
    /// <param name="threshold">The probability from which on an event counts.</param>
    /// <param name="medianFrames">Frames that the median filter reads.</param>
    internal static IEnumerable<AudioEvent<T>> EventsInFrames<T>(double[] clip, double[] frames, IReadOnlyList<string> labels, double startTime,
        double step, double totalDuration, double threshold, int medianFrames)
    {
        // Frames that start after the end hold only the silence that fills up a window.
        int classes = clip.Length, count = (int)Math.Max(0, Math.Min(frames.Length / classes, Math.Ceiling(((totalDuration - startTime) / step) - 1e-9)));
        var values = new Tensor<double>(frames, new[] { frames.Length }).Cast<T>().ToArray();
        for (int c = 0; c < classes; c++)
        {
            if (clip[c] < threshold) continue;
            var active = MedianFiltered(Enumerable.Range(0, count).Select(t => frames[(t * classes) + c] > threshold).ToArray(), medianFrames);
            for (int start = 0; start < count; start++)
            {
                if (!active[start]) continue;
                int end = start, peak = start;
                for (; end < count && active[end]; end++)
                    if (frames[(end * classes) + c] > frames[(peak * classes) + c]) peak = end;
                double from = Math.Min(totalDuration, startTime + (start * step)), to = Math.Min(totalDuration, startTime + (end * step));
                start = end;
                if (to <= from) continue;
                yield return new AudioEvent<T>
                {
                    EventType = labels[c],
                    Confidence = values[(peak * classes) + c],
                    StartTime = from,
                    EndTime = to,
                    PeakTime = Math.Min(to, startTime + ((peak + 0.5) * step)),
                };
            }
        }
    }

    /// <summary>Every frame's most common state among <paramref name="length"/> frames around it. The ends are mirrored.</summary>
    internal static bool[] MedianFiltered(bool[] active, int length)
    {
        int count = active.Length, before = length / 2;
        var result = new bool[count];
        for (int t = 0; t < count; t++)
        {
            int on = 0;
            for (int i = t - before; i < t - before + length; i++)
            {
                int at = ((i % (2 * count)) + (2 * count)) % (2 * count);
                if (active[at < count ? at : (2 * count) - 1 - at]) on++;
            }

            result[t] = 2 * on > length;
        }

        return result;
    }
}
