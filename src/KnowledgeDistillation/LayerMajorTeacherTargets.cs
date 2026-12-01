using System;
using System.Collections.Generic;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation;

/// <summary>
/// Sparse top-K targets of a frozen sequential teacher over many samples at once. The samples run layer by layer: each
/// layer over every sub-batch of the group before the next layer, so a teacher whose weights stream to the device (a
/// model larger than the card) sends each layer once per group instead of once per sub-batch. The last layer (the
/// head) runs over a few samples at a time and its output goes straight to the top-K extraction, so the group's full
/// [samples, ..., classes] output (for a language-model head, the logits over the vocabulary) is never held, on the
/// device or the host.
/// </summary>
/// <remarks>
/// Only for a plain <see cref="NeuralNetwork{T}"/> (its forward is its layers in order) whose layers act on each sample
/// independently in inference, which holds for every layer in inference mode: batch statistics are the running ones.
/// The results equal the per-batch forward up to floating-point summation order.
/// </remarks>
internal static class LayerMajorTeacherTargets<T>
{
    // Bytes of head output a chunk may hold (its rows times the classes), and the share of the device's free memory the
    // group's hidden states may take.
    internal static long HeadChunkBytes { get; set; } = 256L * 1024 * 1024;
    private const double HiddenShareOfFreeDevice = 0.35;

    /// <summary>Whether the distillation loops use this runner (tests compare against the per-batch path).</summary>
    internal static bool Enabled { get; set; } = true;

    private static int s_runs;

    /// <summary>Runs so far (diagnostics, tests).</summary>
    internal static int Runs => System.Threading.Volatile.Read(ref s_runs);
    private const long HiddenBytesWithoutDeviceInfo = 2L * 1024 * 1024 * 1024;

    /// <summary>The teacher as a layer-major runnable network, or null.</summary>
    internal static NeuralNetwork<T>? Runnable(object? teacher)
        => Enabled && teacher is NeuralNetwork<T> net && net.GetType() == typeof(NeuralNetwork<T>) && net.Layers.Count > 0 ? net : null;

    /// <summary>The teacher's output width (classes), or 0 when its head does not report one.</summary>
    internal static int OutputClasses(NeuralNetwork<T> teacher)
    {
        var shape = teacher.Layers[teacher.Layers.Count - 1].GetOutputShape();
        return shape is { Length: > 0 } && shape[shape.Length - 1] > 0 ? shape[shape.Length - 1] : 0;
    }

    /// <summary>
    /// Top-K targets of <paramref name="teacher"/> for every sample (leading axis) of <paramref name="inputs"/>: shape
    /// <c>[samples, ..., k]</c>, as <see cref="SparseTopKTailBucketDistillationStrategy{T}.ExtractTopKTargetsTensor(Tensor{T}, int)"/>
    /// gives them for the teacher's full output. The caller owns both tensors. Returns null if a layer does not
    /// preserve the batch axis, so the caller can use its usual batch-consistent teacher forward.
    /// </summary>
    internal static (Tensor<T> TopProbs, Tensor<int> TopIndices)? TryRun(
        NeuralNetwork<T> teacher,
        Tensor<T> inputs,
        SparseTopKTailBucketDistillationStrategy<T> sparse,
        int classLimit,
        int subBatch)
    {
        if (teacher is null) throw new ArgumentNullException(nameof(teacher));
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (sparse is null) throw new ArgumentNullException(nameof(sparse));
        if (inputs.Shape.Length == 0 || inputs.Shape[0] <= 0) throw new ArgumentException("No samples.", nameof(inputs));
        var engine = AiDotNetEngine.Current;
        int samples = inputs.Shape[0];
        subBatch = Math.Max(1, Math.Min(subBatch, samples));

        System.Threading.Interlocked.Increment(ref s_runs);
        using var noGrad = new NoGradScope<T>();
        bool priorTraining = teacher.IsTrainingMode;
        teacher.SetTrainingMode(false);
        var probs = new List<Tensor<T>>();
        var indices = new List<Tensor<int>>();
        try
        {
            long hiddenBudget = HiddenBudgetBytes(engine);
            int groupSamples = 0;
            for (int start = 0; start < samples; start += groupSamples)
            {
                // The first group learns the hidden state's size per sample from its first layer, then the group size
                // follows from the budget; later groups reuse it.
                groupSamples = RunGroup(teacher, engine, inputs, start, samples, subBatch, groupSamples, hiddenBudget,
                    sparse, classLimit, probs, indices);
                if (groupSamples == 0) return null;
            }

            var p = probs.Count == 1 ? probs[0] : engine.TensorConcatenate(probs.ToArray(), 0);
            var ix = indices.Count == 1 ? indices[0] : engine.TensorConcatenate(indices.ToArray(), 0);
            if (probs.Count > 1)
            {
                foreach (var t in probs) t.Dispose();
                foreach (var t in indices) t.Dispose();
            }
            probs.Clear();
            indices.Clear();
            return (TensorScope.Detach(p), TensorScope.Detach(ix));
        }
        finally
        {
            foreach (var t in probs) t.Dispose();
            foreach (var t in indices) t.Dispose();
            teacher.SetTrainingMode(priorTraining);
        }
    }

    // Returns the group size, or zero when the teacher needs the standard per-batch forward.
    private static int RunGroup(
        NeuralNetwork<T> teacher, IEngine engine, Tensor<T> inputs, int start, int samples, int subBatch, int groupSamples,
        long hiddenBudget, SparseTopKTailBucketDistillationStrategy<T> sparse, int classLimit,
        List<Tensor<T>> probs, List<Tensor<int>> indices)
    {
        var layers = teacher.Layers;
        int head = layers.Count - 1;
        bool sized = groupSamples > 0;
        int group = sized ? Math.Min(groupSamples, samples - start) : Math.Min(subBatch, samples - start);
        var parts = new List<Tensor<T>>();
        var owned = new List<bool>();
        try
        {
            for (int s = start; s < start + group; s += subBatch)
            {
                parts.Add(Slice(engine, inputs, s, Math.Min(subBatch, start + group - s)));
                owned.Add(false);
            }

            for (int l = 0; l < head; l++)
            {
                for (int p = 0; p < parts.Count; p++)
                {
                    int count = parts[p].Shape[0];
                    Tensor<T> next;
                    using (var scope = TensorScope.Begin())
                    {
                        next = TensorScope.Detach(layers[l].Forward(parts[p]));
                    }
                    if (owned[p] && !ReferenceEquals(next, parts[p])) parts[p].Dispose();
                    parts[p] = next;
                    owned[p] = !ReferenceEquals(next, inputs);
                    if (next.Shape.Length == 0 || next.Shape[0] != count) return 0;
                }

                if (l == 0 && !sized)
                {
                    // Size the group from the first layer's output per sample; the first sub-batch is already done.
                    long perSample = Math.Max(1L, (long)parts[0].Length * SizeOfT() / parts[0].Shape[0]);
                    group = (int)Math.Max(subBatch, Math.Min(samples - start, hiddenBudget / perSample));
                    group = Math.Max(subBatch, group / subBatch * subBatch);
                    group = Math.Min(group, samples - start);
                    for (int s = start + subBatch; s < start + group; s += subBatch)
                    {
                        int count = Math.Min(subBatch, start + group - s);
                        Tensor<T> first;
                        using (var scope = TensorScope.Begin())
                        {
                            first = TensorScope.Detach(layers[0].Forward(Slice(engine, inputs, s, count)));
                        }
                        parts.Add(first);
                        owned.Add(!ReferenceEquals(first, inputs));
                        if (first.Shape.Length == 0 || first.Shape[0] != count) return 0;
                    }
                    sized = true;
                }
            }

            for (int p = 0; p < parts.Count; p++)
            {
                if (!TryHeadTopK(layers[head], engine, parts[p], OutputClasses(teacher), sparse, classLimit, probs, indices))
                    return 0;
                if (owned[p]) parts[p].Dispose();
                owned[p] = false;
            }
            return group;
        }
        finally
        {
            for (int p = 0; p < parts.Count; p++)
                if (owned[p]) parts[p].Dispose();
        }
    }

    // The head over a few samples at a time, each chunk's output reduced to its top-K and released before the next:
    // a chunk's output holds at most HeadChunkBytes (rows per sample times classes, from the hidden state's shape).
    private static bool TryHeadTopK(
        AiDotNet.Interfaces.ILayer<T> head, IEngine engine, Tensor<T> hidden, int classes,
        SparseTopKTailBucketDistillationStrategy<T> sparse, int classLimit,
        List<Tensor<T>> probs, List<Tensor<int>> indices)
    {
        int n = hidden.Shape[0];
        int width = hidden.Shape[hidden.Shape.Length - 1];
        long rowsPerSample = Math.Max(1L, (long)hidden.Length / n / Math.Max(1, width));
        long perSample = Math.Max(1L, rowsPerSample * Math.Max(1, classes) * SizeOfT());
        int chunk = (int)Math.Max(1L, Math.Min(n, HeadChunkBytes / perSample));
        for (int start = 0; start < n; start += chunk)
        {
            int count = Math.Min(chunk, n - start);
            using var scope = TensorScope.Begin();
            var output = head.Forward(Slice(engine, hidden, start, count));
            if (output.Shape.Length < 2 || output.Shape[0] != count) return false;
            int outClasses = output.Shape[output.Shape.Length - 1];
            var (p, ix) = sparse.ExtractTopKTargetsTensor(output,
                classLimit > 0 && classLimit < outClasses ? classLimit : outClasses);
            probs.Add(TensorScope.Detach(p));
            indices.Add(TensorScope.Detach(ix));
        }
        return true;
    }

    private static Tensor<T> Slice(IEngine engine, Tensor<T> tensor, int start, int count)
    {
        if (start == 0 && count == tensor.Shape[0]) return tensor;
        var narrowed = engine.TensorNarrow(tensor, 0, start, count);
        return narrowed.IsContiguous ? narrowed : narrowed.Contiguous();
    }

    private static int SizeOfT()
    {
        if (typeof(T) == typeof(float)) return 4;
        if (typeof(T) == typeof(double)) return 8;
        if (typeof(T) == typeof(Half)) return 2;
        return System.Runtime.InteropServices.Marshal.SizeOf<T>();
    }

    // The bytes the group's hidden states may take: a share of the device's free memory on a GPU engine, else a fixed cap.
    private static long HiddenBudgetBytes(IEngine engine)
    {
        if (engine is DirectGpuTensorEngine gpu && gpu.IsGpuAvailable)
        {
            using (gpu.EnterGpuOp())
            {
                if (gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.IDeviceMemoryPressure memory
                    && memory.TryGetDeviceMemory(out ulong free, out _) && free > 0)
                    return Math.Max(64L * 1024 * 1024, (long)(free * HiddenShareOfFreeDevice));
            }
        }
        return HiddenBytesWithoutDeviceInfo;
    }
}
