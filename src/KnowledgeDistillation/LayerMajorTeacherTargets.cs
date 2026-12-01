using System;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation;

/// <summary>
/// Sparse top-K targets of a frozen sequential teacher over many samples. Not yet layer-major: one forward over every
/// sample, then the extraction over the full output (the change that follows runs it layer by layer and chunks the head).
/// </summary>
internal static class LayerMajorTeacherTargets<T>
{
    internal static long HeadChunkBytes { get; set; } = 256L * 1024 * 1024;

    internal static bool Enabled { get; set; } = true;

    private static int s_runs;

    internal static int Runs => System.Threading.Volatile.Read(ref s_runs);

    internal static (Tensor<T> TopProbs, Tensor<int> TopIndices) Run(
        NeuralNetwork<T> teacher, Tensor<T> inputs, SparseTopKTailBucketDistillationStrategy<T> sparse, int classLimit, int subBatch)
    {
        System.Threading.Interlocked.Increment(ref s_runs);
        using var noGrad = new NoGradScope<T>();
        var output = teacher.Predict(inputs);
        int classes = output.Shape[output.Shape.Length - 1];
        return sparse.ExtractTopKTargetsTensor(output, classLimit > 0 && classLimit < classes ? classLimit : classes);
    }
}
