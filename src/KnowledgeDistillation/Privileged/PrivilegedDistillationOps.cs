namespace AiDotNet.KnowledgeDistillation.Privileged;

/// <summary>Shared engine-op building blocks of the privileged-distillation components.</summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal static class PrivilegedDistillationOps<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>Views a tensor as <c>[rows, width]</c>, checking its size; <paramref name="width"/> 0 keeps the last axis.</summary>
    public static Tensor<T> As2D(Tensor<T> tensor, int width, string name)
    {
        if (tensor is null) throw new ArgumentNullException(name);
        int cols = width > 0 ? width : (tensor.Rank <= 1 ? tensor.Length : tensor.Shape[tensor.Rank - 1]);
        if (cols <= 0 || tensor.Length == 0 || tensor.Length % cols != 0)
            throw new ArgumentException(
                $"A tensor of shape [{string.Join(",", tensor.Shape.ToArray())}] is not a batch of rows of width {cols}.", name);
        if (tensor.Rank == 2 && tensor.Shape[1] == cols)
            return tensor;
        if (tensor.Rank != 1 && tensor.Shape[tensor.Rank - 1] != cols)
            throw new ArgumentException(
                $"A tensor of shape [{string.Join(",", tensor.Shape.ToArray())}] does not end in an axis of width {cols}.", name);
        return Engine.Reshape(tensor, new[] { tensor.Length / cols, cols });
    }

    /// <summary>Per-row cross-entropy <c>-sum_c targets * log_softmax(logits)</c>, <c>[rows]</c>.</summary>
    public static Tensor<T> SoftmaxCrossEntropyPerRow(Tensor<T> logits, Tensor<T> targets)
    {
        var logProbs = Engine.TensorLogSoftmax(logits, 1);
        return Engine.TensorNegate(Engine.ReduceSum(Engine.TensorMultiply(targets, logProbs), new[] { 1 }, keepDims: false));
    }

    /// <summary>
    /// Per-row <c>KL(softmax(p / t) || softmax(q / t))</c>, <c>[rows]</c>; gradients flow only through <paramref name="q"/>
    /// when <paramref name="p"/> is a constant.
    /// </summary>
    public static Tensor<T> KlPerRow(Tensor<T> p, Tensor<T> q, double temperature)
    {
        T invT = NumOps.FromDouble(1.0 / temperature);
        var logP = Engine.TensorLogSoftmax(Engine.TensorMultiplyScalar(p, invT), 1);
        var logQ = Engine.TensorLogSoftmax(Engine.TensorMultiplyScalar(q, invT), 1);
        var perClass = Engine.TensorMultiply(Engine.TensorExp(logP), Engine.TensorSubtract(logP, logQ));
        return Engine.ReduceSum(perClass, new[] { 1 }, keepDims: false);
    }

    /// <summary>Mean of a <c>[rows]</c> tensor as a one-element tensor.</summary>
    public static Tensor<T> Mean(Tensor<T> perRow)
        => Engine.TensorMultiplyScalar(
            Engine.ReduceSum(perRow, new[] { 0 }, keepDims: false),
            NumOps.FromDouble(1.0 / Math.Max(1, perRow.Length)));
}
