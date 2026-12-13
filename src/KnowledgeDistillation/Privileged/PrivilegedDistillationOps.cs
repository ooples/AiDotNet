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
        if (tensor.Rank == 0)
            throw new ArgumentException("A scalar tensor is not a batch of rows.", name);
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

    /// <summary>
    /// Checks that <paramref name="targets"/> has exactly the <c>[rows, outputs]</c> shape of <paramref name="logits"/>,
    /// so no target is broadcast across rows or outputs.
    /// </summary>
    public static void RequireMatchingRows(Tensor<T> logits, Tensor<T> targets)
    {
        if (logits is null) throw new ArgumentNullException(nameof(logits));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (logits.Rank != 2)
            throw new ArgumentException(
                $"Logits must be [rows, outputs]; got [{string.Join(",", logits.Shape.ToArray())}].", nameof(logits));
        if (targets.Rank != 2 || targets.Shape[0] != logits.Shape[0] || targets.Shape[1] != logits.Shape[1])
            throw new ArgumentException(
                $"Targets [{string.Join(",", targets.Shape.ToArray())}] must match the logits [{string.Join(",", logits.Shape.ToArray())}] exactly.",
                nameof(targets));
    }

    /// <summary>Checks that a per-sample tensor holds exactly one value per row: shape <c>[rows]</c>.</summary>
    public static void RequirePerRow(Tensor<T> perRow, int rows, string name)
    {
        if (perRow is null) throw new ArgumentNullException(name);
        if (perRow.Rank != 1 || perRow.Shape[0] != rows)
            throw new ArgumentException(
                $"Expected one value per row, shape [{rows}]; got [{string.Join(",", perRow.Shape.ToArray())}].", name);
    }

    /// <summary>Per-row cross-entropy <c>-sum_c targets * log_softmax(logits)</c>, <c>[rows]</c>.</summary>
    public static Tensor<T> SoftmaxCrossEntropyPerRow(Tensor<T> logits, Tensor<T> targets)
    {
        RequireMatchingRows(logits, targets);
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
