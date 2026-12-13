using AiDotNet.KnowledgeDistillation.Privileged;

namespace AiDotNet.KnowledgeDistillation.Strategies;

/// <summary>
/// The hard-label task loss: softmax cross-entropy against target distributions (one-hot labels).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks><para><b>For Beginners:</b> The ordinary "learn the right answer" loss.</para></remarks>
public sealed class HardLabelTaskLoss<T> : IDistillationTaskLoss<T>
{
    /// <inheritdoc />
    public Tensor<T> ComputePerSample(Tensor<T> studentLogits, Tensor<T> taskTargets)
        => PrivilegedDistillationOps<T>.SoftmaxCrossEntropyPerRow(studentLogits, taskTargets);
}

/// <summary>
/// The expected-reward task loss <c>-sum_a softmax(z)_a * R_a</c>, where the targets hold the reward each action would
/// have earned: the policy's negative expected reward, as for a one-step (bandit) reinforcement-learning objective.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> For trading, the targets can be the profit of each possible position; minimizing this
/// loss moves the student toward the position that pays most on average.</para>
/// </remarks>
public sealed class ExpectedRewardTaskLoss<T> : IDistillationTaskLoss<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;

    /// <inheritdoc />
    public Tensor<T> ComputePerSample(Tensor<T> studentLogits, Tensor<T> taskTargets)
    {
        // One reward per action and row: a [rows, 1] reward would broadcast across actions and remove the signal.
        PrivilegedDistillationOps<T>.RequireMatchingRows(studentLogits, taskTargets);
        return Engine.TensorNegate(Engine.ReduceSum(
            Engine.TensorMultiply(Engine.TensorSoftmax(studentLogits, 1), taskTargets), new[] { 1 }, keepDims: false));
    }
}
