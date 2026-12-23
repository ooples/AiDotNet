namespace AiDotNet.Initialization;

/// <summary>
/// PyTorch's <c>kaiming_normal_</c> for a ReLU, deviation sqrt(2 / fan_in), with the bias a linear layer starts with.
/// </summary>
internal sealed class KaimingNormalInitializationStrategy<T> : TorchDefaultInitializationStrategy<T>
{
    /// <inheritdoc/>
    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
    {
        // The bias bound follows the fan-in the base remembers.
        base.InitializeWeights(weights, inputSize, outputSize);
        double deviation = Math.Sqrt(2.0 / Math.Max(1, inputSize));
        ConversionsHelper.FillFromSamples(weights.AsWritableSpan(), () => SampleGaussian(0.0, deviation));
    }
}
