namespace AiDotNet.Initialization;

/// <summary>
/// PyTorch's default weights for a linear layer, U(-1/sqrt(fan_in), 1/sqrt(fan_in)), with the bias set to zero.
/// </summary>
internal sealed class TorchLinearZeroBiasInitializationStrategy<T> : TorchDefaultInitializationStrategy<T>
{
    /// <inheritdoc/>
    public override void InitializeBiases(Tensor<T> biases) => ZeroInitializeBiases(biases);
}
