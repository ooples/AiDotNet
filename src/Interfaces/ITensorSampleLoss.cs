namespace AiDotNet.Interfaces;

/// <summary>Scores samples whose loss depends on tensor geometry lost during flattening.</summary>
internal interface ITensorSampleLoss<T>
{
    T Score(Tensor<T> predicted, Tensor<T> target);
}
