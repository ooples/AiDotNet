namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// A graph layer that can run its forward with a low-rank update added to its primary weight, so a LoRA adapter's delta goes through the same graph operator
/// (propagation, attention, normalization, activation) as the weight it adapts. The merged layer, whose primary
/// weight is <c>W + delta</c>, then reproduces the adapter's forward exactly.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal interface IPrimaryWeightDeltaGraphLayer<T>
{
    /// <summary>
    /// The layer's forward with its primary weight replaced by <c>W + weightDelta</c>, recorded on the tape so
    /// gradients reach <paramref name="weightDelta"/>. The stored weights are not modified.
    /// </summary>
    /// <param name="input">The node features.</param>
    /// <param name="weightDelta">A delta of shape <see cref="PrimaryWeightShape"/>. A multi-head layer adds it to every head.</param>
    Tensor<T> ForwardWithPrimaryWeightDelta(Tensor<T> input, Tensor<T> weightDelta);

    /// <summary>
    /// The [rows, columns] shape of the primary weight (one head's block for a multi-head layer), which is also the
    /// leading block of the layer's flat parameters: [inputFeatures, outputFeatures] for GCN / GraphSAGE / GAT, and
    /// [inputFeatures, mlpHiddenDim] (the first MLP weight) for GIN.
    /// </summary>
    (int Rows, int Columns) PrimaryWeightShape { get; }
}
