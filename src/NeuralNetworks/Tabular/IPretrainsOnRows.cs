namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// A network with a pre-training of its own on rows without answers. <c>AiModelBuilder</c> runs it before the training when
/// self-supervised learning is configured without a method.
/// </summary>
/// <typeparam name="T">The numeric type of the network.</typeparam>
internal interface IPretrainsOnRows<T>
{
    /// <summary>Pre-trains the network and returns the average loss of each epoch.</summary>
    /// <param name="rows">The table, <c>[rows, columns]</c>.</param>
    /// <param name="epochs">How often to go through the rows, or null for the network's own setting.</param>
    /// <param name="batchSize">The rows per step, or null for the network's own setting.</param>
    IReadOnlyList<double> Pretrain(Tensor<T> rows, int? epochs, int? batchSize);

    /// <summary>Gets the rows per step of the network's own setting.</summary>
    int PretrainingBatchSize { get; }

    /// <summary>Gets what the pre-trained encoder makes of rows, one flat vector per row.</summary>
    /// <param name="rows">The table, <c>[rows, columns]</c>.</param>
    Tensor<T> Encode(Tensor<T> rows);
}
