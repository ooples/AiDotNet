namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// How much a TabNet used each column for each row, from <see cref="TabNetNetwork{T}.Explain"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Read one row of <see cref="Importance"/> from left to right: the columns with the highest values had the
/// most to do with the network's answer for that row.
/// </para>
/// </remarks>
public sealed class TabNetExplanation<T>
{
    internal TabNetExplanation(Tensor<T> importance, IReadOnlyList<Tensor<T>> stepMasks)
    {
        Importance = importance;
        StepMasks = stepMasks;
    }

    /// <summary>
    /// Gets the sum of the steps' masks, each weighted by the size of the step's decision, <c>[rows, columns]</c>.
    /// </summary>
    /// <remarks>
    /// The values are not normalized. Divide a row by its sum to get the paper's shares.
    /// </remarks>
    public Tensor<T> Importance { get; }

    /// <summary>
    /// Gets the mask of each step, <c>[rows, columns]</c>: the step's shares of attention, which sum to 1 for each row.
    /// </summary>
    public IReadOnlyList<Tensor<T>> StepMasks { get; }
}
