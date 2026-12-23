using AiDotNet.Models.Inputs;

namespace AiDotNet.Interfaces;

/// <summary>
/// A model that can use more than sample weights during training: starting scores, ranking groups, label bounds or a
/// separate validation set.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <typeparam name="TInput">The input type.</typeparam>
/// <typeparam name="TOutput">The target type.</typeparam>
/// <remarks>
/// A model that only uses sample weights implements <see cref="ISampleWeightedModel{T, TInput, TOutput}"/> instead.
/// </remarks>
public interface IRowDataModel<T, TInput, TOutput>
{
    /// <summary>Trains the model with the given row data.</summary>
    /// <param name="x">The features, one row per sample.</param>
    /// <param name="y">The targets.</param>
    /// <param name="rowData">The extra data. Its per-row settings have one entry per row of <paramref name="x"/>.</param>
    /// <exception cref="NotSupportedException">
    /// A setting is given that this model does not use. The message names it.
    /// </exception>
    void Train(TInput x, TOutput y, TrainingRowData<T, TInput, TOutput> rowData);
}
