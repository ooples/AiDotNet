using AiDotNet.LossFunctions;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// The weighted sum of the losses of single rows, where a loss function by itself gives the mean over all rows.
/// </summary>
/// <typeparam name="T">The numeric type of the loss.</typeparam>
internal static class GraphRowLosses<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>Σ weight of a row · loss of that row alone, with operations the gradient tape records.</summary>
    /// <param name="loss">The loss function.</param>
    /// <param name="predictions">[rows, outputs].</param>
    /// <param name="labels">[rows, outputs].</param>
    /// <param name="weights">[rows, 1].</param>
    internal static Tensor<T> WeightedSum(LossFunctionBase<T> loss, Tensor<T> predictions, Tensor<T> labels, Tensor<T> weights)
    {
        if (RowLosses(loss, predictions, labels) is { } rows)
            return Engine.ReduceSum(Engine.TensorMultiply(rows, weights), [0, 1], keepDims: false);

        // Any other loss, one row at a time.
        int outputs = predictions.Shape[1];
        Tensor<T>? sum = null;
        for (int row = 0; row < predictions.Shape[0]; row++)
        {
            var single = loss.ComputeTapeLoss(
                Engine.TensorSlice(predictions, [row, 0], [1, outputs]), Engine.TensorSlice(labels, [row, 0], [1, outputs]));
            var weighted = Engine.TensorMultiply(Engine.Reshape(single, [1, 1]), Engine.TensorSlice(weights, [row, 0], [1, 1]));
            sum = sum is null ? weighted : Engine.TensorAdd(sum, weighted);
        }

        return Engine.ReduceSum(
            sum ?? throw new ArgumentException("There are no rows to score.", nameof(predictions)), [0, 1], keepDims: false);
    }

    // [rows, 1] for the losses the graph networks use by default, or null.
    private static Tensor<T>? RowLosses(LossFunctionBase<T> loss, Tensor<T> predictions, Tensor<T> labels)
    {
        if (!predictions._shape.SequenceEqual(labels._shape)) return null;
        if (loss.GetType() == typeof(CrossEntropyWithLogitsLoss<T>) && predictions.Shape[1] > 1
            && loss is CrossEntropyWithLogitsLoss<T> { ClassAxis: null or 1 or -1 })
        {
            return Engine.TensorNegate(Engine.ReduceSum(
                Engine.TensorMultiply(labels, Engine.TensorLogSoftmax(predictions, axis: 1)), [1], keepDims: true));
        }

        if (loss.GetType() == typeof(BinaryCrossEntropyWithLogitsLoss<T>))
        {
            return Engine.ReduceMean(
                Engine.TensorSubtract(Engine.Softplus(predictions), Engine.TensorMultiply(predictions, labels)), [1], keepDims: true);
        }

        if (loss.GetType() == typeof(MeanSquaredErrorLoss<T>))
        {
            var difference = Engine.TensorSubtract(predictions, labels);
            return Engine.ReduceMean(Engine.TensorMultiply(difference, difference), [1], keepDims: true);
        }

        return null;
    }
}
