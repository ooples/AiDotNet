using System.Collections.Generic;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// The way from noise to a table row that a network learns: what a training step shows the network, how its answer is judged,
/// and how new rows come out.
/// </summary>
/// <remarks>
/// A row is its numeric values followed by the one-hot codes of its categories. Every method works on a whole batch.
/// </remarks>
internal abstract class TabularNoiseProcess<T>
{
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    protected TabularNoiseProcess(int numberCount, IReadOnlyList<int> cardinalities)
    {
        NumberCount = numberCount;
        Cardinalities = cardinalities.ToArray();
        CategoryWidth = Cardinalities.Sum();
    }

    /// <summary>The number of numeric values of a row.</summary>
    public int NumberCount { get; }

    /// <summary>The number of categories of each categorical column.</summary>
    public int[] Cardinalities { get; }

    /// <summary>The length of all one-hot codes together.</summary>
    public int CategoryWidth { get; }

    protected static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>What a training step needs besides the network.</summary>
    /// <param name="Rows">The noisy rows.</param>
    /// <param name="Times">The time of each row, <c>[rows, 1]</c>.</param>
    /// <param name="Targets">What <see cref="Loss"/> compares the network's answer with.</param>
    internal sealed record TrainingBatch(Tensor<T> Rows, Tensor<T> Times, Tensor<T>[] Targets);

    /// <summary>Draws the times and the noise of a training step.</summary>
    /// <param name="numbers">The numeric values, <c>[rows, numbers]</c>.</param>
    /// <param name="categories">The one-hot codes, <c>[rows, width]</c>.</param>
    /// <param name="weights">What each row counts in the loss, 0 for a row that only fills the batch.</param>
    /// <param name="progress">The share of the training that is done, 0 at its start.</param>
    /// <param name="random">The generator of the draws.</param>
    public abstract TrainingBatch Draw(Tensor<T> numbers, Tensor<T> categories, double[] weights, double progress, Random random);

    /// <summary>The loss of the network's answer, one value.</summary>
    /// <param name="output">The answer, <c>[rows, values]</c>.</param>
    /// <param name="targets">The targets of <see cref="Draw"/>.</param>
    public abstract Tensor<T> Loss(Tensor<T> output, IReadOnlyList<Tensor<T>> targets);

    /// <summary>Writes new rows.</summary>
    /// <param name="count">The number of rows.</param>
    /// <param name="network">The network: from rows and their times, <c>[rows, 1]</c>, to its answer.</param>
    /// <param name="random">The generator of the draws.</param>
    /// <returns>The numeric values and the number of each row's category in each column.</returns>
    public abstract (Tensor<T> Numbers, Tensor<int>[] Categories) Sample(
        int count, Func<Tensor<T>, Tensor<T>, Tensor<T>> network, Random random);

    /// <summary>A column of one value per row.</summary>
    protected static Tensor<T> Column(double[] values)
        => new Tensor<double>(values, new[] { values.Length, 1 }).Cast<T>();

    /// <summary>One value per row, repeated over a width.</summary>
    protected static Tensor<T> Wide(Tensor<T> column, int width)
        => Engine.TensorBroadcastTo(column, new[] { column.Shape[0], width });

    protected static Tensor<T> Scaled(Tensor<T> values, Tensor<T> column)
        => Engine.TensorMultiply(values, Wide(column, values.Shape[1]));

    protected static Tensor<T> Normal(int rows, int width, Random random)
    {
        var values = new Tensor<T>(new[] { rows, width });
        if (values.Length > 0) SeededNoiseTensors.FillStandardNormal(values, random);
        return values;
    }

    protected static Tensor<T> Sum(Tensor<T> values)
        => Engine.Reshape(Engine.ReduceSum(values, new[] { 0, 1 }, keepDims: false), new[] { 1 });

    /// <summary>The two parts side by side; either may be empty.</summary>
    protected static Tensor<T> Join(Tensor<T> numbers, Tensor<T> categories)
        => numbers.Shape[1] == 0 ? categories
            : categories.Shape[1] == 0 ? numbers
            : Engine.TensorConcatenate(new[] { numbers, categories }, axis: 1);

    protected Tensor<T> Numbers(Tensor<T> rows) => Engine.TensorNarrow(rows, 1, 0, NumberCount);

    protected Tensor<T> Categories(Tensor<T> rows) => Engine.TensorNarrow(rows, 1, NumberCount, CategoryWidth);

    /// <summary>Applies a function to the values of each categorical column.</summary>
    protected Tensor<T> PerColumn(Tensor<T> values, Func<Tensor<T>, Tensor<T>> map)
    {
        var parts = Split(values).Select(map).ToArray();
        return parts.Length == 1 ? parts[0] : Engine.TensorConcatenate(parts, axis: 1);
    }

    protected IEnumerable<Tensor<T>> Split(Tensor<T> values)
    {
        int offset = 0;
        foreach (int width in Cardinalities)
        {
            yield return Engine.TensorNarrow(values, 1, offset, width);
            offset += width;
        }
    }

    /// <summary>The number of the largest value of each column.</summary>
    protected Tensor<int>[] Largest(Tensor<T> values)
        => Split(values).Select(column => Engine.TensorArgMax(column.Contiguous(), 1)).ToArray();

    protected static Tensor<T> Finite(Tensor<T> output)
    {
        // Also catches infinities: one of them times zero is not a number.
        double sum = NumOps.ToDouble(Engine.TensorSum(Engine.TensorMultiplyScalar(output, NumOps.Zero)));
        if (double.IsNaN(sum))
            throw new InvalidOperationException(
                "The network answered with values that are not numbers, so it can't write rows. Its training has diverged; "
                + "fit it again with a lower learning rate.");
        return output;
    }
}
