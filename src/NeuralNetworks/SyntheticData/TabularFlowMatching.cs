using System.Collections.Generic;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// TabbyFlow's variational flow matching: noise moves to a row along a line, and the network names the row at its end.
/// </summary>
/// <remarks>
/// Guzman-Cordero, Eijkelboom and van de Meent 2025, "Exponential Family Variational Flow Matching for Tabular Data Generation",
/// as in the authors' code: a normal likelihood for the numbers, whose weight falls to 0 over the training, a softmax for each
/// category, and an adaptive fifth-order solver from time 0 to 0.999.
/// </remarks>
internal sealed class TabularFlowMatching<T> : TabularNoiseProcess<T>
{
    private const double Tightening = 1 - 0.01;
    private const double EndTime = 0.999;
    private const double SolverTolerance = 1e-5;

    public TabularFlowMatching(int numberCount, IReadOnlyList<int> cardinalities)
        : base(numberCount, cardinalities)
    {
    }

    /// <inheritdoc/>
    public override TrainingBatch Draw(Tensor<T> numbers, Tensor<T> categories, double[] weights, double progress, Random random)
        => Batch(numbers, categories, weights, 1 - progress, weights.Select(_ => random.NextDouble()).ToArray(),
            Normal(weights.Length, NumberCount + CategoryWidth, random));

    /// <summary>A training step with given draws.</summary>
    internal TrainingBatch Batch(Tensor<T> numbers, Tensor<T> categories, double[] weights, double numberWeight, double[] times,
        Tensor<T> noise)
    {
        var rows = Engine.TensorAdd(
            Scaled(Join(numbers, categories), Column(times)),
            Scaled(noise, Column(times.Select(time => 1 - time).ToArray())));

        // The likelihood of the numbers, with a variance that shrinks towards the end of the path.
        var variances = times.Select(time => 1 - Tightening * time * time).ToArray();
        double constant = 0;
        for (int row = 0; row < weights.Length; row++)
            constant += weights[row] * 0.5 * NumberCount * Math.Log(2 * Math.PI * variances[row]);
        return new TrainingBatch(rows, Column(times), new[]
        {
            numbers,
            Column(weights.Select((weight, row) => numberWeight * weight * 0.5 / variances[row]).ToArray()),
            Scaled(categories, Column(weights)),
            new Tensor<double>(new[] { numberWeight * constant }, new[] { 1 }).Cast<T>(),
        });
    }

    /// <inheritdoc/>
    public override Tensor<T> Loss(Tensor<T> output, IReadOnlyList<Tensor<T>> targets)
    {
        var loss = targets[3];
        if (NumberCount > 0)
        {
            var error = Engine.TensorSubtract(Numbers(output), targets[0]);
            loss = Engine.TensorAdd(loss, Sum(Scaled(Engine.TensorMultiply(error, error), targets[1])));
        }

        if (CategoryWidth > 0)
        {
            var logShares = PerColumn(Categories(output), column => Engine.TensorLogSoftmax(column, axis: 1));
            loss = Engine.TensorSubtract(loss, Sum(Engine.TensorMultiply(targets[2], logShares)));
        }

        return loss;
    }

    /// <inheritdoc/>
    public override (Tensor<T> Numbers, Tensor<int>[] Categories) Sample(
        int count, Func<Tensor<T>, Tensor<T>, Tensor<T>> network, Random random)
    {
        var rows = SampleFrom(Normal(count, NumberCount + CategoryWidth, random), network);
        return (Numbers(rows).Contiguous(), CategoryWidth == 0 ? Array.Empty<Tensor<int>>() : Largest(Categories(rows)));
    }

    /// <summary>Moves given noise to the end of the path.</summary>
    internal Tensor<T> SampleFrom(Tensor<T> noise, Func<Tensor<T>, Tensor<T>, Tensor<T>> network)
        => DormandPrinceSolver<T>.Solve(
            (time, rows) => Velocity(rows, Finite(network(rows, Column(Enumerable.Repeat(time, rows.Shape[0]).ToArray()))), time),
            noise, 0.0, EndTime, SolverTolerance, SolverTolerance);

    /// <summary>Where the rows are heading, given the end the network expects.</summary>
    internal Tensor<T> Velocity(Tensor<T> rows, Tensor<T> output, double time)
    {
        var end = CategoryWidth == 0
            ? output
            : Join(Numbers(output), PerColumn(Categories(output), column => Engine.TensorExp(Engine.TensorLogSoftmax(column, axis: 1))));
        return Engine.TensorMultiplyScalar(
            Engine.TensorSubtract(end, Engine.TensorMultiplyScalar(rows, NumOps.FromDouble(Tightening))),
            NumOps.FromDouble(1 / (1 - Tightening * time)));
    }
}
