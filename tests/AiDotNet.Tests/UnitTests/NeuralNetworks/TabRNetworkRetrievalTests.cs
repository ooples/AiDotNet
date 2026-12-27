using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary><see cref="TabRNetwork{T}"/> was a plain chain of dense layers: it kept no training rows and looked none up.</summary>
[Collection("EngineCurrentGlobalState")]
public class TabRNetworkRetrievalTests
{
    private static TabRNetwork<double> Create(NeuralNetworkTaskType task = NeuralNetworkTaskType.Regression, int outputs = 1)
        => new TabRNetwork<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, task, inputSize: 3, outputSize: outputs) { RandomSeed = 7 },
            new TabROptions<double> { EmbeddingDimension = 8, NumNeighbors = 4 });

    private static Tensor<double> Rows(int rows, int seed)
    {
        var random = new Random(seed);
        return new Tensor<double>(Enumerable.Range(0, rows * 3).Select(_ => random.NextDouble() * 2 - 1).ToArray(), new[] { rows, 3 });
    }

    private static Tensor<double> Targets(Tensor<double> rows, double offset = 0)
    {
        double[] x = rows.ToArray();
        return new Tensor<double>(
            Enumerable.Range(0, x.Length / 3).Select(i => x[3 * i] - x[3 * i + 1] * x[3 * i + 2] + offset).ToArray(), new[] { x.Length / 3, 1 });
    }

    [Fact]
    public void EveryLayerTrainsTheRetrievalIncluded()
    {
        var model = Create();
        var x = Rows(12, 1);
        NetworkFaultChecks.AssertEveryLayerTrains(model, () =>
        {
            for (int i = 0; i < 5; i++) model.Train(x, Targets(x));
        });
    }

    /// <summary>The same weights with other neighbours' targets must answer differently.</summary>
    [Fact]
    public void TheTargetsOfTheTrainingRowsReachTheAnswer()
    {
        var x = Rows(12, 1);
        var first = Create();
        var second = Create();
        first.ComputeGradients(x, Targets(x));
        second.ComputeGradients(x, Targets(x, offset: 3));
        Assert.Equal(first.GetParameters().ToArray(), second.GetParameters().ToArray());

        var query = Rows(4, 2);
        double[] a = first.Predict(query).ToArray(), b = second.Predict(query).ToArray();
        Assert.True(a.Zip(b, (p, q) => Math.Abs(p - q)).Max() > 1e-6);
    }

    /// <summary>The training rows are data: the parameter vector must not grow with them, and a copy must have them.</summary>
    [Fact]
    public void TheTrainingRowsAreNotParametersAndACopyKeepsThem()
    {
        var x = Rows(12, 1);
        var model = Create();
        model.Train(x, Targets(x));
        int before = model.GetParameters().Length;
        var more = Rows(12, 7);
        model.Train(more, Targets(more));
        Assert.Equal(before, model.GetParameters().Length);

        var query = Rows(4, 2);
        Assert.Equal(model.Predict(query).ToArray(), model.Clone().Predict(query).ToArray());
        Assert.Equal(model.Predict(query).ToArray(), model.WithParameters(model.GetParameters()).Predict(query).ToArray());
    }

    /// <summary>A training row that retrieved itself would read its own target.</summary>
    [Fact]
    public void ATrainingRowDoesNotReadItsOwnTarget()
    {
        var x = Rows(6, 3);
        double[] targets = Targets(x).ToArray();
        double[] changed = (double[])targets.Clone();
        changed[0] += 5;

        double[] Answers(double[] values)
        {
            var model = Create();
            model.ComputeGradients(x, new Tensor<double>(values, new[] { 6, 1 }));
            model.SetTrainingMode(false);
            return model.ForwardForTraining(x).ToArray();
        }

        double[] before = Answers(targets), after = Answers(changed);
        Assert.Equal(before[0], after[0], 10);
        Assert.Contains(Enumerable.Range(1, 5), i => Math.Abs(before[i] - after[i]) > 1e-9);
    }

    [Fact]
    public void ABatchIsAnsweredAsItsRows()
    {
        var model = Create();
        var x = Rows(12, 1);
        model.Train(x, Targets(x));
        NetworkFaultChecks.AssertBatchEqualsRows(model.Predict, Rows(5, 4));
    }

    [Fact]
    public void AReopenedNetworkStillHasItsTrainingRows()
    {
        var model = Create();
        var x = Rows(12, 1);
        for (int i = 0; i < 3; i++) model.Train(x, Targets(x));
        NetworkFaultChecks.AssertReopensIdentically(model, Create(), Rows(5, 4));
    }

    [Fact]
    public void TheSameSeedGivesTheSameNetwork()
    {
        double[] Run()
        {
            var model = Create();
            var x = Rows(12, 1);
            for (int i = 0; i < 3; i++) model.Train(x, Targets(x));
            return model.Predict(Rows(5, 4)).ToArray();
        }

        Assert.Equal(Run(), Run());
    }

    [Fact]
    public void AClassifierTakesOneHotTargets()
    {
        var model = Create(NeuralNetworkTaskType.MultiClassClassification, outputs: 3);
        var x = Rows(9, 5);
        var targets = new Tensor<double>(Enumerable.Range(0, 27).Select(i => i % 3 == i / 3 % 3 ? 1.0 : 0.0).ToArray(), new[] { 9, 3 });
        model.Train(x, targets);
        double[] answer = model.Predict(Rows(2, 6)).ToArray();
        Assert.Equal(6, answer.Length);
        Assert.Equal(1.0, answer.Take(3).Sum(), 6);
    }
}
