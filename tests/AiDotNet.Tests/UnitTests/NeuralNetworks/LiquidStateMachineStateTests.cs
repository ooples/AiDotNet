using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// The reservoir ran a batch of sequences as one long sequence, a time series lost its state before every step, and a
/// training forward started from whatever state the forward before it had left.
/// </summary>
public class LiquidStateMachineStateTests
{
    private const int Batch = 3, Steps = 4, Features = 2;

    private static LiquidStateMachine<double> NewMachine(int seed = 5) =>
        new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: Features, outputSize: 1) { RandomSeed = seed }, reservoirSize: 12);

    private static Tensor<double> Sequences() => new(
        Enumerable.Range(0, Batch * Steps * Features).Select(i => Math.Sin(0.9 * i + 0.3)).ToArray(),
        new[] { Batch, Steps, Features });

    private static Tensor<double> Targets() => new(
        Enumerable.Range(0, Batch * Steps).Select(i => Math.Cos(0.7 * i)).ToArray(), new[] { Batch, Steps, 1 });

    private static List<Tensor<double>> StepsOfTheFirstSequence()
    {
        double[] values = Sequences().ToArray();
        return Enumerable.Range(0, Steps)
            .Select(t => new Tensor<double>(values.Skip(t * Features).Take(Features).ToArray(), new[] { 1, Features })).ToList();
    }

    [Fact]
    public void EverySequenceOfABatchGetsTheAnswerItGetsAlone()
    {
        var machine = NewMachine();
        Assert.Equal(new[] { Batch, Steps, 1 }, machine.Predict(Sequences()).Shape.ToArray());
        NetworkFaultChecks.AssertBatchEqualsRows(machine.Predict, Sequences());
    }

    [Fact]
    public void ASimulatedSeriesAnswersLikeTheSameSequenceInOnePiece()
    {
        var machine = NewMachine();
        double[] whole = machine.Predict(new Tensor<double>(Sequences().ToArray().Take(Steps * Features).ToArray(),
            new[] { 1, Steps, Features })).ToArray();
        double[] stepwise = machine.SimulateTimeSeries(StepsOfTheFirstSequence()).SelectMany(o => o.ToArray()).ToArray();
        NetworkFaultChecks.AssertClose(whole, stepwise, 1e-12, "series");
    }

    [Fact]
    public void EveryTrainingForwardStartsFromTheSameState()
    {
        var machine = NewMachine();
        double[] first = machine.ForwardForTraining(Sequences()).ToArray();
        var oneSequence = new Tensor<double>(Sequences().ToArray().Take(Steps * Features).ToArray(), new[] { 1, Steps, Features });
        machine.ForwardForTraining(oneSequence);
        Assert.Equal(first, machine.ForwardForTraining(Sequences()).ToArray());
    }

    [Fact]
    public void BothTrainedLayersLearnFromABatchAndAReopenedMachineAnswersTheSame()
    {
        var machine = NewMachine();
        machine.Predict(Sequences());
        // Layer 1 is the reservoir, which stays as it was drawn (Maass et al. 2002).
        var before = machine.Layers.Take(3).Select(layer => layer.GetParameters().ToArray()).ToList();
        for (int step = 0; step < 3; step++) machine.Train(Sequences(), Targets());
        Assert.NotEqual(before[0], machine.Layers[0].GetParameters().ToArray());
        Assert.Equal(before[1], machine.Layers[1].GetParameters().ToArray());
        Assert.NotEqual(before[2], machine.Layers[2].GetParameters().ToArray());
        NetworkFaultChecks.AssertReopensIdentically(machine, NewMachine(seed: 6), Sequences());
    }

    [Fact]
    public void ASeriesTrainsStepByStep()
    {
        var machine = NewMachine();
        machine.Predict(Sequences());
        double[] before = machine.GetParameters().ToArray();
        var targets = Enumerable.Range(0, Steps).Select(t => new Tensor<double>(new[] { Math.Cos(t) }, new[] { 1, 1 })).ToList();
        machine.TrainOnTimeSeries(StepsOfTheFirstSequence(), targets);
        double[] after = machine.GetParameters().ToArray();
        Assert.False(before.SequenceEqual(after));
        Assert.All(after, value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    [Fact]
    public void ASeriesCarriesItsStateFromStepToStepWhileItTrains()
    {
        // Control: one step of a series trains like one separate step. From the second step on, the series reads the
        // state the first step left, and separate steps each start from an empty state, so their updates differ. A
        // series that reset the reservoir before every step would train like the separate steps.
        var steps = StepsOfTheFirstSequence();
        var targets = Enumerable.Range(0, Steps).Select(t => new Tensor<double>(new[] { Math.Cos(t) }, new[] { 1, 1 })).ToList();

        double[] Series(int count)
        {
            var machine = NewMachine();
            machine.Predict(Sequences());
            machine.TrainOnTimeSeries(steps.Take(count).ToList(), targets.Take(count).ToList());
            return machine.GetParameters().ToArray();
        }

        double[] Separate(int count)
        {
            var machine = NewMachine();
            machine.Predict(Sequences());
            for (int t = 0; t < count; t++) machine.Train(steps[t], targets[t]);
            return machine.GetParameters().ToArray();
        }

        NetworkFaultChecks.AssertClose(Separate(1), Series(1), 1e-12, "one step");
        Assert.False(Series(2).SequenceEqual(Separate(2)), "The second step of the series did not read the first step's state.");
    }

    [Fact]
    public void TheSameSeedGivesTheSameMachine()
        => Assert.Equal(NewMachine().Predict(Sequences()).ToArray(), NewMachine().Predict(Sequences()).ToArray());
}
