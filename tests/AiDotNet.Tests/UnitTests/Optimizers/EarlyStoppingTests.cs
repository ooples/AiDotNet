using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// The early-stopping rule of <see cref="OptimizerBase{T, TInput, TOutput}"/>: stop once the best fitness has not
/// improved by more than the minimum delta for the configured patience, as in Keras and PyTorch Lightning.
/// </summary>
public class EarlyStoppingTests
{
    /// <summary>Scores from before the patience starts neither use it up nor are the best that later ones must beat.</summary>
    [Fact]
    public void Patience_CountsFromItsFirstIteration()
    {
        var optimizer = new RecordingOptimizer(OptionsFor(higherIsBetter: false, patience: 3));
        optimizer.StartPatienceAt(5);
        Assert.False(optimizer.Record(0, 1.0));
        for (int i = 1; i < 8; i++) Assert.False(optimizer.Record(i, 2.0));
        Assert.True(optimizer.Record(8, 2.0));
    }

    private static OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>> OptionsFor(
        bool higherIsBetter, int patience, double minDelta = 0.0) => new()
        {
            UseEarlyStopping = true,
            EarlyStoppingPatience = patience,
            EarlyStoppingMinDelta = minDelta,
            FitnessCalculator = higherIsBetter
                ? new RSquaredFitnessCalculator<double, Matrix<double>, Vector<double>>()
                : new MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>>(),
        };

    private sealed class RecordingOptimizer : OptimizerBase<double, Matrix<double>, Vector<double>>
    {
        public RecordingOptimizer(OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>> options)
            : base(null, options)
        {
            InitializeAdaptiveParameters();
        }

        public double LearningRate => CurrentLearningRate;

        public bool Record(int iteration, double fitness, FitType fitType = FitType.GoodFit)
            => UpdateIterationHistoryAndCheckEarlyStopping(iteration,
                new OptimizationStepData<double, Matrix<double>, Vector<double>>
                {
                    FitnessScore = fitness,
                    FitDetectionResult = new FitDetectorResult<double> { FitType = fitType },
                });

        public void StartPatienceAt(int iteration) => PatienceStartsAt = iteration;

        // Bypasses the divergence guard, which ends a run on a non-finite fitness before the rule is asked.
        public void AddHistory(double fitness) => IterationHistoryList.Add(new OptimizationIterationInfo<double>
        {
            Iteration = IterationHistoryList.Count,
            Fitness = fitness,
            FitDetectionResult = new FitDetectorResult<double> { FitType = FitType.GoodFit },
        });

        public override OptimizationResult<double, Matrix<double>, Vector<double>> Optimize(
            OptimizationInputData<double, Matrix<double>, Vector<double>> inputData)
            => throw new NotSupportedException();

        public override OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>> GetOptions() => Options;
    }

    // The number of iterations recorded before the run stops, or -1 if it never does.
    private static int StopsAfter(RecordingOptimizer optimizer, params double[] fitness)
    {
        for (int i = 0; i < fitness.Length; i++)
        {
            if (optimizer.Record(i, fitness[i])) return i + 1;
        }

        return -1;
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SteadyImprovementPastThePatience_KeepsTraining(bool higherIsBetter)
    {
        var fitness = Enumerable.Range(0, 40).Select(i => higherIsBetter ? i * 0.01 : 1.0 - i * 0.01).ToArray();

        Assert.Equal(-1, StopsAfter(new RecordingOptimizer(OptionsFor(higherIsBetter, patience: 5)), fitness));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void StopsOnceThePatienceIsUsedUp_AndAnImprovementRestartsIt(bool higherIsBetter)
    {
        double sign = higherIsBetter ? 1.0 : -1.0;
        // Best at 2 (index 1); two misses; a new best at index 4; then a tie and two worse values use up patience 3.
        var fitness = new[] { 1.0, 2.0, 1.5, 2.0, 3.0, 3.0, 2.0, 2.9, 9.0 }.Select(v => v * sign).ToArray();

        Assert.Equal(8, StopsAfter(new RecordingOptimizer(OptionsFor(higherIsBetter, patience: 3)), fitness));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void MinDelta_IgnoresSmallSteps_ButCountsTheirSum(bool higherIsBetter)
    {
        double sign = higherIsBetter ? 1.0 : -1.0;
        // Exactly representable values. A change equal to the delta is not an improvement; 0.75 over the reference is.
        var steps = new[] { 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.25, 1.25 }.Select(v => v * sign).ToArray();

        Assert.Equal(-1, StopsAfter(new RecordingOptimizer(OptionsFor(higherIsBetter, 3, 0.5)), steps.Take(6).ToArray()));
        Assert.Equal(7, StopsAfter(new RecordingOptimizer(OptionsFor(higherIsBetter, 3, 0.5)), steps));
        Assert.Equal(3, StopsAfter(new RecordingOptimizer(OptionsFor(higherIsBetter, 2, 0.5)), steps));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void PatienceZeroAndOne_StopAtTheFirstIterationWithoutImprovement(int patience)
    {
        var optimizer = new RecordingOptimizer(OptionsFor(higherIsBetter: false, patience));

        Assert.False(optimizer.ShouldEarlyStop()); // nothing recorded yet
        Assert.Equal(4, StopsAfter(optimizer, 3.0, 2.0, 1.0, 1.0, 0.5));
    }

    [Fact]
    public void NaNReference_IsReplacedByTheFirstRealFitness()
    {
        var optimizer = new RecordingOptimizer(OptionsFor(higherIsBetter: false, patience: 2));
        foreach (double fitness in new[] { double.NaN, 3.0, 2.0, 1.0 }) optimizer.AddHistory(fitness);

        Assert.False(optimizer.ShouldEarlyStop());
    }

    [Fact]
    public void EarlyStoppingTurnedOff_NeverStops_WhoeverAsks()
    {
        var options = OptionsFor(higherIsBetter: false, patience: 2);
        options.UseEarlyStopping = false;
        var optimizer = new RecordingOptimizer(options);

        Assert.Equal(-1, StopsAfter(optimizer, Enumerable.Repeat(1.0, 20).ToArray()));
        Assert.False(optimizer.ShouldEarlyStop());
    }

    [Fact]
    public void PlateauReduction_JudgesTheLowerRateOnItsOwnWindow()
    {
        var options = OptionsFor(higherIsBetter: false, patience: 2);
        options.InitialLearningRate = 0.1;
        options.MaxLearningRateReductionsOnPlateau = 1;
        options.PlateauLearningRateReductionFactor = 0.5;
        var optimizer = new RecordingOptimizer(options);

        // The first plateau (index 2) halves the rate. 5.0 and 4.0 are worse than the earlier 1.0 but improve within
        // the new window; the second plateau stops the run.
        Assert.Equal(7, StopsAfter(optimizer, 1.0, 1.0, 1.0, 5.0, 4.0, 4.0, 4.0, 4.0));
        Assert.Equal(0.05, optimizer.LearningRate, 12);
    }

    [Fact]
    public void SecondRunOnTheSameOptimizer_GetsItsOwnPatience()
    {
        var optimizer = new RecordingOptimizer(OptionsFor(higherIsBetter: false, patience: 2));

        Assert.Equal(3, StopsAfter(optimizer, 1.0, 1.0, 1.0));
        Assert.Equal(-1, StopsAfter(optimizer, 9.0, 8.0, 7.0, 6.0));
    }

    [Fact]
    public void PoorFitRating_DoesNotStopAnImprovingRun()
    {
        var optimizer = new RecordingOptimizer(OptionsFor(higherIsBetter: false, patience: 4));

        for (int i = 0; i < 30; i++) Assert.False(optimizer.Record(i, 30.0 - i, FitType.Underfit));
    }

    [Fact]
    public void OptionsSavedWithTheRemovedBadFitPatience_StillLoad()
    {
        // The call OptimizerBase.Deserialize makes on the options stored in a saved optimizer.
        var options = Newtonsoft.Json.JsonConvert
            .DeserializeObject<AdamOptimizerOptions<double, Matrix<double>, Vector<double>>>(
                "{\"EarlyStoppingPatience\":4,\"BadFitPatience\":7,\"MaxIterations\":33}");

        Assert.NotNull(options);
        Assert.Equal(4, options.EarlyStoppingPatience);
        Assert.Equal(33, options.MaxIterations);
        Assert.Equal(0.0, options.EarlyStoppingMinDelta);
    }

    [Fact]
    public void RecordedLosses_AreLowerIsBetter_WhateverTheFitnessDirection()
    {
        // R-squared is higher-is-better; the losses of an outside loop are not.
        var falling = new RecordingOptimizer(OptionsFor(higherIsBetter: true, patience: 2));
        for (int i = 0; i < 20; i++) Assert.False(RecordLoss(falling, i, 20.0 - i));

        var rising = new RecordingOptimizer(OptionsFor(higherIsBetter: true, patience: 2));
        Assert.False(RecordLoss(rising, 0, 1.0));
        Assert.False(RecordLoss(rising, 1, 2.0));
        Assert.True(RecordLoss(rising, 2, 3.0));
    }

    [Fact]
    public void RecordedLosses_AreNotReadWhenEarlyStoppingIsOff_OrThereIsNoOptimizer()
    {
        var options = OptionsFor(higherIsBetter: false, patience: 1);
        options.UseEarlyStopping = false;

        Assert.False(OptimizerBase<double, Matrix<double>, Vector<double>>.RecordLossAndCheckEarlyStopping(
            new RecordingOptimizer(options), 0, () => throw new InvalidOperationException("read")));
        Assert.False(OptimizerBase<double, Matrix<double>, Vector<double>>.RecordLossAndCheckEarlyStopping(
            null, 0, () => throw new InvalidOperationException("read")));
    }

    private static bool RecordLoss(RecordingOptimizer optimizer, int epoch, double loss)
        => OptimizerBase<double, Matrix<double>, Vector<double>>.RecordLossAndCheckEarlyStopping(optimizer, epoch, () => loss);

    [Theory]
    [InlineData(-1e-9)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void MinDelta_RejectsValuesThatCannotBeAThreshold(double value)
    {
        var options = new OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>();

        Assert.Throws<ArgumentOutOfRangeException>(() => options.EarlyStoppingMinDelta = value);
        Assert.Equal(0.0, options.EarlyStoppingMinDelta);
    }

    [Fact]
    public void MinDelta_SurvivesCopyingAndSerialization()
    {
        var options = new AdamOptimizerOptions<double, Matrix<double>, Vector<double>> { EarlyStoppingMinDelta = 0.125 };

        Assert.Equal(0.125,
            new OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>(options).EarlyStoppingMinDelta);

        var restored = new AdamOptimizer<double, Matrix<double>, Vector<double>>(null,
            new AdamOptimizerOptions<double, Matrix<double>, Vector<double>>());
        restored.Deserialize(new AdamOptimizer<double, Matrix<double>, Vector<double>>(null, options).Serialize());
        Assert.Equal(0.125, restored.GetOptions().EarlyStoppingMinDelta);
    }
}
