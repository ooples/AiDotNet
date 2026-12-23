using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Optimizers;

/// <summary>
/// Regression guard for the inverted default-fitness-direction bug: RSquaredFitnessCalculator (the
/// DEFAULT calculator on OptimizationAlgorithmOptions) declared isHigherScoreBetter: false while
/// GetFitnessScore returns the RAW R² with no internal negation (despite docs claiming "the
/// calculator handles this internally"). IsBetterFitness therefore preferred LOWER R², so every
/// optimizer's UpdateBestSolution kept the WORST iterate ever evaluated — typically the untrained
/// pre-training baseline from PrepareAndEvaluateSolution. Observed: a facade NN trained 250 epochs
/// on a perfectly-correlated y = 0.58x returned a model ANTI-correlated with the target (the random
/// init happened to slope negative; per-epoch fitness improved monotonically -4.38 → -4.00 while
/// the returned BestSolution stayed frozen at the baseline).
/// </summary>
public class FitnessDirectionRegressionTests
{
    [Fact]
    public void RSquared_calculators_prefer_higher_scores()
    {
        var r2 = new RSquaredFitnessCalculator<double, Matrix<double>, Vector<double>>();
        Assert.True(r2.IsHigherScoreBetter, "R² is a higher-is-better metric");
        Assert.True(r2.IsBetterFitness(0.9, 0.1), "R² 0.9 must beat 0.1");
        Assert.False(r2.IsBetterFitness(-4.0, 0.5), "negative R² must not beat positive");

        var adj = new AdjustedRSquaredFitnessCalculator<double, Matrix<double>, Vector<double>>();
        Assert.True(adj.IsHigherScoreBetter, "Adjusted R² is a higher-is-better metric");
        Assert.True(adj.IsBetterFitness(0.9, 0.1));
    }

    [Fact]
    public void Error_calculators_still_prefer_lower_scores()
    {
        var mse = new MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>>();
        Assert.False(mse.IsHigherScoreBetter);
        Assert.True(mse.IsBetterFitness(0.1, 0.9), "MSE 0.1 must beat 0.9");
    }

    private const BindingFlags Hidden = BindingFlags.Instance | BindingFlags.NonPublic;

    private static IFitnessCalculator<double, Matrix<double>, Vector<double>> Calculator(bool higherIsBetter) => higherIsBetter
        ? new RSquaredFitnessCalculator<double, Matrix<double>, Vector<double>>()
        : new MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>>();

    public static IEnumerable<object[]> SearchesInBothDirections()
        => from name in new[] { "BFGS", "DFP", "LBFGS", "ConjugateGradient", "TrustRegion", "CoordinateDescent", "CMAES", "Powell" }
           from higherIsBetter in new[] { true, false }
           select new object[] { name, higherIsBetter };

    private static OptimizerBase<double, Matrix<double>, Vector<double>> Search(
        string name, IFullModel<double, Matrix<double>, Vector<double>> model, bool higherIsBetter)
    {
        var fitness = Calculator(higherIsBetter);
        return name switch
        {
            "BFGS" => new BFGSOptimizer<double, Matrix<double>, Vector<double>>(model, new BFGSOptimizerOptions<double, Matrix<double>, Vector<double>>
                { MaxIterations = 40, UseEarlyStopping = false, FitnessCalculator = fitness }),
            "DFP" => new DFPOptimizer<double, Matrix<double>, Vector<double>>(model, new DFPOptimizerOptions<double, Matrix<double>, Vector<double>>
                { MaxIterations = 40, UseEarlyStopping = false, FitnessCalculator = fitness }),
            "LBFGS" => new LBFGSOptimizer<double, Matrix<double>, Vector<double>>(model, new LBFGSOptimizerOptions<double, Matrix<double>, Vector<double>>
                { MaxIterations = 40, UseEarlyStopping = false, FitnessCalculator = fitness }),
            "ConjugateGradient" => new ConjugateGradientOptimizer<double, Matrix<double>, Vector<double>>(model, new ConjugateGradientOptimizerOptions<double, Matrix<double>, Vector<double>>
                { MaxIterations = 40, UseEarlyStopping = false, FitnessCalculator = fitness }),
            "TrustRegion" => new TrustRegionOptimizer<double, Matrix<double>, Vector<double>>(model, new TrustRegionOptimizerOptions<double, Matrix<double>, Vector<double>>
                { MaxIterations = 40, UseEarlyStopping = false, FitnessCalculator = fitness }),
            "CoordinateDescent" => new CoordinateDescentOptimizer<double, Matrix<double>, Vector<double>>(model, new CoordinateDescentOptimizerOptions<double, Matrix<double>, Vector<double>>
                { MaxIterations = 40, UseEarlyStopping = false, FitnessCalculator = fitness, InitialLearningRate = 0.5, InitialMomentum = 0.0 }),
            "CMAES" => new CMAESOptimizer<double, Matrix<double>, Vector<double>>(model, new CMAESOptimizerOptions<double, Matrix<double>, Vector<double>>
                { MaxGenerations = 60, UseEarlyStopping = false, FitnessCalculator = fitness, Seed = 7 }),
            "Powell" => new PowellOptimizer<double, Matrix<double>, Vector<double>>(model, new PowellOptimizerOptions<double, Matrix<double>, Vector<double>>
                { MaxIterations = 40, UseEarlyStopping = false, FitnessCalculator = fitness, Seed = 7 }),
            _ => throw new ArgumentOutOfRangeException(nameof(name)),
        };
    }

    /// <summary>
    /// A search descends the error whichever way its fitness calculator counts. The line searches and the trust region
    /// used to take the score for a loss, and CMA-ES and Powell took every score for one to maximize.
    /// </summary>
    [Theory]
    [MemberData(nameof(SearchesInBothDirections))]
    public void A_search_lowers_the_error_in_either_direction(string name, bool higherIsBetter)
    {
        var x = new Matrix<double>(40, 2);
        var y = new Vector<double>(40);
        for (int i = 0; i < 40; i++)
        {
            x[i, 0] = Math.Sin(1.3 * i);
            x[i, 1] = Math.Cos(2.1 * i);
            y[i] = 2.0 * x[i, 0] - x[i, 1];
        }

        double Error(IFullModel<double, Matrix<double>, Vector<double>> model)
        {
            var predicted = model.Predict(x);
            return Enumerable.Range(0, 40).Average(i => Math.Pow(predicted[i] - y[i], 2));
        }

        var start = new MultipleRegression<double>(new RegressionOptions<double> { UseIntercept = false })
            .WithParameters(new Vector<double>(new[] { 0.0, 0.0 }));
        double before = Error(start);
        var optimizer = Search(name, start, higherIsBetter);
        optimizer.WarmStartFromBoundModel = true;

        var best = optimizer.Optimize(new OptimizationInputData<double, Matrix<double>, Vector<double>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
        }).BestSolution;

        Assert.NotNull(best);
        double after = Error(best);
        Assert.True(after < 0.1 * before, $"{name}: the error went from {before:F4} to {after:F4}.");
    }

    /// <summary>At a temperature near zero simulated annealing takes better solutions and refuses worse ones.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Cold_annealing_refuses_worse_solutions_in_either_direction(bool higherIsBetter)
    {
        var optimizer = new SimulatedAnnealingOptimizer<double, Matrix<double>, Vector<double>>(
            null, new SimulatedAnnealingOptions<double, Matrix<double>, Vector<double>>
            {
                InitialTemperature = 1e-6, FitnessCalculator = Calculator(higherIsBetter),
            });
        var accept = typeof(SimulatedAnnealingOptimizer<double, Matrix<double>, Vector<double>>).GetMethod("AcceptNewSolution", Hidden);
        Assert.NotNull(accept);

        Assert.Equal(higherIsBetter, accept.Invoke(optimizer, new object[] { 1.0, 2.0 }));
        Assert.Equal(!higherIsBetter, accept.Invoke(optimizer, new object[] { 2.0, 1.0 }));
    }

    /// <summary>The upper confidence bound of a score to maximize, the lower one of an error.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Bayesian_search_prefers_the_better_score_in_either_direction(bool higherIsBetter)
    {
        var optimizer = new BayesianOptimizer<double, Matrix<double>, Vector<double>>(
            null, new BayesianOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                AcquisitionFunction = AcquisitionFunctionType.UpperConfidenceBound, FitnessCalculator = Calculator(higherIsBetter),
            }, new FirstCoordinateProcess());
        var acquisition = typeof(BayesianOptimizer<double, Matrix<double>, Vector<double>>).GetMethod("CalculateAcquisitionFunction", Hidden);
        Assert.NotNull(acquisition);

        double At(double score) => Assert.IsType<double>(
            acquisition.Invoke(optimizer, new object[] { new Vector<double>(new[] { score }) }));
        Assert.Equal(higherIsBetter, At(2.0) > At(1.0));
    }

    private sealed class FirstCoordinateProcess : IGaussianProcess<double>
    {
        public void Fit(Matrix<double> X, Vector<double> y) { }

        public (double mean, double variance) Predict(Vector<double> x) => (x[0], 1.0);

        public void UpdateKernel(IKernelFunction<double> kernel) { }
    }

    /// <summary>Settings that adapt to progress read a falling error as progress.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Adaptive_damping_follows_the_direction_of_the_score(bool higherIsBetter)
    {
        var type = typeof(LevenbergMarquardtOptimizer<double, Matrix<double>, Vector<double>>);
        var optimizer = new LevenbergMarquardtOptimizer<double, Matrix<double>, Vector<double>>(
            null, new LevenbergMarquardtOptimizerOptions<double, Matrix<double>, Vector<double>> { FitnessCalculator = Calculator(higherIsBetter) });
        var damping = type.GetField("_dampingFactor", Hidden);
        var update = type.GetMethod("UpdateAdaptiveParameters", Hidden);
        Assert.NotNull(damping);
        Assert.NotNull(update);
        damping.SetValue(optimizer, 0.1);

        update.Invoke(optimizer, new object[]
        {
            new OptimizationStepData<double, Matrix<double>, Vector<double>> { FitnessScore = 0.2 },
            new OptimizationStepData<double, Matrix<double>, Vector<double>> { FitnessScore = 0.5 },
        });

        double after = Assert.IsType<double>(damping.GetValue(optimizer));
        Assert.Equal(higherIsBetter, after > 0.1);
    }

    /// <summary>A better solution leaves more pheromone, also where the score or the loss is negative.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Ants_leave_more_pheromone_on_better_solutions(bool higherIsBetter)
    {
        var type = typeof(AntColonyOptimizer<double, Matrix<double>, Vector<double>>);
        var optimizer = new AntColonyOptimizer<double, Matrix<double>, Vector<double>>(
            null, new AntColonyOptimizationOptions<double, Matrix<double>, Vector<double>> { FitnessCalculator = Calculator(higherIsBetter) });
        var intensity = type.GetField("_currentPheromoneIntensity", Hidden);
        var deposit = type.GetMethod("DepositAmount", Hidden);
        Assert.NotNull(intensity);
        Assert.NotNull(deposit);
        intensity.SetValue(optimizer, 1.0);

        var amounts = new[] { -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0 }
            .Select(score => Assert.IsType<double>(deposit.Invoke(optimizer, new object[] { score }))).ToArray();
        Assert.All(amounts, amount => Assert.True(amount > 0 && !double.IsInfinity(amount), $"deposit {amount}"));
        Assert.Equal(higherIsBetter ? amounts.OrderBy(a => a) : amounts.OrderByDescending(a => a), amounts);
    }

    /// <summary>The genetic algorithm's own calculator decides how its scores are read, not the one on the options.</summary>
    [Fact]
    public void Genetic_scores_are_read_in_the_direction_of_the_calculator_that_made_them()
    {
        var optimizer = new GeneticAlgorithmOptimizer<double, Matrix<double>, Vector<double>>(
            null, new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>> { FitnessCalculator = Calculator(true) },
            fitnessCalculator: Calculator(false));

        Assert.True(optimizer.TryGetRunError(
            new OptimizationResult<double, Matrix<double>, Vector<double>> { BestFitnessScore = 0.3 }, out double error));
        Assert.Equal(0.3, error);
    }

    /// <summary>A calculator for the testing data got an empty set, so every individual scored the same.</summary>
    [Fact]
    public void Genetic_search_scores_on_the_testing_data_when_its_calculator_asks_for_it()
    {
        var x = new Matrix<double>(20, 2);
        var y = new Vector<double>(20);
        var other = new Vector<double>(20);
        for (int i = 0; i < 20; i++)
        {
            x[i, 0] = Math.Sin(1.3 * i);
            x[i, 1] = Math.Cos(2.1 * i);
            y[i] = 2.0 * x[i, 0] - x[i, 1];
            other[i] = 30.0 + y[i];
        }

        var optimizer = new GeneticAlgorithmOptimizer<double, Matrix<double>, Vector<double>>(
            new MultipleRegression<double>(), new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                MaxGenerations = 3, PopulationSize = 10, MinimumFeatures = 2, MaximumFeatures = 2, Seed = 7,
                FitnessCalculator = new MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>>(DataSetType.Testing),
            });
        var result = optimizer.Optimize(new OptimizationInputData<double, Matrix<double>, Vector<double>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = other,
        });

        Assert.NotNull(result.BestSolution);
        var predicted = result.BestSolution.Predict(x);
        double expected = Enumerable.Range(0, 20).Average(i => Math.Pow(predicted[i] - other[i], 2));
        Assert.True(expected > 0);
        Assert.Equal(expected, result.BestFitnessScore, 6);
    }

    /// <summary>A build that scores in the other direction keeps the progress of the adaptive learning rate.</summary>
    [Fact]
    public void The_adaptive_learning_rate_keeps_its_progress_when_the_direction_turns()
    {
        var schedule = new AiDotNet.LearningRateSchedulers.AdaptiveFitnessScheduler(0.1, decay: 0.5);
        Assert.Equal(0.05, schedule.Step(1.0), 12);
        schedule.UseDirection(higherIsBetter: true);
        Assert.Equal(0.05, schedule.CurrentLearningRate, 12);
        Assert.Equal(0.025, schedule.Step(1.0), 12);
        Assert.Equal(0.0125, schedule.Step(2.0), 12);
        schedule.UseDirection(higherIsBetter: false);
        Assert.Equal(0.00625, schedule.Step(2.0), 12);
        Assert.Equal(0.0125, schedule.Step(3.0), 12);
        Assert.Equal(4, schedule.CurrentStep - 1);
    }

    [Fact]
    public async Task Facade_optimizer_returns_an_improved_iterate_not_the_baseline()
    {
        // y = 0.5x on pre-scaled inputs: trivially learnable. Under the inverted comparator the
        // build returns the UNTRAINED baseline; with the fix it must return a model that beats the
        // captured pre-training baseline on MSE. (Asserting on prediction-shape was brittle across
        // architectures — tiny ReLU nets can converge to lopsided fits that are still vastly better
        // than the baseline. MSE-vs-baseline is the exact invariant the bug violated.)
        const int n = 100;
        var x = new double[n];
        var y = new double[n];
        for (int i = 0; i < n; i++)
        {
            x[i] = (i - 50) / 29.0;
            y[i] = 0.5 * x[i];
        }

        // SEEDED init: without architecture.RandomSeed the weights come from the PROCESS-SHARED RNG,
        // so baselineMse — and how well this tiny ReLU net trains from that particular init — varied
        // run to run. CI drew an init that reached only a 19.9% MSE improvement (baseline 2.8469 →
        // 2.2803) and failed the 20% margin by 0.1%, while the same commit passed locally. That is
        // init luck, not a selection-direction regression: a frozen baseline yields resultMse EXACTLY
        // equal to baselineMse, nowhere near a 19.9% gain. Seeding pins the init so this guard tests
        // the comparator direction it was written for rather than the draw of the shared RNG.
        var net = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 1,
            outputSize: 1)
        {
            RandomSeed = 1234,
        });

        var probes = new[] { -1.5, -0.75, 0.0, 0.75, 1.5 };
        var targets = probes.Select(p => 0.5 * p).ToArray();

        double Mse(Func<double, double> f) =>
            probes.Select((p, i) => Math.Pow(f(p) - targets[i], 2)).Average();

        // Capture the untrained baseline's error BEFORE training mutates the instance.
        double baselineMse = Mse(p => net.Predict(
            new Tensor<double>(new[] { 1, 1 }, new Vector<double>(new[] { p })))[0]);

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(net)
            .ConfigureDataLoader(DataLoaders.FromTensors(
                new Tensor<double>(new[] { n, 1 }, new Vector<double>(x)),
                new Tensor<double>(new[] { n, 1 }, new Vector<double>(y))))
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                model: null,
                options: new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 250 }))
            .BuildAsync();

        double resultMse = Mse(p => result.Predict(
            new Tensor<double>(new[] { 1, 1 }, new Vector<double>(new[] { p })))[0]);

        // The inverted comparator freezes the baseline in as "best" → resultMse == baselineMse.
        // A correct selection returns an iterate with materially lower error (or the baseline was
        // already essentially perfect, which a random init never is on this target).
        Assert.True(resultMse < (baselineMse * 0.8) || resultMse < 0.02,
            $"Optimizer did not return an improved iterate: baselineMse={baselineMse:F4}, resultMse={resultMse:F4} " +
            "— best-solution selection direction regressed (kept the pre-training baseline).");
    }
}
