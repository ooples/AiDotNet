using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Optimizers;

public class OptimizerVectorUpdateStateSafetyTests
{
    private delegate IGradientBasedOptimizer<double, Matrix<double>, Vector<double>> OptimizerFactory();

    [Fact]
    public void FactoriesCoverEveryConcreteGradientBasedOptimizer()
    {
        Type openBaseType = typeof(GradientBasedOptimizerBase<,,>);
        // The general-purpose optimizers, generic over <T, TInput, TOutput>, are what a Matrix/Vector factory can build. A
        // model's own wrapper fixed to its tensor inputs (StyleTTS 2's per-module AdamW, which keeps AdamW's vector update)
        // cannot be built here and is covered by its model's tests.
        Type[] discovered = openBaseType.Assembly.GetTypes()
            .Where(type => !type.IsAbstract && InheritsOpenGeneric(type, openBaseType)
                && (!type.IsGenericType || type.GetGenericTypeDefinition().GetGenericArguments().Length == 3))
            .Select(type => type.IsGenericType ? type.GetGenericTypeDefinition() : type)
            .OrderBy(type => type.FullName)
            .ToArray();
        Type[] covered = Factories()
            .Select(factory => factory.Create().GetType().GetGenericTypeDefinition())
            .Distinct()
            .OrderBy(type => type.FullName)
            .ToArray();

        Assert.Equal(discovered, covered);
    }

    [Fact]
    public void JoinedStep_LengthMismatchDoesNotMutateStateOrInputs()
    {
        foreach ((string name, OptimizerFactory create) in Factories())
        {
            var optimizer = create();
            var parameters = new Vector<double>(new[] { 1.0, -2.0, 3.0 });
            var shortGradient = new Vector<double>(new[] { 0.25, -0.5 });

            ArgumentException error = Assert.Throws<ArgumentException>(
                () => optimizer.StepJoined(parameters, shortGradient));
            Assert.Equal("gradient", error.ParamName);

            var gradient = new Vector<double>(new[] { 0.25, -0.5, 0.75 });
            if (NeedsMoreThanAGradient(name))
            {
                Assert.Throws<NotSupportedException>(() => optimizer.StepJoined(parameters, gradient));
                Assert.Equal(new[] { 1.0, -2.0, 3.0 }, parameters.ToArray());
                continue;
            }

            Vector<double> actual = optimizer.StepJoined(parameters, gradient);
            Vector<double> expected = create().StepJoined(
                new Vector<double>(new[] { 1.0, -2.0, 3.0 }),
                new Vector<double>(new[] { 0.25, -0.5, 0.75 }));

            Assert.NotSame(parameters, actual);
            Assert.Equal(new[] { 1.0, -2.0, 3.0 }, parameters.ToArray());
            Assert.Equal(new[] { 0.25, -0.5, 0.75 }, gradient.ToArray());
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(expected[i].Equals(actual[i]),
                    $"{name} retained partial state after rejecting a mismatched gradient at index {i}: " +
                    $"expected {expected[i]:R}, actual {actual[i]:R}.");
            }
        }
    }

    [Fact]
    public void JoinedStep_ParameterLengthChangeResetsVectorState()
    {
        foreach ((string name, OptimizerFactory create) in Factories())
        {
            if (NeedsMoreThanAGradient(name)) continue;
            var optimizer = create();
            optimizer.StepJoined(
                new Vector<double>(new[] { 1.0, -2.0, 3.0 }),
                new Vector<double>(new[] { 0.25, -0.5, 0.75 }));

            var parameters = new Vector<double>(new[] { 0.5, -0.25 });
            var gradient = new Vector<double>(new[] { 0.1, -0.2 });
            Vector<double> actual = optimizer.StepJoined(parameters, gradient);
            Vector<double> expected = create().StepJoined(
                new Vector<double>(new[] { 0.5, -0.25 }),
                new Vector<double>(new[] { 0.1, -0.2 }));

            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(expected[i].Equals(actual[i]),
                    $"{name} retained state from a differently sized parameter vector at index {i}: " +
                    $"expected {expected[i]:R}, actual {actual[i]:R}.");
            }
        }
    }

    /// <summary>
    /// A tolerance no change in fitness can reach ends a run after its second epoch at the latest, unless early stopping is
    /// off: then an optimizer takes the number of epochs it was given.
    /// </summary>
    [Fact]
    public void EarlyStoppingTurnedOff_TakesEveryEpoch_WhateverTheTolerance()
    {
        const int epochs = 4;
        var wrong = new List<string>();
        foreach ((string name, OptimizerFactory create) in Factories())
        {
            // ADMM still ends on its residuals, whatever the setting.
            if (name == "ADMM") continue;
            int withoutStopping = EpochsTaken(create, useEarlyStopping: false, epochs);
            if (withoutStopping != epochs) wrong.Add($"{name}: {withoutStopping} of {epochs} epochs without early stopping");

            // Gradient descent has no tolerance test.
            if (name == "GradientDescent") continue;
            int withStopping = EpochsTaken(create, useEarlyStopping: true, epochs);
            if (withStopping > 2) wrong.Add($"{name}: {withStopping} epochs although the tolerance was met");
        }

        Assert.True(wrong.Count == 0, string.Join(Environment.NewLine, wrong));
    }

    /// <summary>
    /// A second run of one optimizer starts over: rates adapted by the first run, moments, curvature and settings a
    /// method changes while it runs must not reach it.
    /// </summary>
    [Fact]
    public void SecondRunOfOneInstance_GivesWhatANewInstanceGives()
    {
        var wrong = new List<string>();
        foreach ((string name, var create) in EveryFactory())
        {
            var reused = create();
            string first, second, separate, another;
            try
            {
                var model = ModelFor(name);
                var parameters = (IParameterizable<double, Matrix<double>, Vector<double>>)model;
                Vector<double> start = parameters.GetParameters().Clone();
                first = RunOnce(reused, model);
                parameters.SetParameters(start);
                second = RunOnce(reused, model);

                separate = RunOnce(create(), ModelFor(name));
                another = RunOnce(create(), ModelFor(name));
            }
            catch (Exception ex)
            {
                // One failing optimizer must not hide the ones after it.
                wrong.Add($"{name}: {ex}");
                continue;
            }

            if (separate != another) wrong.Add($"{name}: two new instances with one seed differ: {separate} and {another}");
            else if (first != separate) wrong.Add($"{name}: the first run gives {first}, a new instance {separate}");
            else if (second != separate) wrong.Add($"{name}: the second run gives {second}, a new instance {separate}");
        }

        Assert.True(wrong.Count == 0, string.Join(Environment.NewLine, wrong));
    }

    [Fact]
    public void SecondRunTest_CoversEveryOptimizer()
    {
        // Their run start is not shared yet: neither takes its seed at the start of a run.
        Type[] missing = { typeof(NelderMeadOptimizer<,,>), typeof(TabuSearchOptimizer<,,>) };
        Type[] discovered = typeof(OptimizerBase<,,>).Assembly.GetTypes()
            .Where(type => !type.IsAbstract && type.IsGenericTypeDefinition && type.GetGenericArguments().Length == 3
                && InheritsOpenGeneric(type, typeof(OptimizerBase<,,>)))
            .Except(missing)
            .OrderBy(type => type.FullName)
            .ToArray();
        Type[] covered = EveryFactory()
            .Select(factory => factory.Create().GetType().GetGenericTypeDefinition())
            .Distinct()
            .OrderBy(type => type.FullName)
            .ToArray();

        Assert.Equal(discovered, covered);
    }

    /// <summary>
    /// A linear model of four inputs with an intercept. ADMM gets one without: it solves for exactly one coefficient per
    /// input column.
    /// </summary>
    private static IFullModel<double, Matrix<double>, Vector<double>> ModelFor(string optimizer) => optimizer == "ADMM"
        ? new VectorModel<double>(new Vector<double>(new[] { 0.01, 0.02, 0.03, 0.04 }))
        : new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4);

    private static string RunOnce(
        IOptimizer<double, Matrix<double>, Vector<double>> created, IFullModel<double, Matrix<double>, Vector<double>> model)
    {
        var optimizer = (OptimizerBase<double, Matrix<double>, Vector<double>>)created;
        var options = optimizer.GetOptions();
        options.Seed = 17;
        options.MaxIterations = 5;
        options.UseEarlyStopping = false;

        var x = new Matrix<double>(24, 4);
        var y = new Vector<double>(24);
        for (int row = 0; row < 24; row++)
        {
            for (int column = 0; column < 4; column++) x[row, column] = Math.Sin((row + 1.0) * (column + 1.3));
            y[row] = 0.7 * x[row, 0] - 0.3 * x[row, 1] + 0.2 * x[row, 3] + 0.05 * Math.Sin(5.0 * row);
        }

        // Set once: replacing the model may itself clear what the first run left behind.
        if (!ReferenceEquals(optimizer.Model, model)) optimizer.SetModel(model);
        var result = optimizer.Optimize(new OptimizationInputData<double, Matrix<double>, Vector<double>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
        });
        var solution = Assert.IsAssignableFrom<IParameterizable<double, Matrix<double>, Vector<double>>>(result.BestSolution);
        return $"[{string.Join(", ", solution.GetParameters().ToArray().Select(value => value.ToString("R")))}] "
            + $"score {result.BestFitnessScore:R} after {result.Iterations} iterations";
    }

    private static IEnumerable<(string Name, Func<IOptimizer<double, Matrix<double>, Vector<double>>> Create)> EveryFactory()
    {
        foreach ((string name, OptimizerFactory create) in Factories()) yield return (name, () => create());
        foreach (var search in SearchFactories()) yield return search;
    }

    private static (string Name, Func<IOptimizer<double, Matrix<double>, Vector<double>>> Create)[] SearchFactories() =>
    [
        ("AntColony", () => new AntColonyOptimizer<double, Matrix<double>, Vector<double>>(
            null, new AntColonyOptimizationOptions<double, Matrix<double>, Vector<double>> { AntCount = 6 })),
        ("DifferentialEvolution", () => new DifferentialEvolutionOptimizer<double, Matrix<double>, Vector<double>>(
            null, new DifferentialEvolutionOptions<double, Matrix<double>, Vector<double>> { PopulationSize = 6 })),
        ("GeneticAlgorithm", () => new GeneticAlgorithmOptimizer<double, Matrix<double>, Vector<double>>(
            new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4),
            new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>> { PopulationSize = 8, MaxGenerations = 5 })),
        ("ParticleSwarm", () => new ParticleSwarmOptimizer<double, Matrix<double>, Vector<double>>(
            null, new ParticleSwarmOptimizationOptions<double, Matrix<double>, Vector<double>>
            {
                SwarmSize = 6, UseAdaptiveInertia = true, UseAdaptiveWeights = true,
            })),
        ("SimulatedAnnealing", () => new SimulatedAnnealingOptimizer<double, Matrix<double>, Vector<double>>(
            null, new SimulatedAnnealingOptions<double, Matrix<double>, Vector<double>>())),
        ("Bayesian", () => new BayesianOptimizer<double, Matrix<double>, Vector<double>>(
            null, new BayesianOptimizerOptions<double, Matrix<double>, Vector<double>> { AcquisitionOptimizationSamples = 20 })),
        ("CMAES", () => new CMAESOptimizer<double, Matrix<double>, Vector<double>>(
            null, new CMAESOptimizerOptions<double, Matrix<double>, Vector<double>> { PopulationSize = 6, MaxGenerations = 5 })),
        ("Normal", () => new NormalOptimizer<double, Matrix<double>, Vector<double>>(
            null, new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>> { MinimumFeatures = 1, MaximumFeatures = 3 })),
        ("Powell", () => new PowellOptimizer<double, Matrix<double>, Vector<double>>(
            null, new PowellOptimizerOptions<double, Matrix<double>, Vector<double>>())),
    ];

    private static int EpochsTaken(OptimizerFactory create, bool useEarlyStopping, int epochs)
    {
        var optimizer = (OptimizerBase<double, Matrix<double>, Vector<double>>)create();
        var options = optimizer.GetOptions();
        options.MaxIterations = epochs;
        options.UseEarlyStopping = useEarlyStopping;
        options.EarlyStoppingPatience = 100;
        options.Tolerance = 1e12;

        var x = new Matrix<double>(12, 2);
        var y = new Vector<double>(12);
        for (int row = 0; row < 12; row++)
        {
            x[row, 0] = Math.Sin(row);
            x[row, 1] = Math.Cos(2.0 * row);
            y[row] = 0.7 * x[row, 0] - 0.3 * x[row, 1] + 0.05 * Math.Sin(5.0 * row);
        }

        int taken = 0;
        optimizer.SetModel(new VectorModel<double>(new Vector<double>(new[] { 0.1, -0.2 })));
        optimizer.SetEpochProgressCallback((_, _) =>
        {
            taken++;
            return true;
        });
        optimizer.Optimize(new OptimizationInputData<double, Matrix<double>, Vector<double>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
        });
        return taken;
    }

    /// <summary>
    /// Newton's method needs the curvature of the loss and Levenberg-Marquardt the Jacobian of the residuals. Handed only a
    /// gradient they refuse; they train through Optimize, which has the data.
    /// </summary>
    private static bool NeedsMoreThanAGradient(string name) => name is "NewtonMethod" or "LevenbergMarquardt";

    private static (string Name, OptimizerFactory Create)[] Factories() =>
    [
        ("Adam", () => new AdamOptimizer<double, Matrix<double>, Vector<double>>(
            null, new AdamOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01,
                UseAMSGrad = true
            })),
        ("AdamW", () => new AdamWOptimizer<double, Matrix<double>, Vector<double>>(
            null, new AdamWOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01,
                WeightDecay = 0.02,
                UseAMSGrad = true
            })),
        ("Adagrad", () => new AdagradOptimizer<double, Matrix<double>, Vector<double>>(
            null, new AdagradOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("Lion", () => new LionOptimizer<double, Matrix<double>, Vector<double>>(
            null, new LionOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01,
                WeightDecay = 0.02
            })),
        ("Nadam", () => new NadamOptimizer<double, Matrix<double>, Vector<double>>(
            null, new NadamOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("AdaMax", () => new AdaMaxOptimizer<double, Matrix<double>, Vector<double>>(
            null, new AdaMaxOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("AdaDelta", () => new AdaDeltaOptimizer<double, Matrix<double>, Vector<double>>(
            null, new AdaDeltaOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("Adafactor", () => new AdafactorOptimizer<double, Matrix<double>, Vector<double>>(
            null, new AdafactorOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("ScheduleFreeAdamW", () => new ScheduleFreeAdamWOptimizer<double, Matrix<double>, Vector<double>>(
            null, new ScheduleFreeAdamWOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("ScaledAdam", () => new ScaledAdamOptimizer<double, Matrix<double>, Vector<double>>(
            null, new ScaledAdamOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("DAdaptAdam", () => new DAdaptAdamOptimizer<double, Matrix<double>, Vector<double>>(
            null, new DAdaptAdamOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 1.0 })),
        ("RMSprop", () => new RootMeanSquarePropagationOptimizer<double, Matrix<double>, Vector<double>>(
            null, new RootMeanSquarePropagationOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01
            })),
        ("AMSGrad", () => new AMSGradOptimizer<double, Matrix<double>, Vector<double>>(
            null, new AMSGradOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("LAMB", () => new LAMBOptimizer<double, Matrix<double>, Vector<double>>(
            null, new LAMBOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01,
                WeightDecay = 0.02,
                WarmupEpochs = 0
            })),
        ("Adam8Bit", () => new Adam8BitOptimizer<double, Matrix<double>, Vector<double>>(
            null, new Adam8BitOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01,
                BlockSize = 2,
                QuantizationPercentile = 100,
                UseStochasticRounding = false
            })),
        ("Momentum", () => new MomentumOptimizer<double, Matrix<double>, Vector<double>>(
            null, new MomentumOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("Muon", () => new MuonOptimizer<double, Matrix<double>, Vector<double>>(
            null, new MuonOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        // The vector path of the exact write is AdamW's (the exact write needs a tape step's layer statistics).
        ("ExactWrite", () => new ExactWriteOptimizer<double, Matrix<double>, Vector<double>>(
            null, new ExactWriteOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("NAG", () => new NesterovAcceleratedGradientOptimizer<double, Matrix<double>, Vector<double>>(
            null, new NesterovAcceleratedGradientOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01
            })),
        ("FTRL", () => new FTRLOptimizer<double, Matrix<double>, Vector<double>>(
            null, new FTRLOptimizerOptions<double, Matrix<double>, Vector<double>>())),
        ("LARS", () => new LARSOptimizer<double, Matrix<double>, Vector<double>>(
            null, new LARSOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01,
                WarmupEpochs = 0
            })),
        ("LBFGS", () => new LBFGSOptimizer<double, Matrix<double>, Vector<double>>(
            null, new LBFGSOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("BFGS", () => new BFGSOptimizer<double, Matrix<double>, Vector<double>>(
            null, new BFGSOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("DFP", () => new DFPOptimizer<double, Matrix<double>, Vector<double>>(
            null, new DFPOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("TrustRegion", () => new TrustRegionOptimizer<double, Matrix<double>, Vector<double>>(
            null, new TrustRegionOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01
            })),
        ("GradientDescent", () => new GradientDescentOptimizer<double, Matrix<double>, Vector<double>>(
            null, new GradientDescentOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01
            })),
        ("SGD", () => new StochasticGradientDescentOptimizer<double, Matrix<double>, Vector<double>>(
            null, new StochasticGradientDescentOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01
            })),
        ("ADMM", () => new ADMMOptimizer<double, Matrix<double>, Vector<double>>(
            null, new ADMMOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 })),
        ("ConjugateGradient", () => new ConjugateGradientOptimizer<double, Matrix<double>, Vector<double>>(
            null, new ConjugateGradientOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01
            })),
        ("CoordinateDescent", () => new CoordinateDescentOptimizer<double, Matrix<double>, Vector<double>>(
            null, new CoordinateDescentOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01
            })),
        ("LevenbergMarquardt", () => new LevenbergMarquardtOptimizer<double, Matrix<double>, Vector<double>>(
            null, new LevenbergMarquardtOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01
            })),
        ("MiniBatchGradientDescent", () => new MiniBatchGradientDescentOptimizer<double, Matrix<double>, Vector<double>>(
            null, new MiniBatchGradientDescentOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01
            })),
        ("NewtonMethod", () => new NewtonMethodOptimizer<double, Matrix<double>, Vector<double>>(
            null, new NewtonMethodOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01
            })),
        ("ProximalGradientDescent", () => new ProximalGradientDescentOptimizer<double, Matrix<double>, Vector<double>>(
            null, new ProximalGradientDescentOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01
            })),
        ("RAdam", () => new RAdamOptimizer<double, Matrix<double>, Vector<double>>(
            null, new RAdamOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01
            })),
        ("ASGD", () => new ASGDOptimizer<double, Matrix<double>, Vector<double>>(
            null, new ASGDOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialLearningRate = 0.01
            })),
        ("Rprop", () => new RpropOptimizer<double, Matrix<double>, Vector<double>>(
            null, new RpropOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                InitialStepSize = 0.01
            }))
    ];

    private static bool InheritsOpenGeneric(Type type, Type openBaseType)
    {
        for (Type? current = type.BaseType; current is not null; current = current.BaseType)
        {
            if (current.IsGenericType && current.GetGenericTypeDefinition() == openBaseType)
            {
                return true;
            }
        }

        return false;
    }
}
