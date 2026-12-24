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
    /// off: then every optimizer takes the number of epochs it was given.
    /// </summary>
    [Fact]
    public void EarlyStoppingTurnedOff_TakesEveryEpoch_WhateverTheTolerance()
    {
        const int epochs = 4;
        var wrong = new List<string>();
        foreach ((string name, OptimizerFactory create) in Factories())
        {
            int withoutStopping = EpochsTaken(create, useEarlyStopping: false, epochs);
            if (withoutStopping != epochs) wrong.Add($"{name}: {withoutStopping} of {epochs} epochs without early stopping");

            // Gradient descent has no tolerance test, and ADMM judges its residuals instead of the fitness.
            if (name is "GradientDescent" or "ADMM") continue;
            int withStopping = EpochsTaken(create, useEarlyStopping: true, epochs);
            if (withStopping > 2) wrong.Add($"{name}: {withStopping} epochs although the tolerance was met");
        }

        Assert.True(wrong.Count == 0, string.Join(Environment.NewLine, wrong));
    }

    [Fact]
    public void AdmmResiduals_EndTheRunOnlyWithEarlyStopping()
    {
        IGradientBasedOptimizer<double, Matrix<double>, Vector<double>> Create() => new ADMMOptimizer<double, Matrix<double>, Vector<double>>(
            null, new ADMMOptimizerOptions<double, Matrix<double>, Vector<double>> { AbsoluteTolerance = 1e12 });

        Assert.Equal(1, EpochsTaken(Create, useEarlyStopping: true, epochs: 4));
        Assert.Equal(4, EpochsTaken(Create, useEarlyStopping: false, epochs: 4));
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
            var model = new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4);
            Vector<double> start = model.GetParameters();
            string first = RunOnce(reused, model);
            model.SetParameters(start);
            string second = RunOnce(reused, model);

            string separate = RunOnce(create(), new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));
            string another = RunOnce(create(), new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));

            if (separate != another) wrong.Add($"{name}: two new instances with one seed differ: {separate} and {another}");
            else if (first != separate) wrong.Add($"{name}: the first run gives {first}, a new instance {separate}");
            else if (second != separate) wrong.Add($"{name}: the second run gives {second}, a new instance {separate}");
        }

        Assert.True(wrong.Count == 0, string.Join(Environment.NewLine, wrong));
    }

    [Fact]
    public void SecondRunTest_CoversEveryOptimizer()
    {
        Type[] discovered = typeof(OptimizerBase<,,>).Assembly.GetTypes()
            .Where(type => !type.IsAbstract && type.IsGenericTypeDefinition && type.GetGenericArguments().Length == 3
                && InheritsOpenGeneric(type, typeof(OptimizerBase<,,>)))
            .OrderBy(type => type.FullName)
            .ToArray();
        Type[] covered = EveryFactory()
            .Select(factory => factory.Create().GetType().GetGenericTypeDefinition())
            .Distinct()
            .OrderBy(type => type.FullName)
            .ToArray();

        Assert.Equal(discovered, covered);
    }

    /// <summary>Several optimizers may use one options object, so a run must never write what it adapts into it.</summary>
    [Fact]
    public void Run_LeavesTheOptionsOfEveryOptimizerAlone()
    {
        var wrong = new List<string>();
        foreach ((string name, var create) in EveryFactory())
        {
            var optimizer = create();
            Configure(optimizer.GetOptions());
            string before = SettingsOf(optimizer.GetOptions());
            RunOnce(optimizer, new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));
            string after = SettingsOf(optimizer.GetOptions());
            if (before != after) wrong.Add($"{name}: {before} became {after}");
        }

        Assert.True(wrong.Count == 0, string.Join(Environment.NewLine, wrong));
    }

    public static IEnumerable<object[]> SelfAdaptingOptimizers() => SharedOptionFactories().Select(factory => new object[] { factory.Name });

    /// <summary>
    /// One options object serves two optimizers, one of them running in the middle of the other's run, and then a second
    /// run of the first. Each gives what an optimizer with options of its own gives.
    /// </summary>
    [Theory]
    [MemberData(nameof(SelfAdaptingOptimizers))]
    public void OverlappingRunsWithOneOptionsObject_GiveWhatSeparateOptionsGive(string name)
    {
        var createPair = SharedOptionFactories().Single(factory => factory.Name == name).Create;
        var start = new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4).GetParameters();
        string expected = RunOnce(createPair()(), new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));

        var create = createPair();
        var outer = create();
        var inner = create();
        Assert.Same(outer.GetOptions(), inner.GetOptions());
        Configure(outer.GetOptions());
        string settings = SettingsOf(outer.GetOptions());

        string? innerResult = null;
        string? settingsDuringTheRun = null;
        outer.SetEpochProgressCallback((iteration, _) =>
        {
            if (iteration != 2) return true;
            settingsDuringTheRun = SettingsOf(outer.GetOptions());
            innerResult = RunOnce(inner, new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));
            return true;
        });
        var model = new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4);
        string outerResult = RunOnce(outer, model);
        outer.SetEpochProgressCallback(null);
        model.SetParameters(start);
        string secondResult = RunOnce(outer, model);

        Assert.Equal(expected, innerResult);
        Assert.Equal(expected, outerResult);
        Assert.Equal(expected, secondResult);
        Assert.Equal(settings, settingsDuringTheRun);
        Assert.Equal(settings, SettingsOf(outer.GetOptions()));
    }

    /// <summary>A run that ends with an exception leaves the options alone, and nothing of it reaches the next run.</summary>
    [Theory]
    [MemberData(nameof(SelfAdaptingOptimizers))]
    public void FailedRun_LeavesTheOptionsAndTheNextRunAlone(string name)
    {
        var createPair = SharedOptionFactories().Single(factory => factory.Name == name).Create;
        string expected = RunOnce(createPair()(), new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));

        var create = createPair();
        var failing = create();
        Configure(failing.GetOptions());
        string settings = SettingsOf(failing.GetOptions());
        var model = new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4);
        var start = model.GetParameters();
        failing.SetEpochProgressCallback((iteration, _) =>
            iteration == 2 ? throw new InvalidOperationException("stopped by the test") : true);

        var failure = Assert.Throws<InvalidOperationException>(() => RunOnce(failing, model));

        Assert.Equal("stopped by the test", failure.Message);
        Assert.Equal(settings, SettingsOf(failing.GetOptions()));
        Assert.Equal(expected, RunOnce(create(), new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4)));
        failing.SetEpochProgressCallback(null);
        model.SetParameters(start);
        Assert.Equal(expected, RunOnce(failing, model));
    }

    // The optimizers that change one of their own settings while they run. Each call of Create makes one options object
    // and returns what builds optimizers on it.
    private static (string Name, Func<Func<OptimizerBase<double, Matrix<double>, Vector<double>>>> Create)[] SharedOptionFactories() =>
    [
        ("ADMM", () =>
        {
            var options = new ADMMOptimizerOptions<double, Matrix<double>, Vector<double>> { AdaptiveRhoFactor = 1.0 };
            return () => new ADMMOptimizer<double, Matrix<double>, Vector<double>>(null, options);
        }),
        ("AdaDelta", () =>
        {
            var options = new AdaDeltaOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 };
            return () => new AdaDeltaOptimizer<double, Matrix<double>, Vector<double>>(null, options);
        }),
        ("Normal", () =>
        {
            var options = new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                MinimumFeatures = 1, MaximumFeatures = 3,
            };
            return () => new NormalOptimizer<double, Matrix<double>, Vector<double>>(null, options);
        }),
        ("SimulatedAnnealing", () =>
        {
            var options = new SimulatedAnnealingOptions<double, Matrix<double>, Vector<double>>();
            return () => new SimulatedAnnealingOptimizer<double, Matrix<double>, Vector<double>>(null, options);
        }),
    ];

    /// <summary>Two runs at the same time on one options object give what runs one after the other give.</summary>
    [Theory]
    [MemberData(nameof(SelfAdaptingOptimizers))]
    [InlineData("AdamW")]
    public async Task ParallelRunsWithOneOptionsObject_GiveWhatRunsInSequenceGive(string name)
    {
        var createPair = name == "AdamW"
            ? SharedAdamW
            : SharedOptionFactories().Single(factory => factory.Name == name).Create;
        string expected = RunOnce(createPair()(), new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));

        var create = createPair();
        Configure(create().GetOptions());
        string settings = SettingsOf(create().GetOptions());
        // Both runs meet at the end of every epoch, so each epoch of one overlaps an epoch of the other.
        using var epochEnd = new System.Threading.Barrier(2);
        Task<string> Start() => Task.Factory.StartNew(() =>
        {
            var optimizer = create();
            optimizer.SetEpochProgressCallback((_, _) =>
            {
                if (!epochEnd.SignalAndWait(TimeSpan.FromSeconds(60)))
                    throw new TimeoutException("The other run did not reach the end of its epoch.");
                return true;
            });
            return RunOnce(optimizer, new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));
        }, System.Threading.CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);

        string[] results = await Task.WhenAll(Start(), Start());

        Assert.Equal(new[] { expected, expected }, results);
        Assert.Equal(settings, SettingsOf(create().GetOptions()));
    }

    /// <summary>
    /// Options whose learning rates refuse to be written go through a full run, also one that trains at another rate and
    /// scores with another calculator. The other options are not virtual; the next test covers their writes.
    /// </summary>
    [Fact]
    public void RunAtAnotherRate_NeverWritesTheRateIntoTheOptions()
    {
        const double rate = 0.03;
        string expected = RunOnce(
            new AdamWOptimizer<double, Matrix<double>, Vector<double>>(null, new WriteOnceAdamWOptions(rate)),
            new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));
        string plain = RunOnce(
            new AdamWOptimizer<double, Matrix<double>, Vector<double>>(null, new WriteOnceAdamWOptions(0.01)),
            new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));

        var options = new WriteOnceAdamWOptions(0.01);
        var calculator = options.FitnessCalculator;
        var optimizer = new AdamWOptimizer<double, Matrix<double>, Vector<double>>(null, options);
        var restoreRate = optimizer.UseConstantLearningRate(rate);
        var restoreScore = optimizer.UseFitnessCalculator(
            new AiDotNet.FitnessCalculators.MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>>());
        Assert.Same(calculator, options.FitnessCalculator);
        restoreScore();
        string changed = RunOnce(optimizer, new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));
        string neighbour = RunOnce(
            new AdamWOptimizer<double, Matrix<double>, Vector<double>>(null, options),
            new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));
        restoreRate();

        Assert.NotEqual(plain, expected);
        Assert.Equal(expected, changed);
        Assert.Equal(plain, neighbour);
        Assert.Equal(0.01, options.InitialLearningRate);
        Assert.Equal(0.01, optimizer.GetCurrentLearningRate());
        Assert.Equal(plain, RunOnce(optimizer, new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4)));
    }

    /// <summary>
    /// Every optimizer trains with the options of its run while a build has some, and has the given ones back afterwards.
    /// </summary>
    [Fact]
    public void OptionsOfARun_AreReadByEveryOptimizer_AndTheGivenOnesComeBackUnchanged()
    {
        foreach (var (name, create) in EveryFactory())
        {
            string expected = RunOnce(create(), new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));

            var optimizer = (OptimizerBase<double, Matrix<double>, Vector<double>>)create();
            var given = optimizer.GetOptions();
            Configure(given);
            given.MaxIterations = 2;
            string settings = SettingsOf(given);
            optimizer.UseRunOptions();
            Assert.NotSame(given, optimizer.GetOptions());
            Assert.Same(given.GetType(), optimizer.GetOptions().GetType());
            string result = RunOnce(optimizer, new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4));
            optimizer.EndRunOptions();

            Assert.True(expected == result, $"{name}: {result} instead of {expected}");
            Assert.True(settings == SettingsOf(given), $"{name}: {SettingsOf(given)} instead of {settings}");
            Assert.Same(given, optimizer.GetOptions());
        }
    }

    /// <summary>A schedule installed for a run leaves the options alone, and the next run has the one of the options.</summary>
    [Fact]
    public void ScheduleOfARun_StaysReadableAfterIt_AndIsGoneInTheNext()
    {
        var own = new AiDotNet.LearningRateSchedulers.ConstantLRScheduler(0.02);
        var options = new AdamWOptimizerOptions<double, Matrix<double>, Vector<double>> { LearningRateScheduler = own };
        var optimizer = new AdamWOptimizer<double, Matrix<double>, Vector<double>>(null, options);
        var schedule = new AiDotNet.LearningRateSchedulers.ConstantLRScheduler(0.005);

        optimizer.SetLearningRateScheduler(schedule);
        Assert.Same(own, options.LearningRateScheduler);
        optimizer.EndRunOptions();
        Assert.Same(options, optimizer.GetOptions());
        Assert.Same(schedule, optimizer.LearningRateScheduler);
        Assert.Equal(0.005, optimizer.GetCurrentLearningRate());

        optimizer.Reset();
        Assert.Same(own, optimizer.LearningRateScheduler);
        Assert.Equal(0.02, optimizer.GetCurrentLearningRate());
    }

    /// <summary>
    /// No optimizer method calls a setter of its options. Read from the compiled methods, because most options are not
    /// virtual, so no options object could notice the write. Loading a file may, because it changes the configuration
    /// itself, and installing a schedule may, because it writes the options of the run.
    /// </summary>
    [Fact]
    public void NoOptimizerMethod_WritesTheOptions()
    {
        string[] configures =
        [
            "SetLearningRateScheduler", "ApplyLearningRateScheduler", "CommitExtensionPayload", "StageDeserialize",
        ];
        const System.Reflection.BindingFlags declared = System.Reflection.BindingFlags.Instance
            | System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public
            | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly;
        var writes = new List<string>();
        int scanned = 0;
        foreach (Type type in typeof(OptimizerBase<,,>).Assembly.GetTypes().Where(IsInAnOptimizer))
        {
            foreach (var method in type.GetMethods(declared))
            {
                if (method.GetMethodBody() is not { } body || body.GetILAsByteArray() is not { } code) continue;
                scanned++;
                var calls = CallsIn(code)
                    .Select(token => method.Module.ResolveMethod(
                        token, type.GetGenericArguments(), method.IsGenericMethod ? method.GetGenericArguments() : null))
                    .Where(called => called?.DeclaringType is { } owner && IsOptions(owner))
                    .ToArray();
                // A method that makes its own options object fills that one.
                if (calls.Any(called => called is System.Reflection.ConstructorInfo)) continue;
                // The body of a lambda is named after the method that holds it: <Method>b__0.
                string name = method.Name.StartsWith("<", StringComparison.Ordinal)
                    ? method.Name.Substring(1, method.Name.IndexOf('>') - 1)
                    : method.Name;
                if (configures.Contains(name)) continue;
                writes.AddRange(calls.OfType<System.Reflection.MethodInfo>()
                    .Where(called => called.Name.StartsWith("set_", StringComparison.Ordinal))
                    .Select(called => $"{type.Name}.{method.Name} calls {called.Name}"));
            }
        }

        Assert.True(scanned > 500, $"only {scanned} methods were read");
        Assert.True(writes.Count == 0, string.Join(Environment.NewLine, writes));
    }

    private static bool IsInAnOptimizer(Type type)
    {
        while (type.DeclaringType is { } outer) type = outer;
        return type.IsGenericTypeDefinition && type.GetGenericArguments().Length == 3
            && (type == typeof(OptimizerBase<,,>) || InheritsOpenGeneric(type, typeof(OptimizerBase<,,>)));
    }

    private static bool IsOptions(Type? type)
    {
        for (; type is not null; type = type.BaseType)
        {
            if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(OptimizationAlgorithmOptions<,,>)) return true;
        }

        return false;
    }

    private static readonly Dictionary<int, System.Reflection.Emit.OpCode> Instructions = typeof(System.Reflection.Emit.OpCodes)
        .GetFields(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Static)
        .Select(field => field.GetValue(null)).OfType<System.Reflection.Emit.OpCode>()
        .ToDictionary(code => code.Value & 0xFFFF);

    // The tokens of the methods and constructors that compiled code calls.
    private static IEnumerable<int> CallsIn(byte[] code)
    {
        for (int at = 0; at < code.Length;)
        {
            int value = code[at++];
            if (value == 0xFE) value = 0xFE00 | code[at++];
            var instruction = Instructions[value];
            switch (instruction.OperandType)
            {
                case System.Reflection.Emit.OperandType.InlineNone:
                    break;
                case System.Reflection.Emit.OperandType.ShortInlineBrTarget:
                case System.Reflection.Emit.OperandType.ShortInlineI:
                case System.Reflection.Emit.OperandType.ShortInlineVar:
                    at += 1;
                    break;
                case System.Reflection.Emit.OperandType.InlineVar:
                    at += 2;
                    break;
                case System.Reflection.Emit.OperandType.InlineI8:
                case System.Reflection.Emit.OperandType.InlineR:
                    at += 8;
                    break;
                case System.Reflection.Emit.OperandType.InlineSwitch:
                    at += 4 + (4 * BitConverter.ToInt32(code, at));
                    break;
                case System.Reflection.Emit.OperandType.InlineMethod:
                    yield return BitConverter.ToInt32(code, at);
                    at += 4;
                    break;
                default:
                    at += 4;
                    break;
            }
        }
    }

    private static Func<OptimizerBase<double, Matrix<double>, Vector<double>>> SharedAdamW()
    {
        var options = new AdamWOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.01 };
        return () => new AdamWOptimizer<double, Matrix<double>, Vector<double>>(null, options);
    }

    private sealed class WriteOnceAdamWOptions : AdamWOptimizerOptions<double, Matrix<double>, Vector<double>>
    {
        private readonly double _rate;

        public WriteOnceAdamWOptions(double rate) => _rate = rate;

        public override double InitialLearningRate
        {
            get => _rate;
            set => throw new InvalidOperationException("The options were written.");
        }

        public override double MinLearningRate
        {
            get => 1e-6;
            set => throw new InvalidOperationException("The options were written.");
        }

        public override double MaxLearningRate
        {
            get => 1.0;
            set => throw new InvalidOperationException("The options were written.");
        }
    }

    private static void Configure(OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>> options)
    {
        options.Seed = 17;
        options.MaxIterations = 5;
        options.UseEarlyStopping = false;
    }

    private static string SettingsOf(OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>> options) =>
        string.Join("; ", options.GetType().GetProperties()
            .Where(property => property.CanRead && property.GetIndexParameters().Length == 0
                && (property.PropertyType.IsValueType || property.PropertyType == typeof(string)))
            .OrderBy(property => property.Name, StringComparer.Ordinal)
            .Select(property =>
            {
                object? value = property.GetValue(options);
                return $"{property.Name}={(value is double number ? number.ToString("R") : value)}";
            }));

    private static string RunOnce(
        IOptimizer<double, Matrix<double>, Vector<double>> created, IFullModel<double, Matrix<double>, Vector<double>> model)
    {
        var optimizer = (OptimizerBase<double, Matrix<double>, Vector<double>>)created;
        Configure(optimizer.GetOptions());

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
        ("NelderMead", () => new NelderMeadOptimizer<double, Matrix<double>, Vector<double>>(
            null, new NelderMeadOptimizerOptions<double, Matrix<double>, Vector<double>>())),
        ("TabuSearch", () => new TabuSearchOptimizer<double, Matrix<double>, Vector<double>>(
            new AiDotNet.Tests.IntegrationTests.MetaLearning.LinearVectorModel(4),
            new TabuSearchOptions<double, Matrix<double>, Vector<double>>())),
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
