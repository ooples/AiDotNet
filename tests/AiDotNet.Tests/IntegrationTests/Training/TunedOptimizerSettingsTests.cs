using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Data.Loaders;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// Every value a hyperparameter search reports is one the optimizer trained with. Names and values that the optimizer
/// cannot take used to be skipped without a message, weight decay among them, and the search still named a best one.
/// </summary>
public class TunedOptimizerSettingsTests
{
    // Every setting a search can name for optimizers in general: two spellings, a value that is no optimizer's default,
    // and the options it can stand for, in order.
    private static readonly (string Name, string Short, object Value, string[] Options)[] Settings =
    {
        ("learning_rate", "lr", 0.0123, new[] { "InitialLearningRate" }),
        ("max_iterations", "epochs", 3, new[] { "MaxIterations" }),
        ("tolerance", "tol", 1.7e-5, new[] { "Tolerance" }),
        ("early_stopping_patience", "patience", 4, new[] { "EarlyStoppingPatience" }),
        ("beta1", "b1", 0.83, new[] { "Beta1" }),
        ("beta2", "b2", 0.957, new[] { "Beta2" }),
        ("epsilon", "eps", 1.3e-7, new[] { "Epsilon" }),
        ("momentum", "momentum", 0.71, new[] { "Momentum", "InitialMomentum" }),
        ("learning_rate_decay", "decay", 0.93, new[] { "LearningRateDecay" }),
        ("min_learning_rate", "min_lr", 1.1e-5, new[] { "MinLearningRate" }),
        ("max_learning_rate", "max_lr", 0.51, new[] { "MaxLearningRate" }),
        ("batch_size", "batch", 7, new[] { "BatchSize" }),
        ("max_gradient_norm", "clip_norm", 2.3, new[] { "MaxGradientNorm" }),
        ("max_gradient_value", "clip_value", 1.9, new[] { "MaxGradientValue" }),
    };

    private const double Strength = 0.0037;

    public static IEnumerable<object[]> EveryOptimizer() => typeof(OptimizerBase<,,>).Assembly.GetTypes()
        .Where(type => !type.IsAbstract && type.IsGenericTypeDefinition && type.GetGenericArguments().Length == 3 && IsOptimizer(type))
        .OrderBy(type => type.Name, StringComparer.Ordinal)
        .Select(type => new object[] { type.Name.Split('`')[0], type });

    private static bool IsOptimizer(Type type)
    {
        for (Type? current = type.BaseType; current is not null; current = current.BaseType)
        {
            if (current.IsGenericType && current.GetGenericTypeDefinition() == typeof(OptimizerBase<,,>)) return true;
        }

        return false;
    }

    private static OptimizerBase<double, Matrix<double>, Vector<double>> Create(string name, Type definition, LinearVectorModel model)
    {
        foreach (var constructor in definition.MakeGenericType(typeof(double), typeof(Matrix<double>), typeof(Vector<double>)).GetConstructors())
        {
            var parameters = constructor.GetParameters();
            if (parameters.Length == 0 || !parameters[0].ParameterType.IsInstanceOfType(model)
                || !parameters.Skip(1).All(parameter => parameter.HasDefaultValue))
            {
                continue;
            }

            var arguments = parameters.Select((parameter, i) => i == 0 ? model : parameter.DefaultValue).ToArray();
            return Assert.IsAssignableFrom<OptimizerBase<double, Matrix<double>, Vector<double>>>(constructor.Invoke(arguments));
        }

        throw new InvalidOperationException(
            $"{name} has no public constructor that takes a model and defaults for the rest, so no test covers its tuned settings.");
    }

    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var x = new Matrix<double>(40, 3);
        var y = new Vector<double>(40);
        for (int row = 0; row < 40; row++)
        {
            for (int column = 0; column < 3; column++) x[row, column] = Math.Sin((row + 1) * (column + 1) * 0.7);
            y[row] = 0.5 + x[row, 0] - (0.6 * x[row, 1]) + (0.3 * x[row, 2]);
        }

        return (x, y);
    }

    private static readonly LinearVectorModel Start = new(3);

    /// <summary>Counts the trials that a build runs.</summary>
    private sealed class CountingSearch : GridSearchOptimizer<double, Matrix<double>, Vector<double>>
    {
        public CountingSearch() : base(maximize: false)
        {
        }

        public int Trials { get; private set; }

        public override HyperparameterOptimizationResult<double> Optimize(
            Func<Dictionary<string, object>, double> objectiveFunction, HyperparameterSearchSpace searchSpace, int nTrials)
            => base.Optimize(
                values =>
                {
                    Trials++;
                    return objectiveFunction(values);
                },
                searchSpace,
                nTrials);
    }

    /// <summary>Builds with a search of one trial and returns the optimizer of the final training.</summary>
    private static async Task<OptimizerBase<double, Matrix<double>, Vector<double>>> TrainAsync(
        LinearVectorModel model,
        IOptimizer<double, Matrix<double>, Vector<double>> optimizer,
        HyperparameterSearchSpace space,
        CountingSearch? search = null,
        IRegularization<double, Matrix<double>, Vector<double>>? penalty = null)
    {
        var (x, y) = Data();
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureHyperparameterOptimizer(search ?? new CountingSearch(), space, nTrials: 1)
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y));
        if (penalty is not null) builder.ConfigureRegularization(penalty);
        var result = await builder.BuildAsync();

        // A search that fails as a whole is only reported as a warning.
        var best = result.HyperparameterOptimizationResult?.BestTrial
            ?? throw new InvalidOperationException("The search has no best trial.");
        foreach (string name in space.Parameters.Keys) Assert.Contains(name, best.Parameters.Keys);
        return Assert.IsAssignableFrom<OptimizerBase<double, Matrix<double>, Vector<double>>>(
            ((IConfiguredView<double, Matrix<double>, Vector<double>>)builder).ConfiguredOptimizer);
    }

    private static HyperparameterSearchSpace Space(IEnumerable<(string Name, object Value)> values)
    {
        var space = new HyperparameterSearchSpace();
        foreach (var (name, value) in values) space.AddCategorical(name, value);
        return space;
    }

    private static PropertyInfo? Option(object options, params string[] names)
        => names.Select(name => options.GetType().GetProperty(name)).FirstOrDefault(property => property?.CanWrite == true);

    /// <summary>The option a name stands for. RMSProp's own Decay is what its paper calls decay.</summary>
    private static PropertyInfo? Expected(Type optimizer, object options, string name, string[] candidates)
    {
        if (name == "decay") return Option(options, "Decay", "LearningRateDecay");
        return Option(options, candidates.Contains("MaxIterations") ? new[] { RunLength(optimizer) } : candidates);
    }

    /// <summary>The limit that the optimizer's loop reads. The options of these two have both.</summary>
    private static string RunLength(Type optimizer)
        => optimizer == typeof(GeneticAlgorithmOptimizer<,,>) || optimizer == typeof(CMAESOptimizer<,,>) ? "MaxGenerations" : "MaxIterations";

    /// <summary>An iteration of an evolutionary method is a generation, so either name sets the limit it reads.</summary>
    [Theory(Timeout = 300000)]
    [MemberData(nameof(EveryOptimizer))]
    public async Task EitherNameOfTheRunLength_SetsTheOneTheOptimizerReads(string name, Type definition)
    {
        foreach (string tuned in new[] { "max_iterations", "max_generations" })
        {
            var model = new LinearVectorModel(3);
            var optimizer = Create(name, definition, model);
            var space = Space(new[] { (tuned, (object)3) });
            if (tuned == "max_generations" && Option(optimizer.GetOptions(), "MaxGenerations") is null)
            {
                await AssertRefusedAsync(model, optimizer, space, null, tuned);
                continue;
            }

            var used = (await TrainAsync(model, optimizer, space)).GetOptions();
            Assert.True(Equals(3, Option(used, RunLength(definition))?.GetValue(used)),
                $"{name}: '{tuned}' did not set {RunLength(definition)}.");
        }
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(EveryOptimizer))]
    public async Task EveryTunedValue_IsWhatTheOptimizerTrainsWith(string name, Type definition)
    {
        foreach (bool shortNames in new[] { false, true })
        {
            var model = new LinearVectorModel(3);
            var optimizer = Create(name, definition, model);
            var options = optimizer.GetOptions();
            var tuned = Settings
                .Select(setting => (Name: shortNames ? setting.Short : setting.Name, setting.Value, setting.Options))
                .Where(setting => Expected(definition, options, setting.Name, setting.Options) is not null)
                .ToArray();

            var trained = await TrainAsync(model, optimizer, Space(tuned.Select(setting => (setting.Name, setting.Value))));

            Assert.IsType(optimizer.GetType(), trained);
            var used = trained.GetOptions();
            foreach (var setting in tuned)
            {
                var option = Expected(definition, used, setting.Name, setting.Options);
                Assert.True(Equals(setting.Value, option?.GetValue(used)),
                    $"{name}: '{setting.Name}' was tuned to {setting.Value}, and {option?.Name} is {option?.GetValue(used)}.");
            }
        }
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(EveryOptimizer))]
    public async Task ATunedPenalty_IsWhatTheOptimizerTrainsWith(string name, Type definition)
    {
        foreach (string tuned in new[] { "weight_decay", "l2_regularization", "regularization" })
        {
            var model = new LinearVectorModel(3);
            var optimizer = Create(name, definition, model);
            var space = Space(new[] { (tuned, (object)Strength), ("max_iterations", 2) });
            bool ownDecay = tuned == "weight_decay" && Option(optimizer.GetOptions(), "WeightDecay") is not null;
            if (!ownDecay && optimizer is not GradientBasedOptimizerBase<double, Matrix<double>, Vector<double>>)
            {
                await AssertRefusedAsync(model, optimizer, space, null, tuned);
                continue;
            }

            var before = (optimizer as GradientBasedOptimizerBase<double, Matrix<double>, Vector<double>>)?.ActiveRegularization;
            var trained = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Matrix<double>, Vector<double>>>(
                await TrainAsync(model, optimizer, space));
            if (ownDecay)
            {
                var used = trained.GetOptions();
                Assert.True(Equals(Strength, Option(used, "WeightDecay")?.GetValue(used)), $"{name}: the tuned weight decay did not arrive.");
                continue;
            }

            Assert.True(trained.ActiveRegularization.GetOptions().Strength.Equals(Strength),
                $"{name}: '{tuned}' was tuned to {Strength}, and the penalty is {trained.ActiveRegularization.GetOptions().Strength}.");
            if (tuned == "regularization") Assert.IsType(Assert.IsAssignableFrom<object>(before).GetType(), trained.ActiveRegularization);
            else Assert.IsType<L2Regularization<double, Matrix<double>, Vector<double>>>(trained.ActiveRegularization);
        }
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(EveryOptimizer))]
    public async Task ASettingTheOptimizerDoesNotHave_IsRefusedBeforeTheFirstTrial(string name, Type definition)
    {
        var model = new LinearVectorModel(3);
        var optimizer = Create(name, definition, model);
        var options = optimizer.GetOptions();
        var missing = Settings.Where(setting => Option(options, setting.Options) is null)
            .Select(setting => (setting.Name, setting.Value)).Append(("hidden_units", (object)32)).ToArray();

        await AssertRefusedAsync(
            model, optimizer, Space(missing.Append(("max_iterations", (object)2))), null, missing.Select(setting => setting.Name).ToArray());
    }

    private static async Task AssertRefusedAsync(
        LinearVectorModel model,
        IOptimizer<double, Matrix<double>, Vector<double>> optimizer,
        HyperparameterSearchSpace space,
        IRegularization<double, Matrix<double>, Vector<double>>? penalty,
        params string[] names)
    {
        var search = new CountingSearch();
        var error = await Assert.ThrowsAsync<NotSupportedException>(() => TrainAsync(model, optimizer, space, search, penalty));
        Assert.All(names, name => Assert.Contains($"'{name}'", error.Message));
        Assert.Equal(0, search.Trials);
        Assert.Equal(Start.GetParameters().ToArray(), model.GetParameters().ToArray());
    }

    private static AdamWOptimizer<double, Matrix<double>, Vector<double>> AdamW(LinearVectorModel model) => new(
        model, new AdamWOptimizerOptions<double, Matrix<double>, Vector<double>> { MaxIterations = 2, Seed = 5 });

    [Theory(Timeout = 120000)]
    [InlineData("learning_rate", "fast")]
    [InlineData("batch_size", 16.5)]
    [InlineData("regularization", "strong")]
    // The options accept only values between 0 and 1.
    [InlineData("line_search_contraction_factor", 1.5)]
    // The options limit this one to 1 without an error.
    [InlineData("sign_flip_probability", 1.5)]
    public async Task AValueTheSettingCannotHold_IsRefusedBeforeTheFirstTrial(string name, object value)
    {
        var model = new LinearVectorModel(3);
        await AssertRefusedAsync(model, AdamW(model), Space(new[] { (name, value) }), null, name);
    }

    [Fact(Timeout = 120000)]
    public async Task AContinuousRangeForAWholeNumber_IsRefused()
    {
        var model = new LinearVectorModel(3);
        var space = new HyperparameterSearchSpace();
        space.AddContinuous("batch_size", 8, 32);
        await AssertRefusedAsync(model, AdamW(model), space, null, "batch_size");
    }

    [Fact(Timeout = 120000)]
    public async Task TwoNamesForOneSetting_AreRefused()
    {
        var model = new LinearVectorModel(3);
        await AssertRefusedAsync(
            model, AdamW(model), Space(new[] { ("learning_rate", (object)0.01), ("lr", 0.02) }), null, "learning_rate", "lr");
    }

    [Fact(Timeout = 120000)]
    public async Task AnL2StrengthForAConfiguredL1Penalty_IsRefused()
    {
        var model = new LinearVectorModel(3);
        await AssertRefusedAsync(model, AdamW(model), Space(new[] { ("l2_regularization", (object)0.1) }),
            new L1Regularization<double, Matrix<double>, Vector<double>>(), "l2_regularization");
    }

    /// <summary>The builder's own penalty used to come back into every copy of the optimizer, over the tuned one.</summary>
    [Fact(Timeout = 120000)]
    public async Task ATunedStrength_ReplacesTheBuildersAndKeepsItsKind()
    {
        var model = new LinearVectorModel(3);
        var configured = new L1Regularization<double, Matrix<double>, Vector<double>>(new RegularizationOptions
        {
            Type = AiDotNet.Enums.RegularizationType.L1, Strength = 0.2, L1Ratio = 1.0,
        });
        var trained = Assert.IsType<AdamWOptimizer<double, Matrix<double>, Vector<double>>>(await TrainAsync(
            model, AdamW(model), Space(new[] { ("regularization", (object)Strength) }), penalty: configured));

        Assert.IsType<L1Regularization<double, Matrix<double>, Vector<double>>>(trained.ActiveRegularization);
        Assert.Equal(Strength, trained.ActiveRegularization.GetOptions().Strength);
        Assert.Equal(0.2, configured.GetOptions().Strength);
    }
}
