using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SurvivalAnalysis;

/// <summary>
/// The settings of the survival models: where the events are read from, and that the settings are checked, used, copied
/// and saved.
/// </summary>
public class SurvivalOptionsTests
{
    private static readonly double[] Ages = { 45, 52, 38, 61, 47, 55, 41, 58, 49, 63 };
    private static readonly double[] Arms = { 1, 0, 1, 0, 0, 1, 1, 0, 1, 0 };
    private static readonly double[] Statuses = { 1, 0, 1, 1, 1, 0, 1, 0, 1, 1 };

    private static Vector<double> Times() => new(new double[] { 5, 12, 3, 18, 9, 21, 7, 15, 11, 14 });

    private static Vector<int> Events() => new(Statuses.Select(s => (int)s).ToArray());

    private static Matrix<double> Columns(params double[][] columns)
    {
        var x = new Matrix<double>(Ages.Length, columns.Length);
        for (int i = 0; i < Ages.Length; i++)
            for (int j = 0; j < columns.Length; j++)
                x[i, j] = columns[j][i];
        return x;
    }

    private static Matrix<double> Covariates() => Columns(Ages, Arms);

    public static TheoryData<string> Models() => new()
    {
        "Cox", "KaplanMeier", "NelsonAalen", "LogNormal", "Weibull", "Forest"
    };

    private static SurvivalModelBase<double> Create(string model) => model switch
    {
        "Cox" => new CoxProportionalHazards<double>(new CoxProportionalHazardsOptions
        {
            L2Penalty = 0.1,
            PredictionType = SurvivalPredictionType.Risk
        }),
        "KaplanMeier" => new KaplanMeierEstimator<double>(new KaplanMeierEstimatorOptions
        {
            PredictionType = SurvivalPredictionType.SurvivalProbability,
            PredictionTime = 14.0
        }),
        "NelsonAalen" => new NelsonAalenEstimator<double>(new NelsonAalenEstimatorOptions()),
        "LogNormal" => new LogNormalAFT<double>(new LogNormalAFTOptions()),
        "Weibull" => new WeibullAFT<double>(new WeibullAFTOptions()),
        "Forest" => new RandomSurvivalForest<double>(
            new RandomSurvivalForestOptions { NumTrees = 5, MinSamplesLeaf = 2, Seed = 3 }),
        _ => throw new ArgumentOutOfRangeException(nameof(model), model, null)
    };

    private static double[] Expected(string model, Vector<int> events)
    {
        var reference = Create(model);
        reference.FitSurvival(Covariates(), Times(), events);
        return reference.Predict(Covariates()).ToArray();
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void EventColumn_reads_the_events_from_any_column(string name)
    {
        var expected = Expected(name, Events());

        var first = Create(name);
        first.Train(Columns(Statuses, Ages, Arms), Times());
        Assert.Equal(expected, first.Predict(Covariates()).ToArray());

        var last = Create(name);
        last.EventColumn = 2;
        last.Train(Columns(Ages, Arms, Statuses), Times());
        Assert.Equal(expected, last.Predict(Covariates()).ToArray());

        // Prediction drops the column that was trained with, whatever the setting says now.
        last.EventColumn = 0;
        Assert.Equal(expected, last.Predict(Columns(Ages, Arms, Statuses)).ToArray());
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void A_null_event_column_means_every_event_happened(string name)
    {
        var model = Create(name);
        model.EventColumn = null;
        model.Train(Covariates(), Times());

        var everyone = new Vector<int>(Enumerable.Repeat(1, Ages.Length).ToArray());
        Assert.Equal(Expected(name, everyone), model.Predict(Covariates()).ToArray());
    }

    [Fact]
    public void A_null_event_column_leaves_no_column_to_drop()
    {
        var model = Create("Cox");
        model.EventColumn = null;
        model.Train(Covariates(), Times());

        var error = Assert.Throws<ArgumentException>(() => model.Predict(Columns(Statuses, Ages, Arms)));
        Assert.Contains("EventColumn = null", error.Message);
    }

    [Fact]
    public void The_event_column_can_be_named()
    {
        var model = new CoxProportionalHazards<double>(
            new CoxProportionalHazardsOptions
            {
                L2Penalty = 0.1, EventColumnName = "status", PredictionType = SurvivalPredictionType.Risk
            })
        {
            FeatureNames = new[] { "age", "status", "arm" }
        };
        model.Train(Columns(Ages, Statuses, Arms), Times());

        Assert.Equal(Expected("Cox", Events()), model.Predict(Covariates()).ToArray());
        Assert.Equal(new[] { "age", "arm" }, model.GetFeatureImportance().Keys.ToArray());
    }

    [Fact]
    public void A_missing_or_repeated_name_is_refused_with_the_names()
    {
        var model = new KaplanMeierEstimator<double> { EventColumnName = "status" };
        var x = Columns(Ages, Statuses, Arms);

        Assert.Contains("FeatureNames", Assert.Throws<ArgumentException>(() => model.Train(x, Times())).Message);

        model.FeatureNames = new[] { "age", "Status", "arm" };
        Assert.Contains("age, Status, arm", Assert.Throws<ArgumentException>(() => model.Train(x, Times())).Message);

        model.FeatureNames = new[] { "status", "status", "arm" };
        Assert.Contains("2 columns", Assert.Throws<ArgumentException>(() => model.Train(x, Times())).Message);
        Assert.False(model.IsTrained);
    }

    [Fact]
    public void Number_and_name_must_mean_the_same_column()
    {
        var x = Columns(Ages, Statuses, Arms);
        KaplanMeierEstimator<double> Named() => new()
        {
            FeatureNames = new[] { "age", "status", "arm" },
            EventColumnName = "status"
        };

        Named().Train(x, Times());

        var same = Named();
        same.EventColumn = 1;
        same.Train(x, Times());

        foreach (int? other in new int?[] { 0, 2, null })
        {
            var model = Named();
            model.EventColumn = other;
            var error = Assert.Throws<ArgumentException>(() => model.Train(x, Times()));
            Assert.Contains("EventColumnName", error.Message);
            Assert.Contains("EventColumn", error.Message);
        }
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void A_column_without_events_is_refused_and_names_the_setting(string name)
    {
        var model = Create(name);
        model.EventColumn = 1;
        var error = Assert.Throws<ArgumentException>(() => model.Train(Columns(Statuses, Ages, Arms), Times()));

        Assert.Contains("EventColumn = 1", error.Message);
        Assert.Contains("45", error.Message);
        Assert.Contains("row 0", error.Message);
        Assert.False(model.IsTrained);

        model.EventColumn = 3;
        Assert.Contains("EventColumn = 3",
            Assert.Throws<ArgumentException>(() => model.Train(Columns(Statuses, Ages, Arms), Times())).Message);
        model.EventColumn = -1;
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Train(Columns(Statuses, Ages, Arms), Times()));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void Settings_survive_copying_and_saving(string name)
    {
        var x = Columns(Ages, Statuses, Arms);
        var model = Create(name);
        model.FeatureNames = new[] { "age", "status", "arm" };
        model.EventColumnName = "status";
        model.Train(x, Times());
        var expected = model.Predict(x).ToArray();

        var copy = Assert.IsAssignableFrom<SurvivalModelBase<double>>(model.DeepCopy());
        var loaded = Create(name);
        using (ModelPersistenceGuard.InternalOperation())
        {
            loaded.Deserialize(model.Serialize());
        }

        foreach (var restored in new[] { copy, loaded })
        {
            Assert.Equal("status", restored.EventColumnName);
            Assert.Equal(expected, restored.Predict(x).ToArray());

            // The unset column number must not come back as a 0 that contradicts the name.
            restored.FeatureNames = new[] { "age", "status", "arm" };
            restored.Train(x, Times());
        }

        // An explicit 0 stays explicit.
        model.EventColumn = 0;
        var contradicting = Assert.IsAssignableFrom<SurvivalModelBase<double>>(model.DeepCopy());
        contradicting.FeatureNames = new[] { "age", "status", "arm" };
        Assert.Throws<ArgumentException>(() => contradicting.Train(x, Times()));
    }

    [Fact]
    public void An_unset_event_column_stays_out_of_json()
    {
        string unset = JsonConvert.SerializeObject(new WeibullAFTOptions { EventColumnName = "status" });
        Assert.DoesNotContain("\"EventColumn\"", unset);
        var read = JsonConvert.DeserializeObject<WeibullAFTOptions>(unset);
        Assert.NotNull(read);
        Assert.False(read?.EventColumnSpecified);
        Assert.Equal(0, read?.EventColumn);

        foreach (int? value in new int?[] { null, 0, 2 })
        {
            string json = JsonConvert.SerializeObject(new WeibullAFTOptions { EventColumn = value });
            var restored = JsonConvert.DeserializeObject<WeibullAFTOptions>(json);
            Assert.True(restored?.EventColumnSpecified);
            Assert.Equal(value, restored?.EventColumn);
        }
    }

    [Fact]
    public void Invalid_settings_are_refused_by_the_constructor()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new CoxProportionalHazards<double>(new CoxProportionalHazardsOptions { MaxIterations = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new CoxProportionalHazards<double>(new CoxProportionalHazardsOptions { L2Penalty = -1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new CoxProportionalHazards<double>(new CoxProportionalHazardsOptions { Ties = (CoxTieMethod)99 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new LogNormalAFT<double>(new LogNormalAFTOptions { Tolerance = double.NaN }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new WeibullAFT<double>(new WeibullAFTOptions { MaxIterations = -5 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new RandomSurvivalForest<double>(new RandomSurvivalForestOptions { MaxFeatures = -1 }));
        Assert.Throws<ArgumentException>(() =>
            new NelsonAalenEstimator<double>(new NelsonAalenEstimatorOptions { EventColumn = null, EventColumnName = "status" }));
    }

    [Fact]
    public void Every_survival_model_takes_one_options_object_that_copies_all_settings()
    {
        var models = typeof(SurvivalModelBase<>).Assembly.GetTypes()
            .Where(t => !t.IsAbstract && t.BaseType is { IsGenericType: true } b
                && b.GetGenericTypeDefinition() == typeof(SurvivalModelBase<>))
            .ToArray();
        Assert.True(models.Length >= 6);

        foreach (var model in models)
        {
            var parameter = Assert.Single(Assert.Single(model.GetConstructors()).GetParameters());
            Assert.True(typeof(SurvivalModelOptions).IsAssignableFrom(parameter.ParameterType), model.Name);
            if (parameter.ParameterType.ContainsGenericParameters) continue;

            var original = Activator.CreateInstance(parameter.ParameterType);
            var settable = parameter.ParameterType.GetProperties().Where(p => p.CanWrite).ToArray();
            foreach (var property in settable)
            {
                var type = Nullable.GetUnderlyingType(property.PropertyType) ?? property.PropertyType;
                object value = type == typeof(int) ? 7
                    : type == typeof(double) ? 0.25
                    : type == typeof(string) ? "status"
                    : type == typeof(bool) ? !(bool)(property.GetValue(original) ?? false)
                    : type == typeof(double[]) ? new[] { 1.0, 2.0 }
                    : Enum.ToObject(type, 1);
                property.SetValue(original, value);
            }

            var copy = Activator.CreateInstance(parameter.ParameterType, original);
            foreach (var property in settable)
                Assert.Equal(property.GetValue(original), property.GetValue(copy));
        }
    }

    [Fact]
    public void Forest_uses_its_settings_and_sizes_each_split_for_the_data_it_is_trained_on()
    {
        var forest = new RandomSurvivalForest<double>(
            new RandomSurvivalForestOptions { NumTrees = 2, MinSamplesLeaf = 2, Seed = 1 });
        forest.FitSurvival(Columns(Ages), Times(), Events());
        Assert.Equal(1, forest.MaxFeatures);

        // The automatic number used to stick to the first training's data.
        forest.FitSurvival(Columns(Ages, Arms, Ages, Arms, Ages), Times(), Events());
        // The square root of 5, rounded down as scikit-survival does.
        Assert.Equal(2, forest.MaxFeatures);
    }
}
