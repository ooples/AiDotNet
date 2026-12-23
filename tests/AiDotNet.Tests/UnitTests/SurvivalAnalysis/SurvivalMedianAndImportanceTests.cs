using System;
using System.Linq;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.SurvivalAnalysis;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SurvivalAnalysis;

/// <summary>
/// Median survival times and feature importance, against lifelines 0.30.3 and the models' own formulas.
/// </summary>
public class SurvivalMedianAndImportanceTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ParametricModels_MedianFollowsTheFormula_BeyondTheLastTrainingTime(bool weibull)
    {
        var (x, weeks, arrests) = RossiRecidivismData.Load();
        SurvivalModelBase<double> model = weibull ? new WeibullAFT<double>() : new LogNormalAFT<double>();
        model.FitSurvival(x, weeks, arrests);

        var median = model.PredictMedianSurvivalTime(x);

        // The study ends at week 52; the first subject's median is after that (lifelines: 86.91 and 89.86).
        Assert.InRange(median[0], weibull ? 86.90 : 89.85, weibull ? 86.92 : 89.87);
        Assert.Equal(model.Predict(x).ToArray(), median.ToArray());

        // By definition, half of the subjects survive the median.
        var one = new Matrix<double>(1, x.Columns);
        for (int j = 0; j < x.Columns; j++) one[0, j] = x[0, j];
        Assert.Equal(0.5, model.PredictSurvivalProbability(one, new Vector<double>(new[] { median[0] }))[0, 0], 9);
    }

    [Fact]
    public void Forest_PredictAndMedianAgree()
    {
        var (x, weeks, arrests) = RossiRecidivismData.Load();
        var model = new RandomSurvivalForest<double>(new RandomSurvivalForestOptions { NumTrees = 10, Seed = 3 });
        model.FitSurvival(x, weeks, arrests);

        var median = model.PredictMedianSurvivalTime(x).ToArray();

        Assert.Equal(median, model.Predict(x).ToArray());
        Assert.Contains(double.PositiveInfinity, median);
    }

    [Fact]
    public void Builder_AcceptsInfiniteMedians()
    {
        // The builder scores the predictions of the model it trained, and most Rossi medians are never reached.
        var (x, weeks, arrests) = RossiRecidivismData.Load();
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new RandomSurvivalForest<double>(new RandomSurvivalForestOptions { NumTrees = 5, Seed = 3 }))
            .Build(x, weeks, arrests);

        var predictions = result.Predict(x).ToArray();

        Assert.Contains(double.PositiveInfinity, predictions);
        Assert.DoesNotContain(double.NaN, predictions);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void NoEvents_CurveStaysAtOne_AndMedianIsInfinite(bool kaplanMeier)
    {
        // lifelines: KaplanMeierFitter().fit([1, 2, 3], [0, 0, 0]).median_survival_time_ == inf.
        SurvivalModelBase<double> model = kaplanMeier ? new KaplanMeierEstimator<double>() : new NelsonAalenEstimator<double>();
        var x = new Matrix<double>(3, 1);
        model.FitSurvival(x, new Vector<double>(new double[] { 1, 2, 3 }), new Vector<int>(3));

        Assert.Empty((model.EventTimes ?? new Vector<double>(1)).ToArray());
        Assert.Equal(new[] { 1.0, 1.0 }, model.GetBaselineSurvival(new Vector<double>(new[] { 0.5, 10.0 })).ToArray());
        Assert.All(model.PredictMedianSurvivalTime(x).ToArray(), m => Assert.Equal(double.PositiveInfinity, m));

        SurvivalModelBase<double> loaded = kaplanMeier ? new KaplanMeierEstimator<double>() : new NelsonAalenEstimator<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(new[] { 1.0, 1.0 }, loaded.GetBaselineSurvival(new Vector<double>(new[] { 0.5, 10.0 })).ToArray());
        Assert.All(loaded.PredictMedianSurvivalTime(x).ToArray(), m => Assert.Equal(double.PositiveInfinity, m));
    }

    [Theory]
    [InlineData("LogNormal")]
    [InlineData("Weibull")]
    [InlineData("Cox")]
    public void ImportanceIsCoefficientTimesSpread_WhateverTheUnits(string name)
    {
        var (model, x) = FitRossi<double>(name);
        var coefficients = model switch
        {
            WeibullAFT<double> weibull => weibull.Coefficients,
            LogNormalAFT<double> logNormal => logNormal.Coefficients,
            CoxProportionalHazards<double> cox => cox.GetCoefficients(),
            _ => null
        } ?? throw new InvalidOperationException("No coefficients.");
        var importance = model.GetFeatureImportance().Values.ToArray();

        for (int j = 0; j < x.Columns; j++)
        {
            var column = Enumerable.Range(0, x.Rows).Select(i => x[i, j]).ToArray();
            double mean = column.Average();
            double spread = Math.Sqrt(column.Average(v => (v - mean) * (v - mean)));
            Assert.Equal(Math.Abs(coefficients[j]) * spread, importance[j], 9);
        }

        // The same data with the second column in other units.
        var (_, weeks, arrests) = RossiRecidivismData.Load();
        var scaled = x.Clone();
        for (int i = 0; i < x.Rows; i++) scaled[i, 1] = x[i, 1] * 12.0;
        var other = Create<double>(name);
        other.FitSurvival(scaled, weeks, arrests);
        var rescaled = other.GetFeatureImportance().Values.ToArray();
        for (int j = 0; j < x.Columns; j++) Assert.Equal(importance[j], rescaled[j], 4);

        var loaded = Create<double>(name);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(importance, loaded.GetFeatureImportance().Values.ToArray());
    }

    // lifelines 0.30.3 on load_rossi(): predict_hazard of row 1 divided by row 0 (LogNormalAFTFitter with gtol 1e-9,
    // WeibullAFTFitter with gtol 1e-12), and the ratio of the partial hazards for CoxPHFitter.
    [Theory]
    [InlineData("LogNormal", 0.5, 5.341572)]
    [InlineData("LogNormal", 5.0, 2.493016)]
    [InlineData("LogNormal", 20.0, 1.739851)]
    [InlineData("LogNormal", 52.0, 1.474113)]
    [InlineData("Weibull", 1.0, 2.654569)]
    [InlineData("Weibull", 52.0, 2.654569)]
    [InlineData("Cox", 1.0, 2.649643)]
    [InlineData("Cox", 52.0, 2.649643)]
    public void HazardRatioAtTime_MatchesLifelines_InBothPrecisions(string name, double time, double expected)
    {
        AssertRelative(expected, SecondAgainstFirst<double>(name, time), 1e-4);
        AssertRelative(expected, SecondAgainstFirst<float>(name, time), 1e-3);
    }

    [Theory]
    [InlineData("LogNormal")]
    [InlineData("Weibull")]
    [InlineData("Cox")]
    public void HazardRatioAtTime_AgainstTheSubjectItself_IsExactlyOne(string name)
    {
        var (model, x) = FitRossi<double>(name);
        for (int i = 0; i < 20; i++)
        {
            Assert.Equal(1.0, model.PredictHazardRatioAtTime(x, 7.5, Row(x, i))[i]);
        }

        // Without a reference, the comparison is with all covariates 0.
        var zero = model.PredictHazardRatioAtTime(x, 7.5, new Vector<double>(x.Columns)).ToArray();
        Assert.Equal(zero, model.PredictHazardRatioAtTime(x, 7.5).ToArray());
        if (name != "LogNormal")
        {
            Assert.Equal(model.PredictHazardRatio(x).ToArray(), zero);
        }
    }

    [Fact]
    public void HazardRatioAtTime_RefusesBadArguments()
    {
        var (model, x) = FitRossi<double>("Weibull");
        foreach (double time in new[] { 0.0, -1.0, double.NaN, double.PositiveInfinity })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => model.PredictHazardRatioAtTime(x, time));
        }

        Assert.Throws<ArgumentException>(() => model.PredictHazardRatioAtTime(x, 1.0, new Vector<double>(x.Columns + 1)));
        var reference = new Vector<double>(x.Columns) { [2] = double.NaN };
        Assert.Throws<ArgumentException>(() => model.PredictHazardRatioAtTime(x, 1.0, reference));
    }

    [Theory]
    [InlineData("KaplanMeier", "doesn't use the covariates")]
    [InlineData("NelsonAalen", "doesn't use the covariates")]
    [InlineData("Forest", "no formula for the hazard")]
    public void HazardRatioAtTime_WhereUndefined_SaysWhy(string name, string reason)
    {
        var (model, x) = FitRossi<double>(name);
        Assert.Contains(reason, Assert.Throws<NotSupportedException>(() => model.PredictHazardRatioAtTime(x, 1.0)).Message);
    }

    [Fact]
    public void LogNormal_HasAnAccelerationFactorInsteadOfOneHazardRatio()
    {
        var (model, x) = FitRossi<double>("LogNormal");
        var logNormal = Assert.IsType<LogNormalAFT<double>>(model);

        var error = Assert.Throws<NotSupportedException>(() => model.PredictHazardRatio(x));
        Assert.Contains("PredictAccelerationFactor", error.Message);
        var factor = logNormal.PredictAccelerationFactor(x);
        Assert.Equal(factor.ToArray(), model.PredictRisk(x).ToArray());

        // Twice as fast means half the median: factor * median is the median with all covariates 0.
        var median = model.PredictMedianSurvivalTime(x);
        for (int i = 0; i < x.Rows; i++) AssertRelative(Math.Exp(logNormal.Intercept), factor[i] * median[i], 1e-9);
    }

    [Fact]
    public void Weibull_AccelerationFactor_ToThePowerOfTheShape_IsTheHazardRatio()
    {
        var (model, x) = FitRossi<double>("Weibull");
        var weibull = Assert.IsType<WeibullAFT<double>>(model);
        var factor = weibull.PredictAccelerationFactor(x);
        var ratio = weibull.PredictHazardRatio(x);
        for (int i = 0; i < x.Rows; i++) AssertRelative(ratio[i], Math.Pow(factor[i], 1.0 / weibull.Scale), 1e-9);
    }

    [Theory]
    [InlineData("LogNormal")]
    [InlineData("Weibull")]
    [InlineData("Cox")]
    [InlineData("Forest")]
    [InlineData("KaplanMeier")]
    [InlineData("NelsonAalen")]
    public void Medians_AgreeBetweenFloatAndDouble(string name)
    {
        var (single, xs) = FitRossi<float>(name);
        var (wide, xw) = FitRossi<double>(name);
        var narrow = single.PredictMedianSurvivalTime(xs).ToArray();
        var expected = wide.PredictMedianSurvivalTime(xw).ToArray();

        Assert.DoesNotContain(float.MaxValue, narrow);
        for (int i = 0; i < expected.Length; i++)
        {
            // Never reached in one precision is never reached in the other.
            Assert.Equal(double.IsPositiveInfinity(expected[i]), float.IsPositiveInfinity(narrow[i]));
            if (!double.IsPositiveInfinity(expected[i])) AssertRelative(expected[i], narrow[i], 1e-3);
        }
    }

    [Fact]
    public void Median_NeverReached_InATypeWithoutInfinity_IsAClearError()
    {
        var model = new KaplanMeierEstimator<decimal>();
        var x = new Matrix<decimal>(3, 1);
        model.FitSurvival(x, new Vector<decimal>(new[] { 1m, 2m, 3m }), new Vector<int>(3));

        var error = Assert.Throws<InvalidOperationException>(() => model.PredictMedianSurvivalTime(x));
        Assert.Contains("has no infinity", error.Message);
    }

    [Fact]
    public void Forest_ImportanceIsMeasured()
    {
        // The time depends on the first column only.
        var random = new Random(5);
        int n = 300;
        var x = new Matrix<double>(n, 3);
        var times = new Vector<double>(n);
        var events = new Vector<int>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < 3; j++) x[i, j] = random.NextDouble();
            times[i] = 1.0 + (10.0 * x[i, 0]) + random.NextDouble();
            events[i] = random.NextDouble() < 0.8 ? 1 : 0;
        }

        var model = new RandomSurvivalForest<double>(new RandomSurvivalForestOptions { NumTrees = 20, MaxFeatures = 3, Seed = 1 });
        model.FitSurvival(x, times, events);
        var importance = model.GetFeatureImportance().Values.ToArray();

        Assert.Equal(3, importance.Length);
        Assert.InRange(importance[0], 0.2, 1.0);
        Assert.InRange(importance[1], -0.05, 0.05);
        Assert.InRange(importance[2], -0.05, 0.05);
        Assert.Equal(importance, model.GetFeatureImportance().Values.ToArray());

        var copy = Assert.IsType<RandomSurvivalForest<double>>(model.Clone());
        Assert.Equal(importance, copy.GetFeatureImportance().Values.ToArray());

        // The file holds the scores instead of the training rows, also when nobody asked for them before saving.
        var unasked = new RandomSurvivalForest<double>(new RandomSurvivalForestOptions { NumTrees = 20, MaxFeatures = 3, Seed = 1 });
        unasked.FitSurvival(x, times, events);
        var loaded = new RandomSurvivalForest<double>();
        loaded.Deserialize(unasked.Serialize());
        Assert.Equal(importance, loaded.GetFeatureImportance().Values.ToArray());
        Assert.Equal(importance, loaded.Clone().GetFeatureImportance().Values.ToArray());

        // Loading into a fitted model replaces its scores too.
        for (int i = 0; i < n; i++) (x[i, 0], x[i, 1]) = (x[i, 1], x[i, 0]);
        var reused = new RandomSurvivalForest<double>(new RandomSurvivalForestOptions { NumTrees = 20, MaxFeatures = 3, Seed = 1 });
        reused.FitSurvival(x, times, events);
        Assert.NotEqual(importance, reused.GetFeatureImportance().Values.ToArray());
        reused.Deserialize(unasked.Serialize());
        Assert.Equal(importance, reused.GetFeatureImportance().Values.ToArray());

        // Another training measures again.
        loaded.FitSurvival(x, times, events);
        var swapped = loaded.GetFeatureImportance().Values.ToArray();
        Assert.True(swapped[1] > 0.2 && swapped[0] < 0.05, $"{swapped[0]} {swapped[1]}");
    }

    [Theory]
    [InlineData("KaplanMeier")]
    [InlineData("NelsonAalen")]
    public void ModelsWithoutCovariates_HaveNoImportance(string name)
    {
        var (model, _) = FitRossi<double>(name);
        Assert.Throws<NotSupportedException>(() => model.GetFeatureImportance());
    }

    private static double SecondAgainstFirst<T>(string name, double time)
    {
        var (model, x) = FitRossi<T>(name);
        var numOps = MathHelper.GetNumericOperations<T>();
        return numOps.ToDouble(model.PredictHazardRatioAtTime(x, numOps.FromDouble(time), Row(x, 0))[1]);
    }

    private static (SurvivalModelBase<T> Model, Matrix<T> X) FitRossi<T>(string name)
    {
        var (x, weeks, arrests) = RossiRecidivismData.Load();
        var model = Create<T>(name);
        var covariates = Tensor<double>.FromMatrix(x).Cast<T>().ToMatrix();
        model.FitSurvival(covariates, new Tensor<double>(weeks.ToArray(), new[] { weeks.Length }).Cast<T>().ToVector(), arrests);
        return (model, covariates);
    }

    private static SurvivalModelBase<T> Create<T>(string name)
        => name switch
        {
            "LogNormal" => new LogNormalAFT<T>(),
            "Weibull" => new WeibullAFT<T>(),
            "Cox" => new CoxProportionalHazards<T>(),
            "Forest" => new RandomSurvivalForest<T>(new RandomSurvivalForestOptions { NumTrees = 10, Seed = 3 }),
            "KaplanMeier" => new KaplanMeierEstimator<T>(),
            "NelsonAalen" => new NelsonAalenEstimator<T>(),
            _ => throw new ArgumentOutOfRangeException(nameof(name))
        };

    private static Vector<T> Row<T>(Matrix<T> x, int row)
        => new(Enumerable.Range(0, x.Columns).Select(j => x[row, j]).ToArray());

    private static void AssertRelative(double expected, double actual, double tolerance)
        => Assert.True(Math.Abs(actual - expected) <= tolerance * Math.Abs(expected), $"Expected {expected}, got {actual}.");
}
