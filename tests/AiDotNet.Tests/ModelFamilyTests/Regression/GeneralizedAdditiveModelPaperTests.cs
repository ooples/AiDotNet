using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using Newtonsoft.Json.Linq;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;
using static AiDotNet.Tests.ModelFamilyTests.Regression.BayesianIsotonicReferences;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// The penalized-spline additive model (Eilers and Marx 1996) against pyGAM 0.12.0. The values come from
/// scripts/reference-fixtures/generalized_additive_models.py.
/// </summary>
public class GeneralizedAdditiveModelPaperTests
{
    private static readonly Lazy<JsonElement> Reference = new(() =>
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            "ModelFamilyTests/Regression/ReferenceData/generalized_additive_models.json")));
        return document.RootElement.Clone();
    });

    private static TEnum Parse<TEnum>(JsonElement c, string name) where TEnum : struct
        => Enum.TryParse<TEnum>(c.GetProperty(name).GetString(), out var value) ? value : throw new InvalidDataException(name);

    private static GeneralizedAdditiveModelOptions<double> Options(JsonElement c) => new()
    {
        Distribution = Parse<AdditiveModelDistribution>(c, "distribution"),
        Link = Parse<AdditiveModelLink>(c, "link"),
        NumSplines = c.GetProperty("splines").GetInt32(),
        Degree = c.GetProperty("degree").GetInt32(),
        Smoothing = Optional(c, "smoothing"),
        Tolerance = 1e-9,
    };

    private static (Matrix<double> X, Vector<double> Y) Data(string distribution)
        => (Rows(Reference.Value.GetProperty("x")),
            new Vector<double>(Numbers(Reference.Value.GetProperty("targets").GetProperty(distribution))));

    private static void Close(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double size = expected.Max(v => Math.Abs(v));
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * size, $"{what}, value {i}: expected {expected[i]:R}, got {actual[i]:R}.");
        }
    }

    [Theory]
    [InlineData("Normal")]
    [InlineData("Poisson")]
    [InlineData("Gamma")]
    [InlineData("InverseGaussian")]
    [InlineData("Binomial")]
    public void PredictionsIntervalsAndSmoothing_MatchPyGam(string distribution)
    {
        var (x, y) = Data(distribution);
        var at = Rows(Reference.Value.GetProperty("at"));
        var cases = Reference.Value.GetProperty("cases").EnumerateArray()
            .Where(c => c.GetProperty("distribution").GetString() == distribution).ToArray();
        Assert.True(cases.Length >= 3);
        foreach (var c in cases)
        {
            string name = $"{distribution}, link {c.GetProperty("link")}, splines {c.GetProperty("splines")}, " +
                $"smoothing {c.GetProperty("smoothing")}, weighted {c.GetProperty("weighted")}";
            var model = new GeneralizedAdditiveModel<double>(Options(c));
            if (c.GetProperty("weighted").GetBoolean()) model.Train(x, y, new Vector<double>(Numbers(Reference.Value.GetProperty("weights"))));
            else model.Train(x, y);

            // pyGAM adds a small ridge of its own, which moves its predictions by up to 1e-7.
            Close(Numbers(c.GetProperty("predictions")), model.Predict(at).ToArray(), 1e-5, name + ", predictions");
            Close(new[] { c.GetProperty("chosen").GetDouble() }, new[] { model.Smoothing }, 1e-12, name + ", smoothing");
            Close(new[] { c.GetProperty("freedom").GetDouble() }, new[] { model.EffectiveDegreesOfFreedom }, 1e-5, name + ", freedom");
            Close(new[] { c.GetProperty("dispersion").GetDouble() }, new[] { model.Dispersion }, 1e-5, name + ", dispersion");
            var (lower, upper) = model.PredictMeanInterval(at, 0.9);
            Close(Numbers(c.GetProperty("lower")), lower.ToArray(), 1e-4, name + ", lower end");
            Close(Numbers(c.GetProperty("upper")), upper.ToArray(), 1e-4, name + ", upper end");
        }
    }

    [Fact]
    public void TheDefaultOptions_ArePyGams()
    {
        var c = Reference.Value.GetProperty("cases")[0];
        var (x, y) = Data("Normal");
        var model = new GeneralizedAdditiveModel<double>();
        model.Train(x, y);
        Close(Numbers(c.GetProperty("predictions")), model.Predict(Rows(Reference.Value.GetProperty("at"))).ToArray(), 1e-5, "defaults");
    }

    [Fact]
    public void PartialEffects_AddUpToThePrediction_AndAverageToZero()
    {
        var (x, y) = Data("Normal");
        var model = new GeneralizedAdditiveModel<double>();
        model.Train(x, y);
        var effects = Enumerable.Range(0, 2).Select(f => model.PartialEffect(f, x.GetColumn(f)).ToArray()).ToArray();
        double[] predictions = model.Predict(x).ToArray();
        for (int i = 0; i < predictions.Length; i++)
        {
            Assert.Equal(predictions[i], model.Intercept + effects[0][i] + effects[1][i], 9);
        }

        Assert.All(effects, effect => Assert.Equal(0.0, effect.Average(), 9));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.PartialEffect(2, x.GetColumn(0)));
    }

    [Fact]
    public void ALineIsLeftAlone_ByTheStrongestSmoothing()
    {
        // The penalty is 0 for a straight line, so even an extreme smoothing returns least squares on the features.
        var x = new Matrix<double>(20, 1);
        for (int i = 0; i < 20; i++) x[i, 0] = i * 0.5;
        var y = new Vector<double>(Enumerable.Range(0, 20).Select(i => 3.0 - 2.0 * x[i, 0]).ToArray());
        var model = new GeneralizedAdditiveModel<double>(new() { Smoothing = 1e6 });
        model.Train(x, y);
        double[] predictions = model.Predict(new Matrix<double>(new double[,] { { -4.0 }, { 3.3 }, { 20.0 } })).ToArray();
        Close(new[] { 11.0, -3.6, -37.0 }, predictions, 1e-7, "line");
        Assert.Equal(2.0, model.EffectiveDegreesOfFreedom, 3);
    }

    [Fact]
    public void AFeatureThatIsSwitchedOff_NoLongerMattersToThePrediction()
    {
        var (x, y) = Data("Normal");
        var model = new GeneralizedAdditiveModel<double>();
        model.Train(x, y);
        Assert.Equal(new[] { 0, 1 }, model.GetActiveFeatureIndices().ToArray());
        double[] effect = model.PartialEffect(1, x.GetColumn(1)).ToArray();
        model.SetActiveFeatureIndices(new[] { 1 });
        Assert.Equal(new[] { 1 }, model.GetActiveFeatureIndices().ToArray());
        Close(effect.Select(v => v + model.Intercept).ToArray(), model.Predict(x).ToArray(), 1e-12, "one feature");
    }

    // A selection made before training used to be forgotten, and the model trained on every feature.
    [Fact]
    public void ASelection_LastsThroughTrainingSavingAndTrainingAgain()
    {
        var (x, y) = Data("Normal");
        var cut = x.GetColumns(new[] { 1 });
        var reference = new GeneralizedAdditiveModel<double>();
        reference.Train(cut, y);
        double[] expected = reference.Predict(cut).ToArray();
        // The other column is never read.
        var unread = x.Clone();
        for (int i = 0; i < unread.Rows; i++) unread[i, 0] = double.NaN;

        foreach (var data in new[] { x, cut })
        {
            var model = new GeneralizedAdditiveModel<double>();
            model.SetActiveFeatureIndices(new[] { 1 });
            Assert.Equal(new[] { 1 }, model.GetActiveFeatureIndices().ToArray());
            model.Train(data, y);
            var loaded = new GeneralizedAdditiveModel<double>();
            loaded.Train(x, y);
            loaded.Deserialize(model.Serialize());
            var again = (GeneralizedAdditiveModel<double>)model.Clone();
            again.Train(x, y);
            foreach (var selected in new[] { model, loaded, again })
            {
                Assert.Equal(expected, selected.Predict(cut).ToArray());
                Assert.Equal(expected, selected.Predict(unread).ToArray());
                Assert.Equal(reference.PredictMeanInterval(cut).Lower.ToArray(), selected.PredictMeanInterval(x).Lower.ToArray());
                Assert.Equal(new[] { 1 }, selected.GetActiveFeatureIndices().ToArray());
                Assert.False(selected.IsFeatureUsed(0));
                Assert.All(selected.PartialEffect(0, x.GetColumn(0)).ToArray(), effect => Assert.Equal(0.0, effect));
            }
        }
    }

    [Fact]
    public void ANewSelection_NarrowsTheFitOrDiscardsIt()
    {
        var (x, y) = Data("Normal");
        var model = new GeneralizedAdditiveModel<double>();
        model.Train(x, y);
        model.SetActiveFeatureIndices(new[] { 1 });
        double[] narrowed = model.Predict(x).ToArray();
        var loaded = new GeneralizedAdditiveModel<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(narrowed, loaded.Predict(x).ToArray());

        // The dropped feature adds nothing to the interval or the importances any more.
        var moved = x.Clone();
        for (int i = 0; i < moved.Rows; i++) moved[i, 0] = x[0, 0];
        Assert.Equal(model.PredictMeanInterval(x).Upper.ToArray(), model.PredictMeanInterval(moved).Upper.ToArray());
        Assert.Equal(0.0, model.GetFeatureImportance().Values.First());

        // Its effect is gone, so it can only come back by training.
        model.SetActiveFeatureIndices(new[] { 0 });
        Assert.Throws<InvalidOperationException>(() => model.Predict(x));
        model.Train(x, y);
        Assert.Equal(new[] { 0 }, model.GetActiveFeatureIndices().ToArray());
        Assert.Throws<ArgumentException>(() => model.SetActiveFeatureIndices(Array.Empty<int>()));
    }

    [Fact]
    public void TheGradient_VanishesAtALeastSquaresFit_AndMatchesDifferences()
    {
        var (normalX, normalY) = Data("Normal");
        var leastSquares = new GeneralizedAdditiveModel<double>(new() { Smoothing = 0.0, NumSplines = 6 });
        leastSquares.Train(normalX, normalY);
        Assert.All(leastSquares.ComputeGradients(normalX, normalY).ToArray(), value => Assert.Equal(0.0, value, 7));

        var (x, y) = Data("Poisson");
        var model = new GeneralizedAdditiveModel<double>(new() { Distribution = AdditiveModelDistribution.Poisson, NumSplines = 6 });
        model.Train(x, y);
        double[] gradient = model.ComputeGradients(x, y).ToArray();
        double[] state = model.GetParameters().ToArray();
        double[] parameters = state.Take(model.Coefficients.Length + 1).ToArray();
        Assert.Equal(parameters.Length, gradient.Length);
        Assert.Equal(model.Predict(x).ToArray(), model.WithParameters(new Vector<double>(state)).Predict(x).ToArray());

        double HalfMeanSquare(double[] at)
        {
            var moved = model.WithParameters(new Vector<double>(at));
            return moved.Predict(x).ToArray().Zip(y.ToArray(), (p, t) => 0.5 * (p - t) * (p - t)).Average();
        }

        for (int j = 0; j < parameters.Length; j++)
        {
            double[] up = (double[])parameters.Clone();
            double[] down = (double[])parameters.Clone();
            up[j] += 1e-5;
            down[j] -= 1e-5;
            Assert.Equal((HalfMeanSquare(up) - HalfMeanSquare(down)) / 2e-5, gradient[j], 5);
        }

        model.ApplyGradients(new Vector<double>(gradient), 0.001);
        double[] updated = model.GetParameters().ToArray();
        Assert.Equal(state.Skip(parameters.Length), updated.Skip(parameters.Length));
        for (int j = 0; j < parameters.Length; j++)
            Assert.Equal(parameters[j] - 0.001 * gradient[j], updated[j], 12);
    }

    [Fact]
    public void OptionsCopy_ClonesTheSmoothingGridAndKeepsTheInheritedSettings()
    {
        var options = new GeneralizedAdditiveModelOptions<double>
        {
            Seed = 11, UseIntercept = false, NumSplines = 9, Degree = 2, Smoothing = null,
            SmoothingCandidates = new[] { 1.0, 2.0 }, SelectionPenalty = 1.2, PenaltyOrder = 1,
            Distribution = AdditiveModelDistribution.Binomial, Link = AdditiveModelLink.Logit,
            MaxIterations = 80, Tolerance = 2e-7,
        };
        var copy = new GeneralizedAdditiveModelOptions<double>(options);
        Assert.Equal(options.Seed, copy.Seed);
        Assert.False(copy.UseIntercept);
        Assert.Equal(options.NumSplines, copy.NumSplines);
        Assert.Equal(options.Degree, copy.Degree);
        Assert.Null(copy.Smoothing);
        Assert.Equal(options.SelectionPenalty, copy.SelectionPenalty);
        Assert.Equal(options.PenaltyOrder, copy.PenaltyOrder);
        Assert.Equal(options.Distribution, copy.Distribution);
        Assert.Equal(options.Link, copy.Link);
        Assert.Equal(options.MaxIterations, copy.MaxIterations);
        Assert.Equal(options.Tolerance, copy.Tolerance);
        copy.SmoothingCandidates[0] = 3.0;
        Assert.Equal(1.0, options.SmoothingCandidates[0]);
        Assert.Throws<ArgumentNullException>(() => new GeneralizedAdditiveModelOptions<double>(null!));
    }

    [Theory]
    [InlineData(AdditiveModelLink.Identity)]
    [InlineData(AdditiveModelLink.Log)]
    [InlineData(AdditiveModelLink.Inverse)]
    public void Binomial_RejectsLinksThatCanLeaveTheProbabilityRange(AdditiveModelLink link)
    {
        var options = new GeneralizedAdditiveModelOptions<double> { Distribution = AdditiveModelDistribution.Binomial, Link = link };
        Assert.Throws<ArgumentException>(options.Validate);
        options.Link = AdditiveModelLink.Logit;
        options.Validate();
        options.Link = AdditiveModelLink.Automatic;
        options.Validate();
    }

    [Fact]
    public void UndefinedSelectionScores_DoNotSilentlyPickTheFirstCandidate()
    {
        var (x, y) = Data("Normal");
        var options = new GeneralizedAdditiveModelOptions<double>
        {
            Smoothing = null, SelectionPenalty = 1000, SmoothingCandidates = new[] { 0.01, 2.0 },
        };
        Assert.Throws<InvalidOperationException>(() => new GeneralizedAdditiveModel<double>(options).Train(x, y));
        options.Smoothing = 2.0;
        var fixedSmoothing = new GeneralizedAdditiveModel<double>(options);
        fixedSmoothing.Train(x, y);
        Assert.Equal(2.0, fixedSmoothing.Smoothing);
    }

    [Fact]
    public void ExplicitMeanSquaredLoss_DifferentiatesItsOwnReduction()
    {
        var (x, y) = Data("Poisson");
        var model = new GeneralizedAdditiveModel<double>(new() { Distribution = AdditiveModelDistribution.Poisson, NumSplines = 6 });
        model.Train(x, y);
        var half = model.ComputeGradients(x, y).ToArray();
        var full = model.ComputeGradients(x, y, new MeanSquaredErrorLoss<double>()).ToArray();
        Assert.Contains(half, value => Math.Abs(value) > 1e-6);
        Close(half.Select(value => 2 * value).ToArray(), full, 1e-8, "full mean squared loss");
    }

    [Fact]
    public void SinglePrecisionIntervals_AgreeWithDoublePrecision()
    {
        var (x, y) = Data("Normal");
        var xf = Tensor<double>.FromMatrix(x).Cast<float>().ToMatrix();
        var yf = y.AsTensor().Cast<float>().ToVector();
        var single = new GeneralizedAdditiveModel<float>();
        var reference = new GeneralizedAdditiveModel<double>();
        single.Train(xf, yf);
        reference.Train(x, y);
        var (low, high) = single.PredictMeanInterval(xf);
        var (expectedLow, expectedHigh) = reference.PredictMeanInterval(x);
        Close(expectedLow.ToArray(), low.AsTensor().Cast<double>().ToArray(), 1e-3, "float lower");
        Close(expectedHigh.ToArray(), high.AsTensor().Cast<double>().ToArray(), 1e-3, "float upper");
    }

    [Fact]
    public void StrongSmoothing_PreservesTheSlopeDirection()
    {
        var x = new Matrix<double>(20, 1);
        for (int i = 0; i < x.Rows; i++) x[i, 0] = 0.5 * i;
        var y = new Vector<double>(Enumerable.Range(0, 20).Select(i => 3.0 - i + 0.1 * (i % 2)).ToArray());
        var model = new GeneralizedAdditiveModel<double>(new() { Smoothing = 1e12 });
        model.Train(x, y);
        Assert.InRange(model.EffectiveDegreesOfFreedom, 1.95, 2.05);
        var (lower, upper) = model.PredictMeanInterval(x);
        Assert.True(upper[0] - lower[0] > upper[10] - lower[10]);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    [InlineData(double.PositiveInfinity)]
    public void NonFiniteSplineInputs_AreRejectedBeforeIndexing(double value)
    {
        var (x, y) = Data("Normal");
        var model = new GeneralizedAdditiveModel<double>();
        model.Train(x, y);
        var bad = new Matrix<double>(new double[,] { { value, 0.0 } });
        Assert.ThrowsAny<ArgumentException>(() => model.Predict(bad));
        Assert.ThrowsAny<ArgumentException>(() => model.PredictMeanInterval(bad));
        Assert.ThrowsAny<ArgumentException>(() => model.PartialEffect(0, new Vector<double>(new[] { value })));
    }

    [Fact]
    public void FeatureSelection_ValidatesTheWholeRequestBeforeChangingACoefficient()
    {
        var (x, y) = Data("Normal");
        var model = new GeneralizedAdditiveModel<double>();
        model.SetActiveFeatureIndices(new[] { 0 });
        model.Train(x, y);
        var before = model.GetParameters().ToArray();
        Assert.Throws<ArgumentOutOfRangeException>(() => model.SetActiveFeatureIndices(new[] { 0, x.Columns }));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.SetActiveFeatureIndices(new[] { -1 }));
        Assert.Equal(before, model.GetParameters().ToArray());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void ReleasedModels_RequireMatchingScalesAndCannotChangeFeatures(int scaleCount)
    {
        var model = new GeneralizedAdditiveModel<double>();
        model.Deserialize(ReleasedKnots(scaleCount));
        var row = new Matrix<double>(new double[,] { { 1.0 } });
        if (scaleCount == 1)
            Assert.Throws<InvalidDataException>(() => model.Predict(row));
        else
            Assert.Equal(scaleCount == 0 ? 3.0 : 1.5, model.Predict(row)[0], 10);
        Assert.Throws<InvalidOperationException>(() => model.SetActiveFeatureIndices(Array.Empty<int>()));
    }

    /// <summary>A file of one feature with one knot at 0, as the releases up to 0.237.1 wrote it.</summary>
    private static byte[] ReleasedKnots(int scaleCount)
    {
        var state = new ModelStateRegistry<double>();
        state.Declare("GeneralizedAdditiveModel._coefficients", () => new Vector<double>(new[] { 1.0, 2.0 }), _ => { });
        state.Declare("GeneralizedAdditiveModel._basisScales", () => new Vector<double>(Enumerable.Repeat(2.0, scaleCount).ToArray()), _ => { });
        state.Declare("GeneralizedAdditiveModel._trainingKnots", () => new List<Vector<double>> { new(new[] { 0.0 }) }, _ => { });
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true)) state.WriteAll(writer);
        var inner = new JObject
        {
            ["Coefficients"] = new JArray(0.0), ["Intercept"] = 0.0,
            ["RegularizationOptions"] = JObject.FromObject(new RegularizationOptions()),
            ["DeclaredState"] = Convert.ToBase64String(stream.ToArray()),
        };
        var data = new JObject { ["ModelData"] = Convert.ToBase64String(Encoding.UTF8.GetBytes(inner.ToString())) };
        return Encoding.UTF8.GetBytes(data.ToString());
    }

    /// <summary>
    /// A file between those releases and today holds the splines' ranges, but Degree + 1 more splines per feature. Of degree 1
    /// they are hats on evenly spaced knots, so a value between two knots gets the line between their coefficients.
    /// </summary>
    [Fact]
    public void EarlierSplines_PredictAsTheyDid()
    {
        var state = new ModelStateRegistry<double>();
        state.Declare("GeneralizedAdditiveModel._coefficients",
            () => new Vector<double>(new[] { 10.0, 1.0, 2.0, 4.0, 8.0, 0.0, 1.0, 0.0, -3.0 }), _ => { });
        state.Declare("GeneralizedAdditiveModel._lowest", () => new Vector<double>(new[] { 0.0, -3.0 }), _ => { });
        state.Declare("GeneralizedAdditiveModel._highest", () => new Vector<double>(new[] { 3.0, 3.0 }), _ => { });
        // Every version saved the settings, so a model made with other ones can load the file.
        state.DeclareOptions("GeneralizedAdditiveModel._options",
            () => new GeneralizedAdditiveModelOptions<double> { Degree = 1, NumSplines = 2 });
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true)) state.WriteAll(writer);
        var inner = new JObject
        {
            ["Coefficients"] = new JArray(2.0, -0.4), ["Intercept"] = 10.0,
            ["RegularizationOptions"] = JObject.FromObject(new RegularizationOptions()),
            ["DeclaredState"] = Convert.ToBase64String(stream.ToArray()),
        };
        var data = new JObject { ["ModelData"] = Convert.ToBase64String(Encoding.UTF8.GetBytes(inner.ToString())) };
        GeneralizedAdditiveModel<double> New() => new();
        var loaded = New();
        loaded.Deserialize(Encoding.UTF8.GetBytes(data.ToString()));
        var again = New();
        again.Deserialize(loaded.Serialize());
        // The knots of the file it had before do not belong to this one.
        var reused = New();
        reused.Deserialize(ReleasedKnots(scaleCount: 2));
        reused.Deserialize(Encoding.UTF8.GetBytes(data.ToString()));
        var rows = new Matrix<double>(new double[,] { { 1.5, 2.0 }, { 0.0, -3.0 }, { 2.25, -1.5 } });
        foreach (var model in new[] { loaded, again, reused })
        {
            Close(new[] { 10 + 3 - 1.5, 10 + 1 + 0, 10 + 5 + 0.75 }, model.Predict(rows).ToArray(), 1e-12, "predictions");
            var importance = Assert.IsType<Vector<double>>(model.GetModelMetadata().AdditionalInfo["FeatureImportance"]);
            Close(new[] { 15.0, 4.0 }, importance.ToArray(), 1e-12, "importance");
            Assert.Throws<InvalidOperationException>(() => model.PartialEffect(0, new Vector<double>(new[] { 1.0 })));
        }
    }

    [Fact]
    public void ASavedModel_PredictsWithItsOwnSplines_InAModelWithOtherSettings()
    {
        var (x, y) = Data("Normal");
        // Both settings give the same number of columns to a file of the earlier layout.
        var model = new GeneralizedAdditiveModel<double>(new() { Degree = 1, NumSplines = 4 });
        model.Train(x, y);
        foreach (var loaded in new[] { new GeneralizedAdditiveModel<double>(), new(new() { Degree = 2, NumSplines = 3 }) })
        {
            loaded.Deserialize(model.Serialize());
            Assert.Equal(model.Predict(x).ToArray(), loaded.Predict(x).ToArray());
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AFileWithUnequalRangeCounts_IsReportedAsDamaged(bool earlierLayout)
    {
        var state = new ModelStateRegistry<double>();
        if (earlierLayout) state.Declare("GeneralizedAdditiveModel._coefficients", () => new Vector<double>(9), _ => { });
        state.Declare("GeneralizedAdditiveModel._lowest", () => new Vector<double>(new[] { 0.0, -3.0 }), _ => { });
        state.Declare("GeneralizedAdditiveModel._highest", () => new Vector<double>(new[] { 3.0 }), _ => { });
        state.DeclareOptions("GeneralizedAdditiveModel._options",
            () => new GeneralizedAdditiveModelOptions<double> { Degree = 1, NumSplines = 2 });
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true)) state.WriteAll(writer);
        var inner = new JObject
        {
            ["Coefficients"] = new JArray(1.0, 1.0, 1.0, 1.0), ["Intercept"] = 0.0,
            ["RegularizationOptions"] = JObject.FromObject(new RegularizationOptions()),
            ["DeclaredState"] = Convert.ToBase64String(stream.ToArray()),
        };
        var data = new JObject { ["ModelData"] = Convert.ToBase64String(Encoding.UTF8.GetBytes(inner.ToString())) };
        var model = new GeneralizedAdditiveModel<double>();
        model.Deserialize(Encoding.UTF8.GetBytes(data.ToString()));
        Assert.Throws<InvalidDataException>(() => model.Predict(new Matrix<double>(new double[,] { { 1.0, 1.0 } })));
    }

    [Fact]
    public void SettingsThatCannotWork_AreRefused()
    {
        var (x, y) = Data("Normal");
        void Refused<TException>(GeneralizedAdditiveModelOptions<double> options) where TException : Exception
            => Assert.ThrowsAny<TException>(() => new GeneralizedAdditiveModel<double>(options).Train(x, y));

        Refused<ArgumentOutOfRangeException>(new() { NumSplines = 3 });
        Refused<ArgumentOutOfRangeException>(new() { Smoothing = -1.0 });
        Refused<ArgumentOutOfRangeException>(new() { PenaltyOrder = 20 });
        Refused<ArgumentException>(new() { Smoothing = null, SmoothingCandidates = Array.Empty<double>() });
        Refused<ArgumentException>(new() { Link = AdditiveModelLink.Logit });
        foreach (var link in new[] { AdditiveModelLink.Identity, AdditiveModelLink.Log, AdditiveModelLink.Inverse })
            Refused<ArgumentException>(new() { Distribution = AdditiveModelDistribution.Binomial, Link = link });
        var binomial = new GeneralizedAdditiveModel<double>(new() { Distribution = AdditiveModelDistribution.Binomial });
        var singleClass = new Vector<double>(Enumerable.Repeat(1.0, x.Rows).ToArray());
        Assert.Contains("binomial", Assert.Throws<ArgumentException>(() => binomial.Train(x, singleClass)).Message);
        Refused<ArgumentException>(new() { Distribution = AdditiveModelDistribution.Poisson });
        Assert.Throws<NotSupportedException>(() => new GeneralizedAdditiveModel<double>(
            null, new L1Regularization<double, Matrix<double>, Vector<double>>(new RegularizationOptions { Strength = 1.0 })).Train(x, y));
        Assert.Throws<InvalidOperationException>(() => new GeneralizedAdditiveModel<double>().Predict(x));
    }
}
