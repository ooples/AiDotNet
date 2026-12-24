using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;
using RowData = AiDotNet.Models.Inputs.TrainingRowData<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Support vector regression against scikit-learn's SVR, written by scripts/reference-fixtures/svr.py. With a precomputed
/// kernel and rows of weight zero scikit-learn 1.10.0 picks the wrong support rows; the references leave those rows out.
/// </summary>
public class SupportVectorRegressionPaperTests
{
    private static readonly Lazy<JsonElement> Reference = new(() => Load("svr.json"));

    private static JsonElement Load(string file)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Regression", "ReferenceData", file))));
        return document.RootElement.Clone();
    }

    private static double[] Numbers(JsonElement array) => array.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static Matrix<double> Rows(JsonElement array)
    {
        double[][] rows = array.EnumerateArray().Select(Numbers).ToArray();
        var matrix = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < matrix.Rows; i++)
            for (int j = 0; j < matrix.Columns; j++) matrix[i, j] = rows[i][j];
        return matrix;
    }

    private static (Matrix<double> X, Vector<double> Y, Matrix<double> Query, Vector<double> Weights) Data(string name)
    {
        var data = Reference.Value.GetProperty("datasets").GetProperty(name);
        return (Rows(data.GetProperty("x")), new Vector<double>(Numbers(data.GetProperty("y"))),
            Rows(data.GetProperty("query")), new Vector<double>(Numbers(data.GetProperty("weights"))));
    }

    /// <summary>The kernel (x . y + 1)^2 of the precomputed cases.</summary>
    private static Matrix<double> Kernel(Matrix<double> a, Matrix<double> b)
    {
        var kernel = new Matrix<double>(a.Rows, b.Rows);
        for (int i = 0; i < a.Rows; i++)
        {
            for (int k = 0; k < b.Rows; k++)
            {
                double sum = 1.0;
                for (int j = 0; j < a.Columns; j++) sum += a[i, j] * b[k, j];
                kernel[i, k] = sum * sum;
            }
        }

        return kernel;
    }

    private static void Close(double[] expected, Vector<double> actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"Row {i}: expected {expected[i]:R}, got {actual[i]:R}.");
        }
    }

    public static IEnumerable<object[]> Cases()
        => Enumerable.Range(0, Reference.Value.GetProperty("cases").GetArrayLength()).Select(i => new object[] { i });

    [Theory]
    [MemberData(nameof(Cases))]
    public void Predictions_InterceptAndSupportVectors_MatchScikitLearn(int index)
    {
        var entry = Reference.Value.GetProperty("cases")[index];
        var (x, y, query, weights) = Data(entry.GetProperty("data").GetString() ?? string.Empty);
        var options = new SupportVectorRegressionOptions
        {
            KernelType = (KernelType)Enum.Parse(typeof(KernelType), entry.GetProperty("kernel").GetString() ?? string.Empty),
            C = entry.GetProperty("c").GetDouble(),
            Epsilon = entry.GetProperty("epsilon").GetDouble(),
            Gamma = entry.GetProperty("gamma").GetDouble() is > 0.0 and var gamma ? gamma : null,
            GammaMode = entry.TryGetProperty("gammaMode", out _) ? KernelGammaMode.Auto : KernelGammaMode.Scale,
            PolynomialDegree = entry.GetProperty("degree").GetInt32(),
            Coef0 = entry.GetProperty("coef0").GetDouble(),
            Tolerance = 1e-12,
        };
        if (options.KernelType == KernelType.Precomputed) (x, query) = (Kernel(x, x), Kernel(query, x));
        var model = new SupportVectorRegression<double>(options);
        if (entry.GetProperty("weighted").GetBoolean()) model.Train(x, y, weights);
        else model.Train(x, y);

        Assert.True(model.Converged, model.StopMessage);
        Close(Numbers(entry.GetProperty("predictions")), model.Predict(query), 1e-8);
        Assert.Equal(entry.GetProperty("support").GetInt32(), model.GetModelMetadata().AdditionalInfo["SupportVectorsCount"]);
        // Without support vectors every intercept in a range is optimal.
        if (entry.GetProperty("support").GetInt32() > 0)
        {
            Assert.True(Math.Abs(entry.GetProperty("intercept").GetDouble() - model.GetParameters()[0]) <= 1e-8);
        }

        // A saved and a cloned model predict the same.
        var loaded = new SupportVectorRegression<double>();
        loaded.Deserialize(model.Serialize());
        foreach (var copy in new[] { loaded, (SupportVectorRegression<double>)model.Clone() })
        {
            Close(model.Predict(query).ToArray(), copy.Predict(query), 0.0);
            Assert.Equal(options.C, ((SupportVectorRegressionOptions)copy.GetOptions()).C);
            Assert.Equal(model.IterationCount, copy.IterationCount);
        }
    }

    [Fact]
    public void Defaults_AreScikitLearns_AndTrainingLeavesTheOptionsAlone()
    {
        var options = new SupportVectorRegressionOptions();
        Assert.Equal((1.0, 0.1, 3, 0.0), (options.C, options.Epsilon, options.PolynomialDegree, options.Coef0));
        Assert.Null(options.Gamma);
        Assert.Equal((KernelType.RBF, 1e-3, -1, true, 200.0),
            (options.KernelType, options.Tolerance, options.MaxIterations, options.Shrinking, options.CacheSize));

        // Each training set gets its own gamma, and options changed after training do not change the model.
        var (x, y, query, _) = Data("small");
        var model = new SupportVectorRegression<double>(options);
        model.Train(x, y);
        double[] before = model.Predict(query).ToArray();
        Assert.Null(options.Gamma);
        options.Gamma = 5.0;
        options.KernelType = KernelType.Linear;
        Close(before, model.Predict(query), 0.0);
    }

    [Fact]
    public void ARowWeight_ActsLikeRepeatingTheRow()
    {
        var (x, y, query, _) = Data("small");
        var weights = new Vector<double>(Enumerable.Range(0, x.Rows).Select(i => (double)(i % 3)).ToArray());
        int[] repeated = Enumerable.Range(0, x.Rows).SelectMany(i => Enumerable.Repeat(i, i % 3)).ToArray();
        var options = new SupportVectorRegressionOptions { Tolerance = 1e-10, Gamma = 0.3 };
        var weighted = new SupportVectorRegression<double>(options);
        weighted.Train(x, y, weights);
        var copies = new SupportVectorRegression<double>(options);
        copies.Train(x.GetRows(repeated), new Vector<double>(Array.ConvertAll(repeated, i => y[i])));
        Close(copies.Predict(query).ToArray(), weighted.Predict(query), 1e-7);
    }

    [Fact]
    public void ShrinkingAndCache_ChangeOnlyTheWork()
    {
        var (x, y, query, _) = Data("large");
        double[] Predictions(bool shrinking, double cache)
        {
            var model = new SupportVectorRegression<double>(
                new SupportVectorRegressionOptions { Shrinking = shrinking, CacheSize = cache, Tolerance = 1e-9, C = 5.0 });
            model.Train(x, y);
            Assert.True(model.Converged);
            return model.Predict(query).ToArray();
        }

        double[] expected = Predictions(true, 200.0);
        Close(expected, new Vector<double>(Predictions(false, 200.0)), 1e-6);
        Close(expected, new Vector<double>(Predictions(true, 0.0)), 1e-6);
    }

    [Fact]
    public void TheReport_CountsStepsAndTellsWhyTrainingStopped()
    {
        var (x, y, _, _) = Data("large");
        var model = new SupportVectorRegression<double>(new SupportVectorRegressionOptions { MaxIterations = 7 });
        Assert.Null(model.Converged);
        Assert.Null(model.ObjectiveHistory);
        model.Train(x, y);
        Assert.Equal((7, false, SolverStopReason.IterationLimit), (model.IterationCount, model.Converged, model.StopReason));
        Assert.Contains("MaxIterations", model.StopMessage);

        var rounds = new List<double>();
        model = new SupportVectorRegression<double>(new SupportVectorRegressionOptions { C = 50.0, Tolerance = 1e-9 })
        {
            TrainingEpochCallback = progress => { rounds.Add(progress.Loss); return rounds.Count < 2; },
        };
        model.Train(x, y);
        Assert.Equal(SolverStopReason.StoppedByCallback, model.StopReason);
        Assert.Equal(2, rounds.Count);
        Assert.Equal(rounds, model.ObjectiveHistory?.ToArray().Skip(1));
        Assert.True(rounds[1] < rounds[0] && rounds[0] < 0.0);
    }

    [Fact]
    public void Gradients_AreInTheOrderOfTheParameters()
    {
        var (x, y, _, _) = Data("small");
        var model = new SupportVectorRegression<double>();
        model.Train(x, y);
        double Loss(Vector<double> parameters)
        {
            var residual = ((SupportVectorRegression<double>)model.WithParameters(parameters)).Predict(x);
            return Enumerable.Range(0, y.Length).Average(i => (residual[i] - y[i]) * (residual[i] - y[i]));
        }

        var at = model.GetParameters();
        var gradients = model.ComputeGradients(x, y);
        Assert.Equal(at.Length, gradients.Length);
        foreach (int p in new[] { 0, 1, at.Length - 1 })
        {
            var up = at.Clone();
            var down = at.Clone();
            up[p] += 1e-5;
            down[p] -= 1e-5;
            Assert.Equal((Loss(up) - Loss(down)) / 2e-5, gradients[p], 4);
        }
    }

    [Theory]
    [InlineData("Defaults")]
    [InlineData("Polynomial")]
    public void AFileOf0236_StillPredictsTheSame(string name)
    {
        var root = Load("svr-0.236.1.json");
        var query = Rows(root.GetProperty("query"));
        double[] expected = Numbers(root.GetProperty(name).GetProperty("predictions"));
        var model = new SupportVectorRegression<double>();
        model.Deserialize(Convert.FromBase64String(root.GetProperty(name).GetProperty("file").GetString() ?? string.Empty));
        Close(expected, model.Predict(query), 1e-10);
        Assert.Null(model.Converged);
        Assert.Equal(-1, ((SupportVectorRegressionOptions)model.GetOptions()).MaxIterations);

        // Saved again, it is a file of this version.
        Close(model.Predict(query).ToArray(), ((SupportVectorRegression<double>)model.Clone()).Predict(query), 0.0);
    }

    [Fact]
    public void TheBuilder_TrainsSavesAndLoadsTheSameModel()
    {
        var (x, y, query, weights) = Data("small");
        var direct = new SupportVectorRegression<double>();
        direct.Train(x, y, weights);
        var data = new RowData { SampleWeights = weights, ValidationFeatures = x, ValidationLabels = y };
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new SupportVectorRegression<double>()).Build(x, y, data);
        var restored = new AiModelResult<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(result.Serialize());
        Close(direct.Predict(query).ToArray(), result.Predict(query), 0.0);
        Close(direct.Predict(query).ToArray(), restored.Predict(query), 0.0);
        Assert.Equal(direct.IterationCount, result.FitReport?.IterationCount);
    }

    [Fact]
    public void AGammaThatIsSet_WinsOverTheMode_AndADerivedOneFollowsTheData()
    {
        var (x, y, query, _) = Data("small");
        double[] Predict(double? gamma, KernelGammaMode mode)
        {
            var model = new SupportVectorRegression<double>(new SupportVectorRegressionOptions { Gamma = gamma, GammaMode = mode });
            model.Train(x, y);
            return model.Predict(query).ToArray();
        }

        Assert.Equal(Predict(0.4, KernelGammaMode.Scale), Predict(0.4, KernelGammaMode.Auto));
        Assert.NotEqual(Predict(null, KernelGammaMode.Scale), Predict(null, KernelGammaMode.Auto));

        // Trained on wider columns first, the same model must end up with the gamma of the second data.
        var options = new SupportVectorRegressionOptions();
        var again = new SupportVectorRegression<double>(options);
        var wide = new Matrix<double>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++) wide[i, j] = 10.0 * x[i, j];
        again.Train(wide, y);
        Assert.Null(options.Gamma);
        again.Train(x, y);
        Assert.Equal(Predict(null, KernelGammaMode.Scale), again.Predict(query).ToArray());
        Assert.Throws<InvalidOperationException>(new SupportVectorRegressionOptions { GammaMode = (KernelGammaMode)9 }.Validate);
    }

    [Fact]
    public void BadInput_IsRefused()
    {
        var (x, y, query, _) = Data("small");
        Assert.Throws<InvalidOperationException>(() => new SupportVectorRegression<double>().Predict(query));
        foreach (var options in new[]
        {
            new SupportVectorRegressionOptions { C = 0.0 }, new SupportVectorRegressionOptions { Epsilon = -0.1 },
            new SupportVectorRegressionOptions { Gamma = -1.0 }, new SupportVectorRegressionOptions { MaxIterations = 0 },
            new SupportVectorRegressionOptions { PolynomialDegree = -1 }, new SupportVectorRegressionOptions { Tolerance = 0.0 },
            new SupportVectorRegressionOptions { CacheSize = -1.0 }, new SupportVectorRegressionOptions { Coef0 = double.NaN },
        })
        {
            Assert.Throws<InvalidOperationException>(() => new SupportVectorRegression<double>(options).Train(x, y));
        }

        var model = new SupportVectorRegression<double>();
        Assert.Throws<ArgumentException>(() => model.Train(x, y, new Vector<double>(x.Rows)));
        Assert.Throws<ArgumentException>(() => new SupportVectorRegression<double>(
            new SupportVectorRegressionOptions { KernelType = KernelType.Precomputed }).Train(x, y));
        model.Train(x, y);
        Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(2, x.Columns + 1)));
        var bad = new Matrix<double>(1, x.Columns);
        bad[0, 0] = double.NaN;
        Assert.Throws<ArgumentException>(() => model.Predict(bad));
    }

    /// <summary>The gamma that comes from the data stays in the model: the options object can be used again.</summary>
    [Fact]
    public void Training_LeavesTheOptionsAlone_SoTheyCanBeSharedAndUsedAgain()
    {
        (Matrix<double> X, Vector<double> Y) Rows(double scale)
        {
            var x = new Matrix<double>(20, 2);
            var y = new Vector<double>(20);
            for (int i = 0; i < 20; i++)
            {
                (x[i, 0], x[i, 1]) = (scale * Math.Sin(i), scale * Math.Cos(2.0 * i));
                y[i] = Math.Sin(i) + 0.5 * Math.Cos(2.0 * i);
            }

            return (x, y);
        }

        var (first, second) = (Rows(1.0), Rows(10.0));
        var fresh = new SupportVectorRegression<double>(new SupportVectorRegressionOptions());
        fresh.Train(second.X, second.Y);
        double[] expected = fresh.Predict(second.X).ToArray();

        var options = new SupportVectorRegressionOptions();
        string[] before = Snapshot(options);
        var again = new SupportVectorRegression<double>(options);
        again.Train(first.X, first.Y);
        again.Train(second.X, second.Y);
        var sharing = new SupportVectorRegression<double>(options);
        sharing.Train(second.X, second.Y);

        Assert.Equal(expected, again.Predict(second.X).ToArray());
        Assert.Equal(expected, sharing.Predict(second.X).ToArray());
        Assert.Equal(before, Snapshot(options));
    }

    // Every option that can be read, as text.
    private static string[] Snapshot(object options)
        => options.GetType().GetProperties().Where(property => property.CanRead && property.GetIndexParameters().Length == 0)
            .Select(property => $"{property.Name}={property.GetValue(options)}").ToArray();
}
