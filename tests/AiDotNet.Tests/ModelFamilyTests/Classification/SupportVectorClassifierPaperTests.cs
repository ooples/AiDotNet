using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Classification.Calibration;
using AiDotNet.Classification.Meta;
using AiDotNet.Classification.SVM;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>scikit-learn's answers for SVC and NuSVC, written by scripts/reference-fixtures/svm.py.</summary>
internal static class SvmReference
{
    private static readonly Lazy<JsonElement> File = new(() =>
    {
        using var document = JsonDocument.Parse(System.IO.File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Classification", "ReferenceData", "svm.json"))));
        return document.RootElement.Clone();
    });

    internal static JsonElement Root => File.Value;

    internal static double[] Numbers(JsonElement array) => array.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    internal static Matrix<double> Rows(JsonElement array)
    {
        double[][] rows = array.EnumerateArray().Select(Numbers).ToArray();
        var matrix = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < matrix.Rows; i++)
            for (int j = 0; j < matrix.Columns; j++) matrix[i, j] = rows[i][j];
        return matrix;
    }

    internal static (Matrix<double> X, Vector<double> Y, Matrix<double> Query, Vector<double> Weights) Data(string name)
    {
        var data = Root.GetProperty("datasets").GetProperty(name);
        return (Rows(data.GetProperty("x")), new Vector<double>(Numbers(data.GetProperty("y"))),
            Rows(data.GetProperty("query")), new Vector<double>(Numbers(data.GetProperty("weights"))));
    }

    internal static IEnumerable<object[]> Cases(string model)
        => Root.GetProperty("cases").EnumerateArray().Select((entry, index) => (entry, index))
            .Where(pair => pair.entry.GetProperty("model").GetString() == model)
            .Select(pair => new object[] { pair.index });

    /// <summary>The kernel (x . y + 1)^2 of the precomputed cases.</summary>
    internal static Matrix<double> Kernel(Matrix<double> a, Matrix<double> b)
    {
        var kernel = new Matrix<double>(a.Rows, b.Rows);
        for (int i = 0; i < a.Rows; i++)
            for (int k = 0; k < b.Rows; k++) kernel[i, k] = new OwnKernel().Calculate(a.GetRow(i), b.GetRow(k));
        return kernel;
    }

    internal sealed class OwnKernel : IKernelFunction<double>
    {
        public double Calculate(Vector<double> x1, Vector<double> x2)
        {
            double sum = 1.0;
            for (int j = 0; j < x1.Length; j++) sum += x1[j] * x2[j];
            return sum * sum;
        }
    }

    internal static void Check(int index, Func<SVMOptions<double>, double, SVMBase<double>> create)
    {
        var entry = Root.GetProperty("cases")[index];
        string name = entry.GetProperty("data").GetString() ?? string.Empty;
        string? classWeight = entry.GetProperty("classWeight").GetString();
        bool rest = entry.GetProperty("rest").GetBoolean();
        var (x, y, query, weights) = Data(name);
        var options = new SVMOptions<double>
        {
            C = entry.GetProperty("c").GetDouble(),
            Kernel = (KernelType)Enum.Parse(typeof(KernelType), entry.GetProperty("kernel").GetString() ?? string.Empty),
            Gamma = entry.GetProperty("gamma").ValueKind == JsonValueKind.Null ? null : entry.GetProperty("gamma").GetDouble(),
            Degree = entry.GetProperty("degree").GetInt32(),
            Coef0 = entry.GetProperty("coef0").GetDouble(),
            Tolerance = 1e-10,
            OneVsRest = rest,
        };
        if (classWeight == "balanced") options.ClassWeightMode = ClassWeightMode.Balanced;
        if (classWeight == "custom")
        {
            options.ClassWeightMode = ClassWeightMode.Custom;
            options.ClassWeights = Root.GetProperty("classWeights").GetProperty(name).EnumerateArray()
                .ToDictionary(pair => pair[0].GetDouble(), pair => pair[1].GetDouble());
        }

        if (options.Kernel == KernelType.Precomputed) (x, query) = (Kernel(x, x), Kernel(query, x));
        var expected = Rows(entry.GetProperty("decision"));
        double[] labels = Numbers(entry.GetProperty("labels"));
        foreach (bool breakTies in new[] { false, true })
        {
            options.BreakTies = breakTies;
            var model = create(options, entry.GetProperty("nu").GetDouble());
            if (entry.GetProperty("weighted").GetBoolean()) model.Train(x, y, weights);
            else model.Train(x, y);

            Assert.True(model.Converged, model.StopMessage);
            Close(expected, model.DecisionFunction(query), 1e-5);
            if (!rest) Assert.Equal(entry.GetProperty("support").GetInt32(), model.NSupportVectors);
            Assert.Equal(breakTies && !rest ? Numbers(entry.GetProperty("labelsBreakTies")) : labels, model.Predict(query).ToArray());
        }
    }

    internal static void Close(Matrix<double> expected, Matrix<double> actual, double tolerance)
    {
        Assert.Equal((expected.Rows, expected.Columns), (actual.Rows, actual.Columns));
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                Assert.True(Math.Abs(expected[i, j] - actual[i, j]) <= tolerance,
                    $"Row {i}, column {j}: expected {expected[i, j]:R}, got {actual[i, j]:R}.");
            }
        }
    }

    internal static byte[] OldFile(string model)
        => Convert.FromBase64String((string?)JObject.Parse(System.IO.File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Classification", "ReferenceData", "svm-0.236.1.json"))))[model] ?? string.Empty);
}

/// <summary>
/// The soft-margin support vector machine of Boser, Guyon and Vapnik (1992) and Cortes and Vapnik (1995), checked against
/// scikit-learn's SVC.
/// </summary>
public class SupportVectorClassifierPaperTests
{
    public static IEnumerable<object[]> Cases() => SvmReference.Cases("C");

    [Theory]
    [MemberData(nameof(Cases))]
    public void Decisions_SupportVectorsAndLabels_MatchScikitLearn(int index)
        => SvmReference.Check(index, (options, _) => new SupportVectorClassifier<double>(options));

    [Fact]
    public void Defaults_AreScikitLearns()
    {
        var options = new SVMOptions<double>();
        Assert.Equal(1.0, options.C);
        Assert.Equal(KernelType.RBF, options.Kernel);
        Assert.Null(options.Gamma);
        Assert.Equal(3, options.Degree);
        Assert.Equal(0.0, options.Coef0);
        Assert.Equal(1e-3, options.Tolerance);
        Assert.Equal(-1, options.MaxIterations);
        Assert.True(options.Shrinking);
        Assert.Equal(200.0, options.CacheSize);
        Assert.False(options.Probability);
        Assert.False(options.BreakTies);
        Assert.False(options.OneVsRest);
        Assert.Equal(ClassWeightMode.None, options.ClassWeightMode);
        Assert.Null(options.ClassWeights);
        Assert.Null(options.CustomKernel);
    }

    [Fact]
    public void TheCoupling_SolvesTheEquationsOfWuLinAndWeng()
    {
        foreach (var entry in SvmReference.Root.GetProperty("coupling").EnumerateArray())
        {
            double[] pairs = SvmReference.Numbers(entry.GetProperty("pairs"));
            // Decisions whose sigmoid with slope -1 gives the pairwise probabilities.
            double[] decisions = pairs.Select(p => Math.Log(p / (1.0 - p))).ToArray();
            double[] actual = KernelClassifierFit.Probabilities(
                decisions, 1, entry.GetProperty("classes").GetInt32(), false, pairs.Select(_ => -1.0).ToArray(), new double[pairs.Length]);
            double[] expected = SvmReference.Numbers(entry.GetProperty("expected"));
            for (int c = 0; c < expected.Length; c++) Assert.Equal(expected[c], actual[c], 9);
        }
    }

    [Fact]
    public void TheSigmoid_MeetsPlattsOptimalityConditions()
    {
        double[] decisions = { -2.1, -1.3, -0.4, 0.2, -0.1, 0.6, 1.1, 1.9, 0.3, -0.7 };
        bool[] positive = { false, false, false, false, true, true, true, true, false, true };
        var (slope, offset) = KernelClassifierFit.FitSigmoid(decisions, positive);

        // Five of each class: the softened targets are 6/7 and 1/7, and the residuals are orthogonal to (decision, 1).
        double first = 0.0, second = 0.0;
        for (int i = 0; i < decisions.Length; i++)
        {
            double residual = 1.0 / (1.0 + Math.Exp(slope * decisions[i] + offset)) - (positive[i] ? 6.0 : 1.0) / 7.0;
            first += residual * decisions[i];
            second += residual;
        }

        Assert.True(slope < 0.0);
        Assert.Equal(0.0, first, 7);
        Assert.Equal(0.0, second, 7);
    }

    [Theory]
    [InlineData("two")]
    [InlineData("three")]
    public void Probabilities_AverageToScikitLearns(string name)
    {
        // Both draw their folds at random, so the averages over many seeds are compared: 400 there, 200 here.
        const int Seeds = 200;
        var (x, y, query, _) = SvmReference.Data(name);
        var entry = SvmReference.Root.GetProperty("probabilities").GetProperty(name);
        var mean = SvmReference.Rows(entry.GetProperty("mean"));
        var deviation = SvmReference.Rows(entry.GetProperty("deviation"));
        var sum = new double[query.Rows, mean.Columns];
        for (int seed = 0; seed < Seeds; seed++)
        {
            var model = new SupportVectorClassifier<double>(new SVMOptions<double> { Probability = true, Seed = seed, Tolerance = 1e-6 });
            model.Train(x, y);
            var probabilities = model.PredictProbabilities(query);
            for (int i = 0; i < query.Rows; i++)
            {
                double total = 0.0;
                for (int c = 0; c < mean.Columns; c++)
                {
                    sum[i, c] += probabilities[i, c] / Seeds;
                    total += probabilities[i, c];
                }

                Assert.Equal(1.0, total, 9);
            }
        }

        double error = 4.0 * Math.Sqrt(1.0 / 400 + 1.0 / Seeds);
        for (int i = 0; i < query.Rows; i++)
            for (int c = 0; c < mean.Columns; c++)
                Assert.True(Math.Abs(sum[i, c] - mean[i, c]) <= error * deviation[i, c],
                    $"Row {i}, class {c}: {sum[i, c]} against {mean[i, c]} with spread {deviation[i, c]}.");
    }

    [Fact]
    public void Probabilities_NeedTheOption_AndRecordTheirSeed()
    {
        var (x, y, query, _) = SvmReference.Data("three");
        var without = new SupportVectorClassifier<double>();
        without.Train(x, y);
        var error = Assert.Throws<InvalidOperationException>(() => without.PredictProbabilities(query));
        Assert.Contains("Probability", error.Message, StringComparison.Ordinal);

        var options = new SVMOptions<double> { Probability = true };
        var model = new SupportVectorClassifier<double>(options);
        model.Train(x, y);
        Assert.NotNull(options.Seed);
        var again = new SupportVectorClassifier<double>(new SVMOptions<double> { Probability = true, Seed = options.Seed });
        again.Train(x, y);
        SvmReference.Close(model.PredictProbabilities(query), again.PredictProbabilities(query), 0.0);

        var folds = new SupportVectorClassifier<double>(
            new SVMOptions<double> { Probability = true, Seed = options.Seed, CalibrationFolds = 10 });
        folds.Train(x, y);
        Assert.NotEqual(model.PredictProbabilities(query)[0, 0], folds.PredictProbabilities(query)[0, 0]);
    }

    [Fact]
    public void DecisionThreshold_MovesTheLineBetweenTwoClasses()
    {
        var (x, y, query, _) = SvmReference.Data("two");
        var options = new SVMOptions<double> { Probability = true, Seed = 3, DecisionThreshold = 0.2 };
        var model = new SupportVectorClassifier<double>(options);
        model.Train(x, y);
        var probabilities = model.PredictProbabilities(query);
        double[] expected = Enumerable.Range(0, query.Rows).Select(i => probabilities[i, 1] >= 0.2 ? 4.0 : -1.0).ToArray();
        Assert.Equal(expected, model.Predict(query).ToArray());

        var (three, labels, _, _) = SvmReference.Data("three");
        Assert.Throws<InvalidOperationException>(() => new SupportVectorClassifier<double>(options).Train(three, labels));
        options.Probability = false;
        Assert.Throws<InvalidOperationException>(() => new SupportVectorClassifier<double>(options).Train(x, y));
    }

    [Fact]
    public void AKernelOfYourOwn_EqualsThePrecomputedOne()
    {
        var (x, y, query, _) = SvmReference.Data("three");
        var options = new SVMOptions<double> { CustomKernel = new SvmReference.OwnKernel(), Tolerance = 1e-10 };
        var own = new SupportVectorClassifier<double>(options);
        own.Train(x, y);
        var precomputed = new SupportVectorClassifier<double>(
            new SVMOptions<double> { Kernel = KernelType.Precomputed, Tolerance = 1e-10 });
        precomputed.Train(SvmReference.Kernel(x, x), y);
        var expected = precomputed.DecisionFunction(SvmReference.Kernel(query, x));
        SvmReference.Close(expected, own.DecisionFunction(query), 1e-9);
        SvmReference.Close(expected, ((SupportVectorClassifier<double>)own.Clone()).DecisionFunction(query), 1e-9);

        var loaded = new SupportVectorClassifier<double>(options);
        loaded.Deserialize(own.Serialize());
        SvmReference.Close(expected, loaded.DecisionFunction(query), 1e-9);
        var bare = new SupportVectorClassifier<double>();
        bare.Deserialize(own.Serialize());
        Assert.Throws<InvalidOperationException>(() => bare.Predict(query));
    }

    [Fact]
    public void TheLaplacianKernel_EqualsItsPrecomputedMatrix()
    {
        var (x, y, query, _) = SvmReference.Data("two");
        Matrix<double> Laplacian(Matrix<double> a)
        {
            var kernel = new Matrix<double>(a.Rows, x.Rows);
            for (int i = 0; i < a.Rows; i++)
                for (int k = 0; k < x.Rows; k++)
                    kernel[i, k] = Math.Exp(-0.3 * Enumerable.Range(0, x.Columns).Sum(j => Math.Abs(a[i, j] - x[k, j])));
            return kernel;
        }

        var model = new SupportVectorClassifier<double>(
            new SVMOptions<double> { Kernel = KernelType.Laplacian, Gamma = 0.3, Tolerance = 1e-10 });
        model.Train(x, y);
        var precomputed = new SupportVectorClassifier<double>(
            new SVMOptions<double> { Kernel = KernelType.Precomputed, Tolerance = 1e-10 });
        precomputed.Train(Laplacian(x), y);
        SvmReference.Close(precomputed.DecisionFunction(Laplacian(query)), model.DecisionFunction(query), 1e-9);
    }

    [Theory]
    [InlineData("two", KernelType.RBF, false)]
    [InlineData("three", KernelType.Polynomial, false)]
    [InlineData("five", KernelType.Sigmoid, true)]
    [InlineData("three", KernelType.Precomputed, false)]
    public void ALoadedModel_NeedsNoOptionsToPredictTheSame(string name, KernelType kernel, bool rest)
    {
        var (x, y, query, _) = SvmReference.Data(name);
        if (kernel == KernelType.Precomputed) (x, query) = (SvmReference.Kernel(x, x), SvmReference.Kernel(query, x));
        var model = new SupportVectorClassifier<double>(new SVMOptions<double>
        {
            Kernel = kernel, Gamma = 0.2, Coef0 = 0.5, Degree = 2, OneVsRest = rest, BreakTies = true, Probability = true, Seed = 5,
        });
        model.Train(x, y);
        var loaded = new SupportVectorClassifier<double>();
        loaded.Deserialize(model.Serialize());
        foreach (var copy in new[] { loaded, (SupportVectorClassifier<double>)model.Clone() })
        {
            Assert.Equal(model.Predict(query).ToArray(), copy.Predict(query).ToArray());
            SvmReference.Close(model.DecisionFunction(query), copy.DecisionFunction(query), 0.0);
            SvmReference.Close(model.PredictProbabilities(query), copy.PredictProbabilities(query), 0.0);
            Assert.Equal(model.NSupportVectors, copy.NSupportVectors);
        }
    }

    [Fact]
    public void TheBuilder_TrainsSavesAndLoadsTheSameModel()
    {
        var (x, y, query, _) = SvmReference.Data("three");
        var direct = new SupportVectorClassifier<double>(new SVMOptions<double> { Tolerance = 1e-10 });
        direct.Train(x, y);
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new SupportVectorClassifier<double>(new SVMOptions<double> { Tolerance = 1e-10 }))
            .Build(x, y);
        var restored = new AiModelResult<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(result.Serialize());
        Assert.Equal(direct.Predict(query).ToArray(), result.Predict(query).ToArray());
        Assert.Equal(direct.Predict(query).ToArray(), restored.Predict(query).ToArray());
    }

    [Fact]
    public void AFileOfAnOlderVersion_IsRefused()
        => Assert.Throws<InvalidDataException>(
            () => new SupportVectorClassifier<double>().Deserialize(SvmReference.OldFile("SupportVectorClassifier")));

    [Fact]
    public void TheReport_CountsStepsAndTellsWhyTrainingStopped()
    {
        var (x, y, query, _) = SvmReference.Data("two");
        var limited = new SupportVectorClassifier<double>(new SVMOptions<double> { MaxIterations = 5 });
        limited.Train(x, y);
        Assert.Equal(5, limited.IterationCount);
        Assert.False(limited.Converged);
        Assert.Equal(SolverStopReason.IterationLimit, limited.StopReason);
        Assert.Contains("MaxIterations", limited.StopMessage, StringComparison.Ordinal);

        var seen = new List<double>();
        var watched = new SupportVectorClassifier<double>(new SVMOptions<double> { Tolerance = 1e-10 })
        {
            TrainingEpochCallback = progress =>
            {
                Assert.Equal(seen.Count, progress.Epoch);
                seen.Add(progress.Loss);
                return true;
            },
        };
        watched.Train(x, y);
        double[] history = watched.ObjectiveHistory?.ToArray() ?? Array.Empty<double>();
        Assert.Equal(history.Skip(1), seen);
        Assert.Equal(0.0, history[0]);
        for (int i = 1; i < history.Length; i++) Assert.True(history[i] <= history[i - 1]);

        var stopped = new SupportVectorClassifier<double>(new SVMOptions<double> { Tolerance = 1e-10 })
        {
            TrainingEpochCallback = _ => false,
        };
        stopped.Train(x, y);
        Assert.Equal(SolverStopReason.StoppedByCallback, stopped.StopReason);
        Assert.False(stopped.Converged);
        Assert.Equal(query.Rows, stopped.Predict(query).Length);
    }

    [Fact]
    public void ClassifiersBuiltOnIt_WorkWithoutProbabilities()
    {
        var (x, y, query, _) = SvmReference.Data("two");
        var svm = new SupportVectorClassifier<double>();
        svm.Train(x, y);
        double[] expected = svm.Predict(query).ToArray();

        var zeroOne = new Vector<double>(y.ToArray().Select(label => label > 0.0 ? 1.0 : 0.0).ToArray());
        double[] zeroOneExpected = expected.Select(label => label > 0.0 ? 1.0 : 0.0).ToArray();
        var rest = new OneVsRestClassifier<double>(() => new SupportVectorClassifier<double>());
        rest.Train(x, zeroOne);
        Assert.Equal(zeroOneExpected, rest.Predict(query).ToArray());

        var voting = new VotingClassifier<double>(new IClassifier<double>[] { new SupportVectorClassifier<double>() });
        voting.Train(x, zeroOne);
        Assert.Equal(zeroOneExpected, voting.Predict(query).ToArray());

        var calibrated = new CalibratedClassifier<double>(new SupportVectorClassifier<double>());
        calibrated.Train(x, zeroOne);
        var probabilities = calibrated.PredictProbabilities(query);
        for (int i = 0; i < query.Rows; i++) Assert.Equal(1.0, probabilities[i, 0] + probabilities[i, 1], 9);
    }

    [Fact]
    public void BadInput_IsRefused()
    {
        var (x, y, query, weights) = SvmReference.Data("two");
        void Refuses<TError>(SVMOptions<double> options) where TError : Exception
            => Assert.Throws<TError>(() => new SupportVectorClassifier<double>(options).Train(x, y));

        Refuses<InvalidOperationException>(new SVMOptions<double> { C = 0.0 });
        Refuses<InvalidOperationException>(new SVMOptions<double> { Gamma = -1.0 });
        Refuses<InvalidOperationException>(new SVMOptions<double> { Tolerance = 0.0 });
        Refuses<InvalidOperationException>(new SVMOptions<double> { MaxIterations = 0 });
        Refuses<InvalidOperationException>(new SVMOptions<double> { CalibrationFolds = 1 });
        Refuses<InvalidOperationException>(new SVMOptions<double> { DecisionThreshold = 1.5, Probability = true });
        Refuses<ArgumentException>(new SVMOptions<double> { Kernel = KernelType.Precomputed });

        var model = new SupportVectorClassifier<double>();
        Assert.Throws<ArgumentException>(() => model.Train(x, new Vector<double>(x.Rows)));
        Assert.Throws<ArgumentException>(() => model.Train(x, y, new Vector<double>(x.Rows)));
        var oneClass = new Vector<double>(y.ToArray().Select(label => label > 0.0 ? 1.0 : 0.0).ToArray());
        Assert.Throws<ArgumentException>(() => model.Train(x, y, oneClass));
        weights[1] = -1.0;
        Assert.Throws<ArgumentException>(() => model.Train(x, y, weights));
        model.Train(x, y);
        Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(2, x.Columns + 1)));
        query[0, 0] = double.NaN;
        Assert.Throws<ArgumentException>(() => model.Predict(query));
        x[0, 0] = double.PositiveInfinity;
        Assert.Throws<ArgumentException>(() => model.Train(x, y));
    }
}

/// <summary>
/// The nu formulation of Schoelkopf, Smola, Williamson and Bartlett (2000), checked against scikit-learn's NuSVC.
/// </summary>
/// <remarks>
/// scikit-learn's NuSVC ignores its class_weight. Class weights work here, and are checked against NuSVC with the products of
/// class and row weights given as row weights.
/// </remarks>
public class NuSupportVectorClassifierPaperTests
{
    public static IEnumerable<object[]> Cases() => SvmReference.Cases("Nu");

    [Theory]
    [MemberData(nameof(Cases))]
    public void Decisions_SupportVectorsAndLabels_MatchScikitLearn(int index)
        => SvmReference.Check(index, (options, nu) => new NuSupportVectorClassifier<double>(options, nu));

    [Theory]
    [InlineData(0.3)]
    [InlineData(0.6)]
    [InlineData(0.9)]
    public void Nu_BoundsMarginErrorsAndSupportVectors(double nu)
    {
        // Proposition 5 of the paper: nu is at least the share of margin errors and at most that of support vectors.
        var (x, y, _, _) = SvmReference.Data("two");
        var model = new NuSupportVectorClassifier<double>(new SVMOptions<double> { Tolerance = 1e-10 }, nu);
        model.Train(x, y);
        var decision = model.DecisionFunction(x);
        double errors = Enumerable.Range(0, x.Rows).Count(i => (y[i] > 0.0 ? decision[i, 0] : -decision[i, 0]) < 1.0 - 1e-6);
        Assert.True(errors / x.Rows <= nu, $"{errors} margin errors of {x.Rows} for nu {nu}.");
        Assert.True((double)model.NSupportVectors / x.Rows >= nu, $"{model.NSupportVectors} support vectors of {x.Rows} for nu {nu}.");
    }

    [Fact]
    public void OnlyTheRatiosOfTheWeightsMatter()
    {
        var (x, y, query, weights) = SvmReference.Data("three");
        var model = new NuSupportVectorClassifier<double>(new SVMOptions<double> { Tolerance = 1e-10 }, 0.3);
        model.Train(x, y, weights);
        var scaled = new NuSupportVectorClassifier<double>(new SVMOptions<double> { Tolerance = 1e-10 }, 0.3);
        scaled.Train(x, y, new Vector<double>(weights.ToArray().Select(weight => 4.0 * weight).ToArray()));
        SvmReference.Close(model.DecisionFunction(query), scaled.DecisionFunction(query), 1e-5);
    }

    [Fact]
    public void ALoadedOrClonedModel_PredictsTheSame()
    {
        var (x, y, query, _) = SvmReference.Data("three");
        var model = new NuSupportVectorClassifier<double>(new SVMOptions<double> { Probability = true, Seed = 2 }, 0.3);
        model.Train(x, y);
        var loaded = new NuSupportVectorClassifier<double>();
        loaded.Deserialize(model.Serialize());
        foreach (var copy in new[] { loaded, (NuSupportVectorClassifier<double>)model.Clone() })
        {
            SvmReference.Close(model.DecisionFunction(query), copy.DecisionFunction(query), 0.0);
            SvmReference.Close(model.PredictProbabilities(query), copy.PredictProbabilities(query), 0.0);
        }
    }

    [Fact]
    public void AFileOfAnOlderVersion_IsRefused()
        => Assert.Throws<InvalidDataException>(
            () => new NuSupportVectorClassifier<double>().Deserialize(SvmReference.OldFile("NuSupportVectorClassifier")));
}
