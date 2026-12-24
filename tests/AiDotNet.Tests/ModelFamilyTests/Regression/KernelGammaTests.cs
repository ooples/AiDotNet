using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// The gamma of the kernel regressions: null follows GammaMode, a number is meant literally, and the options stay as they were.
/// kernel-gamma-0.236.1.json holds files written by the published 0.236.1 package and what that version predicted.
/// </summary>
public class KernelGammaTests
{
    private static NonLinearRegressionOptions NewOptions(string model) => model switch
    {
        "rbf" => new RadialBasisFunctionOptions { NumberOfCenters = 5, Seed = 1 },
        "kernelRidge" => new KernelRidgeRegressionOptions { LambdaKRR = 0.1 },
        _ => new SupportVectorRegressionOptions(),
    };

    private static NonLinearRegressionBase<double> Create(NonLinearRegressionOptions options) => options switch
    {
        RadialBasisFunctionOptions rbf => new RadialBasisFunctionRegression<double>(rbf),
        KernelRidgeRegressionOptions ridge => new KernelRidgeRegression<double>(ridge),
        SupportVectorRegressionOptions vectors => new SupportVectorRegression<double>(vectors),
        _ => throw new ArgumentOutOfRangeException(nameof(options)),
    };

    private static (Matrix<double> X, Vector<double> Y) Data(double scale)
    {
        var x = new Matrix<double>(24, 2);
        var y = new Vector<double>(24);
        for (int i = 0; i < 24; i++)
        {
            (x[i, 0], x[i, 1]) = (scale * Math.Sin(i), scale * Math.Cos(1.7 * i));
            y[i] = Math.Sin(i) + 0.5 * Math.Cos(1.7 * i) * Math.Sin(i);
        }

        return (x, y);
    }

    private static double[] Fit(string model, double? gamma, KernelGammaMode mode, double scale)
    {
        var options = NewOptions(model);
        (options.Gamma, options.GammaMode) = (gamma, mode);
        var (x, y) = Data(scale);
        var fitted = Create(options);
        fitted.Train(x, y);
        Assert.Equal(gamma, options.Gamma);
        return fitted.Predict(x).ToArray();
    }

    // As scikit-learn: "scale" is 1 / (columns * variance of all entries), "auto" is 1 / columns.
    [Theory]
    [InlineData("rbf")]
    [InlineData("kernelRidge")]
    [InlineData("svr")]
    public void WithoutAGamma_TheModeChoosesIt_AndANumberIsMeantLiterally(string model)
    {
        var (x, _) = Data(3.0);
        double[] entries = Enumerable.Range(0, 24).SelectMany(i => new[] { x[i, 0], x[i, 1] }).ToArray();
        double mean = entries.Average(), scale = 1.0 / (2.0 * entries.Average(value => (value - mean) * (value - mean)));
        void Same(double[] expected, double[] actual)
        {
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);
        }

        Same(Fit(model, scale, KernelGammaMode.Auto, 3.0), Fit(model, null, KernelGammaMode.Scale, 3.0));
        Same(Fit(model, 0.5, KernelGammaMode.Scale, 3.0), Fit(model, null, KernelGammaMode.Auto, 3.0));
        Assert.NotEqual(Fit(model, null, KernelGammaMode.Scale, 3.0), Fit(model, 1.0, KernelGammaMode.Scale, 3.0));
    }

    [Theory]
    [InlineData("rbf")]
    [InlineData("kernelRidge")]
    [InlineData("svr")]
    public void SharedOptions_GiveEveryTrainingItsOwnGamma_AndStayAsTheyWere(string model)
    {
        static string Values(NonLinearRegressionOptions options) => string.Join("; ", options.GetType().GetProperties()
            .Where(property => property.CanRead && property.GetIndexParameters().Length == 0)
            .OrderBy(property => property.Name, StringComparer.Ordinal)
            .Select(property => $"{property.Name}={property.GetValue(options)}"));

        var (first, second) = (Data(1.0), Data(10.0));
        double[] onFirst = Fit(model, null, KernelGammaMode.Scale, 1.0), onSecond = Fit(model, null, KernelGammaMode.Scale, 10.0);
        var options = NewOptions(model);
        string before = Values(options);
        var again = Create(options);
        again.Train(first.X, first.Y);
        Assert.Equal(before, Values(options));
        Assert.Equal(onFirst, again.Predict(first.X).ToArray());
        var sharing = Create(options);
        sharing.Train(second.X, second.Y);
        Assert.Equal(onSecond, sharing.Predict(second.X).ToArray());
        // The other model's training must not have changed the first one.
        Assert.Equal(onFirst, again.Predict(first.X).ToArray());
        again.Train(second.X, second.Y);
        Assert.Equal(onSecond, again.Predict(second.X).ToArray());
        Assert.Equal(before, Values(options));
    }

    [Fact]
    public void KernelRidge_TellsTheGammaOfItsFit()
    {
        var (x, y) = Data(1.0);
        var model = new KernelRidgeRegression<double>(new KernelRidgeRegressionOptions { GammaMode = KernelGammaMode.Auto });
        Assert.Throws<InvalidOperationException>(() => model.Gamma);
        model.Train(x, y);
        Assert.Equal(0.5, model.Gamma);
        var loaded = new KernelRidgeRegression<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(0.5, loaded.Gamma);
    }

    [Theory]
    [InlineData("rbf", null)]
    [InlineData("rbf", 1.0)]
    [InlineData("kernelRidge", null)]
    [InlineData("kernelRidge", 1.0)]
    [InlineData("svr", null)]
    [InlineData("svr", 1.0)]
    public void ANewFile_KeepsTheOptionAndThePredictions(string model, double? gamma)
    {
        var options = NewOptions(model);
        options.Gamma = gamma;
        var (x, y) = Data(3.0);
        var trained = Create(options);
        trained.Train(x, y);
        double[] expected = trained.Predict(x).ToArray();

        var loaded = Create(NewOptions(model));
        loaded.Deserialize(trained.Serialize());
        foreach (var copy in new[] { loaded, (NonLinearRegressionBase<double>)trained.Clone() })
        {
            Assert.Equal(expected, copy.Predict(x).ToArray());
            Assert.Equal(gamma, Assert.IsAssignableFrom<NonLinearRegressionOptions>(copy.GetOptions()).Gamma);
        }
    }

    // Constant data has no variance: like SVR, every kernel model then takes 1. The last table's variance has no finite reciprocal.
    [Theory]
    [InlineData("rbf", 0.1, 0.0)]
    [InlineData("kernelRidge", 0.1, 0.0)]
    [InlineData("svr", 0.1, 0.0)]
    [InlineData("rbf", 0.0, 1e-160)]
    [InlineData("kernelRidge", 0.0, 1e-160)]
    [InlineData("svr", 0.0, 1e-160)]
    public void ConstantData_GivesAFiniteGamma(string model, double value, double step)
    {
        var x = new Matrix<double>(12, 3);
        var y = new Vector<double>(12);
        for (int i = 0; i < 12; i++)
        {
            y[i] = i % 4;
            for (int j = 0; j < 3; j++) x[i, j] = value + step * (i % 2);
        }

        double[] Predict(double? gamma)
        {
            var options = NewOptions(model);
            options.Gamma = gamma;
            var fitted = Create(options);
            fitted.Train(x, y);
            return fitted.Predict(x).ToArray();
        }

        double[] chosen = Predict(null);
        Assert.All(chosen, prediction => Assert.False(double.IsNaN(prediction) || double.IsInfinity(prediction)));
        Assert.Equal(Predict(1.0), chosen);
    }

    public static IEnumerable<object[]> ScikitCases() => Enumerable.Range(0, 15).Select(i => new object[] { i });

    // kernel_ridge.py: scikit-learn's KernelRidge on y - mean(y), at an explicit gamma, at its own defaults (Auto here) and at ours.
    // No case sets DecompositionType.
    [Theory]
    [MemberData(nameof(ScikitCases))]
    public void KernelRidge_PredictsAsScikitLearn(int index)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Regression", "ReferenceData", "kernel-ridge.json"))));
        var root = document.RootElement;
        Assert.Equal(15, root.GetProperty("cases").GetArrayLength());
        var entry = root.GetProperty("cases")[index];
        string mode = entry.GetProperty("mode").GetString() ?? string.Empty;
        var options = new KernelRidgeRegressionOptions
        {
            KernelType = (KernelType)Enum.Parse(typeof(KernelType), entry.GetProperty("kernel").GetString() ?? string.Empty),
        };
        if (mode != "Scale")
        {
            options.Gamma = mode == "Auto" ? (double?)null : entry.GetProperty("gamma").GetDouble();
            options.GammaMode = KernelGammaMode.Auto;
            options.PolynomialDegree = entry.GetProperty("degree").GetInt32();
            options.Coef0 = entry.GetProperty("coef0").GetDouble();
            options.LambdaKRR = entry.GetProperty("alpha").GetDouble();
        }

        var model = new KernelRidgeRegression<double>(options);
        model.Train(Table(root.GetProperty("x")), Numbers(root.GetProperty("y")));
        Assert.Empty(((ITrainingNoticeSource)model).TrainingNotices);
        double[] expected = entry.GetProperty("predictions").EnumerateArray().Select(v => v.GetDouble()).ToArray();
        double[] actual = model.Predict(Table(root.GetProperty("query"))).ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);
    }

    private static Vector<double> Numbers(JsonElement values) => new(values.EnumerateArray().Select(v => v.GetDouble()).ToArray());

    private static Matrix<double> Table(JsonElement rows)
    {
        double[][] values = rows.EnumerateArray().Select(row => Numbers(row).ToArray()).ToArray();
        var table = new Matrix<double>(values.Length, values[0].Length);
        for (int i = 0; i < values.Length; i++)
            for (int j = 0; j < values[0].Length; j++) table[i, j] = values[i][j];
        return table;
    }

    [Fact]
    public void KernelRidge_WithASingularMatrix_GoesOnWithSvd_AndSaysSo()
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Regression", "ReferenceData", "kernel-ridge.json"))));
        var root = document.RootElement;
        var model = new KernelRidgeRegression<double>(new KernelRidgeRegressionOptions { KernelType = KernelType.Linear, LambdaKRR = 0.0 });
        model.Train(Table(root.GetProperty("x")), Numbers(root.GetProperty("y")));
        double[] expected = Numbers(root.GetProperty("singular")).ToArray(), actual = model.Predict(Table(root.GetProperty("query"))).ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 7);
        string notice = Assert.Single(((ITrainingNoticeSource)model).TrainingNotices);
        Assert.Contains("Svd", notice, StringComparison.Ordinal);
        Assert.Contains("LambdaKRR", notice, StringComparison.Ordinal);
    }

    [Fact]
    public void KernelRidge_KeepsADecompositionThatWasSet_AndNamesTheWayOut()
    {
        var (x, y) = Data(1.0);
        var options = new KernelRidgeRegressionOptions { KernelType = KernelType.Sigmoid, Gamma = 2.0, Coef0 = -1.0, LambdaKRR = 0.01 };
        Assert.Equal(MatrixDecompositionType.Cholesky, options.DecompositionType);
        var chosen = new KernelRidgeRegression<double>(options);
        chosen.Train(x, y);
        double[] expected = chosen.Predict(x).ToArray();

        // Not set stays not set in a saved file, so the loaded model still chooses.
        var loaded = new KernelRidgeRegression<double>();
        loaded.Deserialize(chosen.Serialize());
        loaded.Train(x, y);
        Assert.Equal(expected, loaded.Predict(x).ToArray());

        options.DecompositionType = MatrixDecompositionType.Cholesky;
        var forced = new KernelRidgeRegression<double>(options);
        var error = Assert.Throws<InvalidOperationException>(() => forced.Train(x, y));
        Assert.Contains("DecompositionType", error.Message, StringComparison.Ordinal);
        Assert.Contains("Lu", error.Message, StringComparison.Ordinal);

        // Copies and clones keep the difference between "not set" and an explicit Cholesky.
        foreach (bool set in new[] { false, true })
        {
            var source = new KernelRidgeRegressionOptions();
            if (set) source.DecompositionType = MatrixDecompositionType.Cholesky;
            MatrixDecompositionType? kept = set ? MatrixDecompositionType.Cholesky : null;
            Assert.Equal(kept, ((KernelRidgeRegressionOptions)CloneEngine.CopyConfiguration(source)).ChosenDecomposition);
            var model = new KernelRidgeRegression<double>(source);
            model.Train(x, y);
            var fresh = new KernelRidgeRegression<double>();
            fresh.Deserialize(model.Serialize());
            foreach (var copy in new[] { fresh, (KernelRidgeRegression<double>)model.Clone() })
            {
                Assert.Equal(kept, Assert.IsType<KernelRidgeRegressionOptions>(copy.GetOptions()).ChosenDecomposition);
            }
        }

        // Another choice survives saving too.
        options.DecompositionType = MatrixDecompositionType.Svd;
        var svd = new KernelRidgeRegression<double>(options);
        svd.Train(x, y);
        var reloaded = new KernelRidgeRegression<double>();
        reloaded.Deserialize(svd.Serialize());
        Assert.Equal(MatrixDecompositionType.Svd, Assert.IsType<KernelRidgeRegressionOptions>(reloaded.GetOptions()).DecompositionType);
        double[] bySvd = svd.Predict(x).ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], bySvd[i], 8);
    }

    public static IEnumerable<object[]> OldFiles() => new[]
    {
        new object[] { "rbf", 1.0 }, new object[] { "rbf", 0.3 }, new object[] { "kernelRidge", 1.0 },
        new object[] { "kernelRidge", 0.3 }, new object[] { "kernelRidgePolynomial", 1.0 },
    };

    [Theory]
    [MemberData(nameof(OldFiles))]
    public void AFileOf0236_PredictsAsThatVersionDid_AndItsDefaultGammaBecomesNull(string kind, double gamma)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Regression", "ReferenceData", "kernel-gamma-0.236.1.json"))));
        var entry = document.RootElement.GetProperty("cases").EnumerateArray()
            .Single(item => item.GetProperty("kind").GetString() == kind && item.GetProperty("gamma").GetDouble() == gamma);
        double[] expected = entry.GetProperty("predictions").EnumerateArray().Select(value => value.GetDouble()).ToArray();
        double stored = entry.GetProperty("storedGamma").GetDouble();
        var (x, _) = Data(3.0);

        var model = Create(NewOptions(kind == "rbf" ? "rbf" : "kernelRidge"));
        model.Deserialize(Convert.FromBase64String(entry.GetProperty("file").GetString() ?? string.Empty));
        Assert.Equal(stored == 1.0 ? (double?)null : stored, Assert.IsAssignableFrom<NonLinearRegressionOptions>(model.GetOptions()).Gamma);
        double[] actual = model.Predict(x).ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);

        // An older file cannot say whether its Cholesky was chosen, so a new training may choose.
        if (model.GetOptions() is KernelRidgeRegressionOptions ridge) Assert.Null(ridge.ChosenDecomposition);

        var again = Create(NewOptions(kind == "rbf" ? "rbf" : "kernelRidge"));
        again.Deserialize(model.Serialize());
        Assert.Equal(actual, again.Predict(x).ToArray());
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(-1.0)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void AnUnusableGamma_IsRefused(double gamma)
    {
        var (x, y) = Data(1.0);
        foreach (string model in new[] { "rbf", "kernelRidge", "svr" })
        {
            var options = NewOptions(model);
            options.Gamma = gamma;
            Assert.Throws<InvalidOperationException>(options.Validate);
            Assert.Throws<InvalidOperationException>(() => Create(options).Train(x, y));
        }
    }
}
