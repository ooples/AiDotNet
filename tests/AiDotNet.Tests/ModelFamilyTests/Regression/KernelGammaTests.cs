using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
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
    public void SharedOptions_GiveEveryTrainingItsOwnGamma(string model)
    {
        var (first, second) = (Data(1.0), Data(10.0));
        double[] expected = Fit(model, null, KernelGammaMode.Scale, 10.0);
        var options = NewOptions(model);
        var again = Create(options);
        again.Train(first.X, first.Y);
        again.Train(second.X, second.Y);
        var sharing = Create(options);
        sharing.Train(second.X, second.Y);
        Assert.Equal(expected, again.Predict(second.X).ToArray());
        Assert.Equal(expected, sharing.Predict(second.X).ToArray());
        Assert.Null(options.Gamma);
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
