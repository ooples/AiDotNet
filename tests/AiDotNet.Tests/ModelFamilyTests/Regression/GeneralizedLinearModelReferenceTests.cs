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
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;
using static AiDotNet.Tests.ModelFamilyTests.Regression.BayesianIsotonicReferences;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Poisson, gamma, inverse Gaussian, Tweedie and negative binomial regression against scikit-learn 1.10.0 and statsmodels
/// 0.15.0, with every link, with and without penalty, intercept and row weights. The values come from
/// scripts/reference-fixtures/generalized_linear_models.py.
/// </summary>
public class GeneralizedLinearModelReferenceTests
{
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void UnmarkedPredictionScaleUsesTheImportSetting(bool hasState, bool linear)
    {
        var source = new NegativeBinomialRegression<double>();
        var envelope = Newtonsoft.Json.Linq.JObject.Parse(System.Text.Encoding.UTF8.GetString(source.Serialize()));
        var data = Newtonsoft.Json.Linq.JObject.Parse(System.Text.Encoding.UTF8.GetString(envelope["ModelData"]!.ToObject<byte[]>()!));
        data["Coefficients"] = new Newtonsoft.Json.Linq.JArray(0.0);
        data["Intercept"] = Math.Log(4.0);
        if (hasState) data["DeclaredState"] = System.Convert.ToBase64String(new byte[sizeof(int)]); // zero named entries
        else data.Remove("DeclaredState");
        envelope["ModelData"] = System.Convert.ToBase64String(System.Text.Encoding.UTF8.GetBytes(data.ToString()));
        var loaded = new NegativeBinomialRegression<double>(new NegativeBinomialRegressionOptions<double>
        {
            LegacyLinearPrediction = linear,
        });
        loaded.Deserialize(System.Text.Encoding.UTF8.GetBytes(envelope.ToString()));
        var x = new Matrix<double>(new double[,] { { 0.0 } });
        // Files predating the state block always returned scores. Only an unmarked state block
        // can be ambiguous, and the import setting must never override a saved prediction scale.
        Assert.Equal(!hasState || linear ? Math.Log(4.0) : 4.0, loaded.Predict(x)[0], 10);
        var again = new NegativeBinomialRegression<double>(new NegativeBinomialRegressionOptions<double>
        {
            LegacyLinearPrediction = !linear,
        });
        again.Deserialize(loaded.Serialize());
        Assert.Equal(loaded.Predict(x)[0], again.Predict(x)[0], 10);
    }

    private const double Tolerance = 1e-7;

    private static readonly Lazy<JsonElement> Reference = new(() =>
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            "ModelFamilyTests/Regression/ReferenceData/generalized_linear_models.json")));
        return document.RootElement.Clone();
    });

    private static IEnumerable<JsonElement> Cases(string model)
        => Reference.Value.GetProperty("cases").EnumerateArray().Where(c => c.GetProperty("model").GetString() == model);

    private static double Number(JsonElement c, string name) => c.GetProperty(name).GetDouble();

    private static bool Flag(JsonElement c, string name) => c.GetProperty(name).GetBoolean();

    private static TLink LinkOf<TLink>(JsonElement c) where TLink : struct
        => Enum.TryParse<TLink>(c.GetProperty("link").GetString(), out var link) ? link : throw new InvalidDataException("Unknown link.");

    private static Matrix<T> Convert<T>(Matrix<double> x) where T : struct
    {
        var converted = new Matrix<T>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < x.Columns; j++) converted[i, j] = (T)System.Convert.ChangeType(x[i, j], typeof(T));
        }

        return converted;
    }

    private static Vector<T> Convert<T>(double[] values) where T : struct
        => new(values.Select(v => (T)System.Convert.ChangeType(v, typeof(T))).ToArray());

    private static IRegularization<T, Matrix<T>, Vector<T>>? Penalty<T>(JsonElement c)
    {
        double l1 = Number(c, "l1");
        double l2 = Number(c, "l2");
        if (l1 == 0.0 && l2 == 0.0) return null;
        if (l1 == 0.0) return new L2Regularization<T, Matrix<T>, Vector<T>>(new RegularizationOptions { Strength = l2 });
        return l2 == 0.0
            ? new L1Regularization<T, Matrix<T>, Vector<T>>(new RegularizationOptions { Strength = l1 })
            : new ElasticNetRegularization<T, Matrix<T>, Vector<T>>(
                new RegularizationOptions { Strength = l1 + l2, L1Ratio = l1 / (l1 + l2) });
    }

    private static RegressionBase<T> Create<T>(
        JsonElement c, double tolerance, MatrixDecompositionType decomposition = MatrixDecompositionType.Qr, double? dispersion = null)
    {
        bool intercept = Flag(c, "intercept");
        var penalty = Penalty<T>(c);
        return c.GetProperty("model").GetString() switch
        {
            "Poisson" => new PoissonRegression<T>(
                new() { UseIntercept = intercept, Tolerance = tolerance, DecompositionType = decomposition }, penalty),
            "Gamma" => new GammaRegression<T>(new()
            {
                UseIntercept = intercept, Tolerance = tolerance, DecompositionType = decomposition, Dispersion = dispersion,
                LinkFunction = LinkOf<GammaLinkFunction>(c),
            }, penalty),
            "InverseGaussian" => new InverseGaussianRegression<T>(new()
            {
                UseIntercept = intercept, Tolerance = tolerance, DecompositionType = decomposition, Dispersion = dispersion,
                LinkFunction = LinkOf<InverseGaussianLinkFunction>(c), MaxIterations = 1000,
            }, penalty),
            "Tweedie" => new TweedieRegression<T>(new()
            {
                UseIntercept = intercept, Tolerance = tolerance, DecompositionType = decomposition, Dispersion = dispersion,
                LinkFunction = LinkOf<TweedieLinkFunction>(c), PowerParameter = Number(c, "power"),
            }, penalty),
            "NegativeBinomial" => new NegativeBinomialRegression<T>(new()
            {
                UseIntercept = intercept, Tolerance = tolerance, DecompositionType = decomposition, Dispersion = Optional(c, "alpha"),
            }, penalty),
            var name => throw new InvalidDataException($"Unknown model {name}."),
        };
    }

    private static double DispersionOf<T>(RegressionBase<T> model) => System.Convert.ToDouble(model switch
    {
        GammaRegression<T> gamma => gamma.Dispersion,
        InverseGaussianRegression<T> inverseGaussian => inverseGaussian.Dispersion,
        TweedieRegression<T> tweedie => tweedie.Dispersion,
        NegativeBinomialRegression<T> negativeBinomial => negativeBinomial.Dispersion,
        _ => throw new InvalidDataException("The model has no dispersion."),
    });

    private static void Train<T>(RegressionBase<T> model, JsonElement c) where T : struct
    {
        var x = Convert<T>(Rows(Reference.Value.GetProperty("x")));
        var y = Convert<T>(Numbers(Reference.Value.GetProperty("targets").GetProperty(c.GetProperty("target").GetString() ?? "")));
        if (!Flag(c, "weighted"))
        {
            model.Train(x, y);
            return;
        }

        // statsmodels estimates the dispersion on repeated rows, so whole weights stand for them there.
        bool repeated = c.GetProperty("model").GetString() == "NegativeBinomial" && Optional(c, "alpha") is null;
        model.Train(x, y, Convert<T>(Numbers(Reference.Value.GetProperty(repeated ? "repeats" : "weights"))));
    }

    private static string Name(JsonElement c) => string.Join(", ", c.EnumerateObject()
        .Where(p => p.Name is not ("coefficients" or "interceptValue")).Select(p => $"{p.Name} {p.Value}"));

    private static void Check<T>(RegressionBase<T> model, JsonElement c, double tolerance)
    {
        double[] coefficients = Numbers(c.GetProperty("coefficients"));

        // The features differ by a factor of a thousand in size, so each coefficient counts by its feature's size.
        double[] sizes = { 3.0, 30.0, 0.02 };
        double scale = Math.Abs(Number(c, "interceptValue")) + coefficients.Select((b, j) => Math.Abs(b) * sizes[j]).Sum();
        for (int j = 0; j < coefficients.Length; j++)
        {
            double error = Math.Abs(coefficients[j] - System.Convert.ToDouble(model.Coefficients[j])) * sizes[j];
            Assert.True(error <= tolerance * scale, $"{Name(c)}: coefficient {j} expected {coefficients[j]:R}, got {model.Coefficients[j]}.");
        }

        double intercept = System.Convert.ToDouble(model.Intercept);
        Assert.True(Math.Abs(intercept - Number(c, "interceptValue")) <= tolerance * scale,
            $"{Name(c)}: intercept expected {Number(c, "interceptValue"):R}, got {intercept:R}.");
        if (Optional(c, "dispersion") is { } dispersion)
        {
            double actual = DispersionOf(model);
            Assert.True(Math.Abs(actual - dispersion) <= 10.0 * tolerance * dispersion, $"{Name(c)}: dispersion expected {dispersion:R}, got {actual:R}.");
        }
    }

    [Theory]
    [InlineData("Poisson", 16)]
    [InlineData("Gamma", 20)]
    [InlineData("InverseGaussian", 24)]
    [InlineData("Tweedie", 40)]
    [InlineData("NegativeBinomial", 12)]
    public void Fits_MatchTheOfficialLibraries(string name, int count)
    {
        var cases = Cases(name).ToArray();
        Assert.Equal(count, cases.Length);
        foreach (var c in cases)
        {
            var model = Create<double>(c, 1e-10);
            Train(model, c);
            Check(model, c, Tolerance);
        }
    }

    [Theory]
    [InlineData("Poisson")]
    [InlineData("Gamma")]
    [InlineData("InverseGaussian")]
    [InlineData("Tweedie")]
    [InlineData("NegativeBinomial")]
    public void SinglePrecisionAndDefaultTolerance_MatchToo(string name)
    {
        foreach (var c in Cases(name))
        {
            var model = Create<float>(c, 1e-6);
            Train(model, c);
            Check(model, c, 2e-5);
        }
    }

    [Theory]
    [InlineData(MatrixDecompositionType.Cholesky)]
    [InlineData(MatrixDecompositionType.Lu)]
    [InlineData(MatrixDecompositionType.Svd)]
    public void EveryDecomposition_FindsTheSameFit(MatrixDecompositionType decomposition)
    {
        foreach (string name in new[] { "Poisson", "Gamma", "InverseGaussian", "Tweedie", "NegativeBinomial" })
        {
            foreach (var c in Cases(name).Where(c => c.GetProperty("link").GetString() == "Log"))
            {
                var model = Create<double>(c, 1e-8, decomposition);
                Train(model, c);
                Check(model, c, 1e-6);
            }
        }
    }

    [Theory]
    [InlineData(MatrixDecompositionType.Qr)]
    [InlineData(MatrixDecompositionType.Cholesky)]
    [InlineData(MatrixDecompositionType.Lu)]
    [InlineData(MatrixDecompositionType.Svd)]
    public void DependentColumns_PredictLikeTheIndependentOnes(MatrixDecompositionType decomposition)
    {
        // A size, a category in three dummy columns that add up to the intercept, one of them twice, and a column of zeros.
        const int rows = 60;
        var full = new Matrix<double>(rows, 6);
        var independent = new Matrix<double>(rows, 3);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            int category = i * 7 % 3;
            full[i, 0] = independent[i, 0] = i % 11 / 10.0;
            full[i, 1 + category] = 1.0;
            full[i, 4] = full[i, 1];
            if (category > 0) independent[i, category] = 1.0;
            y[i] = 1.0 + (i * 5 % 13) + 3 * category;
        }

        foreach (string name in new[] { "Poisson", "Gamma", "InverseGaussian", "Tweedie", "NegativeBinomial" })
        {
            var c = Cases(name).First(k => k.GetProperty("link").GetString() == "Log" && Flag(k, "intercept")
                && Number(k, "l1") == 0.0 && Number(k, "l2") == 0.0);
            var expected = Create<double>(c, 1e-10);
            expected.Train(independent, y);
            var model = Create<double>(c, 1e-10, decomposition);
            model.Train(full, y);
            var wanted = expected.Predict(independent);
            var actual = model.Predict(full);
            for (int i = 0; i < rows; i++)
            {
                Assert.True(Math.Abs(actual[i] - wanted[i]) <= 1e-7 * wanted[i], $"{name}, row {i}: expected {wanted[i]:R}, got {actual[i]:R}.");
            }
        }
    }

    [Fact]
    public void AFixedDispersion_IsKept_AndLeavesTheCoefficientsAlone()
    {
        foreach (string name in new[] { "Gamma", "InverseGaussian", "Tweedie" })
        {
            var c = Cases(name).First(c => c.GetProperty("source").GetString() == "statsmodels");
            var estimated = Create<double>(c, 1e-10);
            var given = Create<double>(c, 1e-10, dispersion: 0.25);
            Train(estimated, c);
            Train(given, c);
            Assert.Equal(0.25, DispersionOf(given));
            Assert.Equal(estimated.Coefficients.ToArray(), given.Coefficients.ToArray());
        }

        var wrong = new GammaRegression<double>(new() { Dispersion = 0.0 });
        Assert.Throws<ArgumentOutOfRangeException>(() => wrong.Train(
            new Matrix<double>(new double[,] { { 1.0 }, { 2.0 }, { 4.0 } }), new Vector<double>(new[] { 1.0, 2.0, 3.0 })));
    }

    [Theory]
    [InlineData(-1.0)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void InvalidPenalties_AreRefusedBeforeTheNormalEquations(double value)
    {
        var x = new Matrix<double>(new double[,] { { 1.0 }, { 2.0 } });
        var y = new Vector<double>(new[] { 1.0, 2.0 });
        GeneralizedLinearFit CreateProblem(double l1, double l2) => GeneralizedLinearFit.Create(
            x, y, false, l1, l2, null, MatrixDecompositionType.Cholesky, GeneralizedLinearFamily.Tweedie(1.0), "Poisson");
        Assert.Equal("l1", Assert.Throws<ArgumentOutOfRangeException>(() => CreateProblem(value, 0.0)).ParamName);
        Assert.Equal("l2", Assert.Throws<ArgumentOutOfRangeException>(() => CreateProblem(0.0, value)).ParamName);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CollinearFeatures_RequireAConvergedInnerFit(bool extraPenaltyRows)
    {
        // Starting at (0.9, 0), coordinate descent transfers weight to the almost identical second
        // column. The first 100,000 passes move the predictor by < 0.001 but leave a duality gap.
        var x = new Matrix<double>(new double[,] { { 1.0, 1.0 }, { 0.0, 0.001 } });
        var y = new Vector<double>(new[] { 1.0, 0.001 });
        var family = GeneralizedLinearFamily.Tweedie(0.0);
        var problem = GeneralizedLinearFit.Create(x, y, false, 0.1, 0.0, null, MatrixDecompositionType.Qr, family, "Normal");
        if (extraPenaltyRows) problem.SetQuadraticPenalty(new[] { 0.0, 0.0 });
        var start = new GeneralizedLinearFitResult(new[] { 0.9, 0.0 }, 0.0, new[] { 0.9, 0.0 }, 0, false);
        var fit = problem.Fit(family, GeneralizedLinearLink.Identity, maxIterations: 1, tolerance: 0.001, start: start);
        Assert.InRange(fit.Coefficients[1], 0.09, 0.10);
        Assert.False(fit.Converged);
    }

    [Fact]
    public void BinomialLogLink_WithoutIntercept_StartsInsideTheProbabilityRange()
    {
        var x = new Matrix<double>(new double[,] { { 1.0 }, { 1.0 }, { 1.0 }, { 1.0 } });
        var y = new Vector<double>(new[] { 0.0, 1.0, 1.0, 1.0 });
        var family = GeneralizedLinearFamily.Binomial;
        var problem = GeneralizedLinearFit.Create(x, y, false, 0.0, 0.0, null, MatrixDecompositionType.Qr, family, "Binomial");
        var fit = problem.Fit(family, GeneralizedLinearLink.Log, maxIterations: 50, tolerance: 1e-9);
        Assert.True(fit.Converged);
        Assert.Equal(0.0, fit.Intercept);
        Assert.All(fit.Means, mean => Assert.Equal(0.75, mean, 7));
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(1.0)]
    public void SingleClassBinomialTargets_NameTheCause(double label)
    {
        var x = new Matrix<double>(new double[,] { { 0.0 }, { 1.0 }, { 2.0 }, { 3.0 } });
        var y = new Vector<double>(new[] { label, label, label, label });
        var model = new GeneralizedAdditiveModel<double>(new() { Distribution = AdditiveModelDistribution.Binomial, NumSplines = 4 });
        var error = Assert.Throws<ArgumentException>(() => model.Train(x, y));
        Assert.Contains("Single-class binomial", error.Message);
    }

    [Fact]
    public void CountsThatAreAllZero_PredictZero()
    {
        var x = new Matrix<double>(new double[,] { { 1.0 }, { 2.0 }, { 4.0 } });
        foreach (RegressionBase<double> model in new RegressionBase<double>[]
        {
            new PoissonRegression<double>(), new NegativeBinomialRegression<double>(), new TweedieRegression<double>(),
        })
        {
            model.Train(x, new Vector<double>(3));
            Assert.All(model.Predict(x).ToArray(), prediction => Assert.InRange(prediction, 0.0, 1e-37));
        }
    }

    [Fact]
    public void AGroupWithoutAnyCount_StillGivesAFiniteFit()
    {
        // The second feature marks rows whose counts are all 0: its best coefficient is minus infinity.
        var x = new Matrix<double>(new double[,] { { 1, 0 }, { 2, 0 }, { 3, 0 }, { 4, 0 }, { 1, 1 }, { 3, 1 } });
        var model = new PoissonRegression<double>();
        model.Train(x, new Vector<double>(new double[] { 1, 3, 4, 9, 0, 0 }));
        double[] predictions = model.Predict(x).ToArray();

        // The other rows are fitted as if the group weren't there.
        var alone = new PoissonRegression<double>();
        alone.Train(new Matrix<double>(new double[,] { { 1 }, { 2 }, { 3 }, { 4 } }), new Vector<double>(new double[] { 1, 3, 4, 9 }));
        Assert.Equal(alone.Coefficients[0], model.Coefficients[0], 5);
        Assert.InRange(predictions[4], 0.0, 1e-5);
        Assert.InRange(predictions[5], 0.0, 1e-5);
    }

    [Fact]
    public void ALargePrediction_IsNotCutOff()
    {
        // log(mean) = 2 x, beyond the exp(20) at which predictions used to stop.
        var x = new Matrix<double>(new double[,] { { 0.0 }, { 1.0 }, { 2.0 }, { 3.0 } });
        var y = new Vector<double>(Enumerable.Range(0, 4).Select(i => Math.Exp(2.0 * i)).ToArray());
        var model = new PoissonRegression<double>(new() { Tolerance = 1e-10 });
        model.Train(x, y);
        double prediction = model.Predict(new Matrix<double>(new double[,] { { 15.0 } }))[0];
        Assert.InRange(prediction / Math.Exp(30.0), 1.0 - 1e-6, 1.0 + 1e-6);
    }

    [Fact]
    public void TargetsOutsideTheDistribution_AreRefused()
    {
        var x = new Matrix<double>(new double[,] { { 1.0 }, { 2.0 } });
        var negative = new Vector<double>(new[] { 1.0, -1.0 });
        var zero = new Vector<double>(new[] { 1.0, 0.0 });
        Assert.Contains("PoissonRegression", Assert.Throws<ArgumentException>(() => new PoissonRegression<double>().Train(x, negative)).Message);
        Assert.Throws<ArgumentException>(() => new NegativeBinomialRegression<double>().Train(x, negative));
        Assert.Throws<ArgumentException>(() => new TweedieRegression<double>().Train(x, negative));
        Assert.Throws<ArgumentException>(() => new GammaRegression<double>().Train(x, zero));
        Assert.Throws<ArgumentException>(() => new InverseGaussianRegression<double>().Train(x, zero));
        Assert.Throws<ArgumentException>(() => new TweedieRegression<double>(new() { PowerParameter = 2.0 }).Train(x, zero));
    }
}
