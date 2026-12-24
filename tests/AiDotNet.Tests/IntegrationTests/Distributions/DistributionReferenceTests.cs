using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Distributions;
using AiDotNet.Tensors.Helpers;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Distributions;

/// <summary>The distributions against SciPy (scripts/reference-fixtures/distributions.py).</summary>
public class DistributionReferenceTests
{
    private static readonly Lazy<JsonElement[]> Cases = new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "Distributions", "ReferenceData", "distributions.json")))
        .RootElement.GetProperty("cases").EnumerateArray().ToArray());

    public static IEnumerable<object[]> Places() => Enumerable.Range(0, Cases.Value.Length).Select(i => new object[] { i, Cases.Value[i].GetProperty("name").GetString() ?? string.Empty });

    private static double[] Numbers(JsonElement test, string name) => test.GetProperty(name).EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static IParametricDistribution<T> Create<T>(string name, double[] parameters)
    {
        T[] p = Array.ConvertAll(parameters, MathHelper.GetNumericOperations<T>().FromDouble);
        return name switch
        {
            "Normal" => new NormalDistribution<T>(p[0], p[1]),
            "Laplace" => new LaplaceDistribution<T>(p[0], p[1]),
            "StudentT" => new StudentTDistribution<T>(p[0], p[1], p[2]),
            "LogNormal" => new LogNormalDistribution<T>(p[0], p[1]),
            "Gamma" => new GammaDistribution<T>(p[0], p[1]),
            "Exponential" => new ExponentialDistribution<T>(p[0]),
            "Weibull" => new WeibullDistribution<T>(p[0], p[1]),
            "Beta" => new BetaDistribution<T>(p[0], p[1]),
            "HalfNormal" => new HalfNormalDistribution<T>(p[0]),
            "HalfCauchy" => new HalfCauchyDistribution<T>(p[0]),
            _ => throw new ArgumentException($"The test has no distribution {name}.", nameof(name)),
        };
    }

    private static void Check<T>(JsonElement test, string name, double tolerance)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        IParametricDistribution<T> law = Create<T>(name, Numbers(test, "parameters"));
        void Close(string what, double at, double expected, T actual)
        {
            double value = ops.ToDouble(actual);
            Assert.True(Math.Abs(value - expected) <= tolerance * Math.Max(Math.Abs(expected), what == "log density" ? 1.0 : 1e-30),
                $"{name}<{typeof(T).Name}>: the {what} at {at} is {value} instead of {expected}");
        }

        double[] x = Numbers(test, "x"), pdf = Numbers(test, "pdf"), logPdf = Numbers(test, "logPdf"), cdf = Numbers(test, "cdf");
        for (int i = 0; i < x.Length; i++)
        {
            Close("density", x[i], pdf[i], law.Pdf(ops.FromDouble(x[i])));
            Close("log density", x[i], logPdf[i], law.LogPdf(ops.FromDouble(x[i])));
            Close("share", x[i], cdf[i], law.Cdf(ops.FromDouble(x[i])));
        }

        double[] p = Numbers(test, "p"), quantiles = Numbers(test, "quantiles");
        for (int i = 0; i < p.Length; i++) Close("quantile", p[i], quantiles[i], law.InverseCdf(ops.FromDouble(p[i])));
        if (!test.TryGetProperty("mean", out JsonElement mean)) return;
        Close("mean", 0.0, mean.GetDouble(), law.Mean);
        Close("variance", 0.0, test.GetProperty("variance").GetDouble(), law.Variance);
    }

    [Theory]
    [MemberData(nameof(Places))]
    public void A_distribution_has_the_values_of_SciPy(int place, string name) => Check<double>(Cases.Value[place], name, 1e-9);

    [Theory]
    [InlineData("HalfNormal")]
    [InlineData("HalfCauchy")]
    public void The_half_distributions_work_in_single_precision(string name)
    {
        foreach (JsonElement test in Cases.Value.Where(test => test.GetProperty("name").GetString() == name)) Check<float>(test, name, 1e-4);
    }

    [Theory]
    [InlineData("HalfNormal")]
    [InlineData("HalfCauchy")]
    public void The_half_distributions_keep_their_promises(string name)
    {
        IParametricDistribution<double> law = Create<double>(name, new[] { 1.4 });
        Assert.Equal(0.0, law.Pdf(-0.1));
        Assert.Equal(0.0, law.Cdf(-0.1));
        Assert.Equal(double.MinValue, law.LogPdf(-0.1));
        Assert.Throws<ArgumentOutOfRangeException>(() => law.InverseCdf(double.NaN));
        foreach (double wrong in new[] { 0.0, -1.0, double.NaN, double.PositiveInfinity })
            Assert.Throws<ArgumentOutOfRangeException>(() => Create<double>(name, new[] { wrong }));

        // The slope by the parameter, and the mean of its square, which is the Fisher information.
        const double step = 1e-4;
        foreach (double x in new[] { 0.0, 0.3, 1.4, 6.0 })
        {
            double slope = (Create<double>(name, new[] { 1.4 + step }).LogPdf(x) - Create<double>(name, new[] { 1.4 - step }).LogPdf(x)) / (2.0 * step);
            Assert.Equal(slope, law.GradLogPdf(x)[0], 1e-6);
        }

        const int count = 20000;
        double information = Enumerable.Range(0, count).Average(i => Math.Pow(law.GradLogPdf(law.InverseCdf((i + 0.5) / count))[0], 2));
        Assert.Equal(1.0, information / law.FisherInformation()[0, 0], 1e-2);

        var sampler = Assert.IsAssignableFrom<ISamplingDistribution<double>>(law);
        double[] drawn = sampler.Sample(new Random(5), count).ToArray();
        Assert.True(drawn.Min() >= 0.0);
        foreach (double share in new[] { 0.1, 0.5, 0.9 })
            Assert.InRange(drawn.Count(value => value < law.InverseCdf(share)) / (double)count, share - 0.015, share + 0.015);

        IParametricDistribution<double> copy = law.Clone();
        copy.Parameters = new AiDotNet.Tensors.LinearAlgebra.Vector<double>(new[] { 3.0 });
        Assert.Equal(1.4, law.Parameters[0]);
        Assert.Equal(3.0, copy.Parameters[0]);
    }

    [Fact]
    public void The_fisher_information_uses_the_right_trigamma_function()
    {
        // scipy.special.polygamma(1, x) at 3, at 0.6, and the difference between 2 and 5.5.
        Assert.Equal(0.39493406684822646, new GammaDistribution<double>(3.0, 2.0).FisherInformation()[0, 0], 1e-9);
        Assert.Equal(3.6362096709023586, new GammaDistribution<double>(0.6, 2.0).FisherInformation()[0, 0], 1e-9);
        Assert.Equal(0.44559167985859893, new BetaDistribution<double>(2.0, 3.5).FisherInformation()[0, 0], 1e-9);
    }

    [Fact]
    public void A_half_cauchy_distribution_has_no_mean()
    {
        var law = new HalfCauchyDistribution<double>(1.0);
        Assert.Throws<InvalidOperationException>(() => law.Mean);
        Assert.Throws<InvalidOperationException>(() => law.Variance);
    }
}
