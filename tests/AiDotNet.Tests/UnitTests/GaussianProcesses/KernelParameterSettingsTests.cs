using System;
using System.Linq;
using AiDotNet.Distributions;
using AiDotNet.GaussianProcesses;
using AiDotNet.Interfaces;
using AiDotNet.Kernels;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.GaussianProcesses;

/// <summary>Fixing and bounding single kernel parameters through the options.</summary>
public class KernelParameterSettingsTests
{
    private static SumKernel<double> Kernel() => new(new MaternKernel<double>(2.5, 0.8), new ExpSineSquaredKernel<double>(24.0, 1.5));

    private static KernelParameter Range(string name, GaussianProcessOptions<double> options)
        => KernelParameterRanges.Of(Kernel(), options).Single(parameter => parameter.Name == name);

    private static GaussianProcessOptions<double> With(string name, KernelParameterSettings settings)
    {
        var options = new GaussianProcessOptions<double>();
        options.KernelParameters[name] = settings;
        return options;
    }

    [Fact]
    public void Without_settings_the_kernel_decides()
    {
        KernelParameter[] ranges = KernelParameterRanges.Of(Kernel(), new GaussianProcessOptions<double>());
        Assert.Equal(new[] { "Kernel1.LengthScale", "Kernel1.Variance", "Kernel2.Period", "Kernel2.LengthScale" }, ranges.Select(range => range.Name));
        Assert.Equal(new[] { true, false, true, true }, ranges.Select(range => range.IsTrainable));
        Assert.All(ranges, range => Assert.Equal((1e-5, 1e5), (range.LowerBound, range.UpperBound)));
        Assert.All(KernelParameterRanges.Of(Kernel(), new GaussianProcessOptions<double> { OptimizeKernel = false }), range => Assert.False(range.IsTrainable));
        Assert.Empty(KernelParameterRanges.Of(new LinearKernel<double>(), new GaussianProcessOptions<double>()));
    }

    [Fact]
    public void A_setting_changes_only_its_parameter()
    {
        Assert.False(Range("Kernel2.Period", With("Kernel2.Period", new KernelParameterSettings { Fixed = true })).IsTrainable);
        Assert.True(Range("Kernel1.LengthScale", With("Kernel2.Period", new KernelParameterSettings { Fixed = true })).IsTrainable);
        Assert.True(Range("Kernel1.Variance", With("Kernel1.Variance", new KernelParameterSettings { Fixed = false })).IsTrainable);

        KernelParameter bounded = Range("Kernel1.LengthScale", With("Kernel1.LengthScale", new KernelParameterSettings { LowerBound = 0.1, UpperBound = 10.0 }));
        Assert.Equal((0.1, 10.0, true), (bounded.LowerBound, bounded.UpperBound, bounded.IsTrainable));
        Assert.Equal(1e5, Range("Kernel1.LengthScale", With("Kernel1.LengthScale", new KernelParameterSettings { LowerBound = 0.1 })).UpperBound);
    }

    [Theory]
    [InlineData(0.0, null)]
    [InlineData(-1.0, null)]
    [InlineData(double.NaN, null)]
    [InlineData(null, double.PositiveInfinity)]
    [InlineData(null, 0.0)]
    [InlineData(2.0, 1.0)]
    [InlineData(1.0, 1.0)]
    public void Bounds_that_cannot_work_are_refused(double? lower, double? upper)
    {
        var options = With("Kernel1.LengthScale", new KernelParameterSettings { LowerBound = lower, UpperBound = upper });
        Assert.Contains("Kernel1.LengthScale", Assert.Throws<ArgumentException>(options.Validate).Message);
    }

    [Fact]
    public void Settings_that_do_not_fit_the_kernel_name_the_parameter()
    {
        static string Error(GaussianProcessOptions<double> options)
            => Assert.Throws<ArgumentException>(() => KernelParameterRanges.Of(Kernel(), options)).Message;

        string outside = Error(With("Kernel1.LengthScale", new KernelParameterSettings { LowerBound = 1.0 }));
        Assert.Contains("Kernel1.LengthScale", outside);
        Assert.Contains("0.8", outside);
        Assert.Contains("Kernel2.Period", Error(With("Period", new KernelParameterSettings { Fixed = true })));
        Assert.Contains("Kernel1.Variance", Error(With("Kernel1.Variance", new KernelParameterSettings { UpperBound = 2.0 })));
        Assert.Contains("fixed", Error(With("Kernel2.Period", new KernelParameterSettings { Fixed = true, LowerBound = 1.0 })));
        var kept = With("Kernel2.Period", new KernelParameterSettings { Fixed = false });
        kept.OptimizeKernel = false;
        Assert.Contains("OptimizeKernel", Error(kept));
    }

    [Fact]
    public void The_noise_has_bounds_too()
    {
        new GaussianProcessOptions<double> { OptimizeNoise = true }.Validate();
        new GaussianProcessOptions<double> { NoiseVariance = 0.0 }.Validate();
        foreach (var options in new[]
        {
            new GaussianProcessOptions<double> { NoiseVariance = -1.0 },
            new GaussianProcessOptions<double> { NoiseVariance = 0.0, OptimizeNoise = true },
            new GaussianProcessOptions<double> { NoiseLowerBound = 0.0 },
            new GaussianProcessOptions<double> { NoiseLowerBound = 2.0, NoiseUpperBound = 1.0 },
            new GaussianProcessOptions<double> { NoiseUpperBound = double.PositiveInfinity },
            new GaussianProcessOptions<double> { NoiseVariances = new Vector<double>(new[] { 0.1, -0.1 }) },
            new GaussianProcessOptions<double> { NoiseVariances = new Vector<double>(new[] { 0.1 }), OptimizeNoise = true },
        })
        {
            Assert.Contains("Noise", Assert.Throws<ArgumentException>(options.Validate).Message);
        }
    }

    [Fact]
    public void A_copy_has_its_own_settings()
    {
        var options = With("Kernel2.Period", new KernelParameterSettings { Fixed = true });
        var copy = new GaussianProcessOptions<double>(options);
        copy.KernelParameters["Kernel2.Period"].Fixed = false;
        Assert.True(options.KernelParameters["Kernel2.Period"].Fixed);
    }

    [Fact]
    public void A_prior_needs_a_learned_parameter_and_a_possible_start()
    {
        static string Error(GaussianProcessOptions<double> options)
            => Assert.Throws<ArgumentException>(() => KernelParameterRanges.Of(Kernel(), options)).Message;

        var prior = new GammaDistribution<double>(3.0, 6.0);
        Assert.True(Range("Kernel1.LengthScale", With("Kernel1.LengthScale", new KernelParameterSettings { Prior = prior })).IsTrainable);
        Assert.True(Range("Kernel1.Variance", With("Kernel1.Variance", new KernelParameterSettings { Prior = prior, Fixed = false })).IsTrainable);

        string kept = Error(With("Kernel1.Variance", new KernelParameterSettings { Prior = prior }));
        Assert.Contains("Kernel1.Variance", kept);
        Assert.Contains("isn't learned", kept);
        Assert.Contains("prior", Error(With("Kernel2.Period", new KernelParameterSettings { Prior = prior, Fixed = true })));
        var off = With("Kernel1.LengthScale", new KernelParameterSettings { Prior = prior });
        off.OptimizeKernel = false;
        Assert.Contains("OptimizeKernel", Error(off));
        Assert.Contains("Kernel2.Period", Error(With("Kernel2.Period", new KernelParameterSettings { Prior = new BetaDistribution<double>(2.0, 2.0) })));

        Assert.Contains("OptimizeNoise", Error(new GaussianProcessOptions<double> { NoisePrior = prior }));
        KernelParameterRanges.Of(Kernel(), new GaussianProcessOptions<double> { NoisePrior = new HalfCauchyDistribution<double>(0.1), OptimizeNoise = true });

        var options = With("Kernel1.LengthScale", new KernelParameterSettings { Prior = prior });
        var copy = Assert.IsType<GammaDistribution<double>>(new GaussianProcessOptions<double>(options).KernelParameters["Kernel1.LengthScale"].Prior);
        Assert.NotSame(prior, copy);
        Assert.Equal(prior.LogPdf(0.7), copy.LogPdf(0.7));
    }

    [Fact]
    public void The_slope_of_a_prior_is_its_derivative()
    {
        foreach (double x in new[] { 1e-6, 0.02, 0.8, 5.0, 300.0 })
        {
            void Check(double expected, IParametricDistribution<double> prior)
                => Assert.Equal(1.0, 1.0 + (ParameterPriors.At(prior, x).Slope - expected) / Math.Max(1.0, Math.Max(1.0 / x, Math.Abs(expected))), 1e-8);

            Check(2.0 / x - 6.0, new GammaDistribution<double>(3.0, 6.0));
            Check(-x / 4.0, new HalfNormalDistribution<double>(2.0));
            Check(-2.0 * x / (4.0 + x * x), new HalfCauchyDistribution<double>(2.0));
            Check(-(1.0 + (Math.Log(x) - 0.5) / 0.64) / x, new LogNormalDistribution<double>(0.5, 0.8));
        }

        Assert.Equal(double.NegativeInfinity, ParameterPriors.At(new BetaDistribution<double>(2.0, 2.0), 1.5).LogDensity);
        Assert.InRange(ParameterPriors.At(new BetaDistribution<double>(2.0, 1.0), 0.9999).Slope, 1.0, 1.0003);
    }
}
