using System;
using System.Linq;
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
}
