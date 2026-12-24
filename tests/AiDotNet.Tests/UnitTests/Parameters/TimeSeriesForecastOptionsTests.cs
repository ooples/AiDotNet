using System;
using AiDotNet.DecompositionMethods.TimeSeriesDecomposition;
using AiDotNet.Enums.AlgorithmTypes;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Parameters;

public class TimeSeriesForecastOptionsTests
{
    [Fact]
    public void SamplingCopyPreservesTheInheritedSeedAndBothTailSeeds()
    {
        var lower = new ForecastTailOptions { Seed = 17 };
        var upper = new ForecastTailOptions { Seed = 23 };
        var settings = new ForecastSamplingOptions { LowerTail = lower, UpperTail = upper };
        ModelOptions shared = settings;
        shared.Seed = 42;

        var copy = new ForecastSamplingOptions(settings);
        shared.Seed = null;
        lower.Seed = null;
        upper.Seed = null;

        Assert.Equal(42, copy.Seed);
        Assert.Equal(17, copy.LowerTail?.Seed);
        Assert.Equal(23, copy.UpperTail?.Seed);
        Assert.Throws<ArgumentNullException>("other", () => new ForecastSamplingOptions(null!));
        Assert.Throws<ArgumentNullException>("other", () => new ForecastTailOptions(null!));
    }

    [Fact]
    public void ConstantSeriesStillRejectsUndefinedEmdOptions()
    {
        var constant = new Vector<double>(new[] { 4.0, 4.0, 4.0 });
        var options = new EMDDecompositionOptions<double> { Algorithm = (EMDAlgorithmType)(-1) };
        Assert.Throws<ArgumentOutOfRangeException>(nameof(options.Algorithm),
            () => new EMDDecomposition<double>(constant, options));

        options.Algorithm = EMDAlgorithmType.Standard;
        options.Envelope = (EMDEnvelopeType)(-1);
        Assert.Throws<ArgumentOutOfRangeException>(nameof(options.Envelope),
            () => new EMDDecomposition<double>(constant, options));
    }
}
