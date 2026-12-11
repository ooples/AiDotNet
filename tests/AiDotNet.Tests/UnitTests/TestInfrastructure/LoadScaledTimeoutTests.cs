using System;
using AiDotNet.Tests.ModelFamilyTests;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.TestInfrastructure;

/// <summary>
/// Pins the contract of <see cref="LoadScaledTimeout"/>: a scaled timeout is never shorter than its base,
/// never longer than the cap, and the attributes hand xUnit the scaled value. Each run also prints this
/// machine's benchmark time, so a hosted runner's CI log records the speed the reference is meant to match.
/// </summary>
public class LoadScaledTimeoutTests
{
    private readonly ITestOutputHelper _output;

    public LoadScaledTimeoutTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void Calibration_IsReported_AndTheFactorIsAtLeastOne()
    {
        _output.WriteLine(
            $"benchmark unit {LoadScaledTimeout.MeasuredUnitMilliseconds:F2} ms, reference "
            + $"{LoadScaledTimeout.ReferenceUnitMilliseconds:F2} ms, slowdown factor {LoadScaledTimeout.SlowdownFactor:F3}");
        Assert.True(LoadScaledTimeout.SlowdownFactor >= 1.0);
    }

    [Theory]
    [InlineData(30_000)]
    [InlineData(60_000)]
    [InlineData(120_000)]
    [InlineData(180_000)]
    public void Scale_StaysBetweenTheBaseAndTheCap(int baseMilliseconds)
    {
        int scaled = LoadScaledTimeout.Scale(baseMilliseconds);
        Assert.InRange(scaled, baseMilliseconds, LoadScaledTimeout.CapMilliseconds);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(LoadScaledTimeout.CapMilliseconds)]
    [InlineData(300_000)]
    [InlineData(600_000)]
    public void Scale_LeavesNonPositiveAndAboveCapTimeoutsAlone(int baseMilliseconds)
        => Assert.Equal(baseMilliseconds, LoadScaledTimeout.Scale(baseMilliseconds));

    [Fact]
    public void Attributes_SetTheScaledTimeout()
    {
        Assert.Equal(LoadScaledTimeout.Scale(60_000), new ScaledFactAttribute(60_000).Timeout);
        Assert.Equal(LoadScaledTimeout.Scale(60_000),
            new ScaledSkippableFactAttribute { BaseTimeoutMilliseconds = 60_000 }.Timeout);
        Assert.Equal(LoadScaledTimeout.Scale(60_000),
            new ScaledSkippableTheoryAttribute { BaseTimeoutMilliseconds = 60_000 }.Timeout);
    }

    [Fact]
    public void SkippableAttributes_KeepTheSkippingExceptionsConstructor()
    {
        // SkippableFactDiscoverer reads constructor argument 0 as the skipping exception types, so the
        // timeout cannot be a constructor argument on these two.
        foreach (var type in new[] { typeof(ScaledSkippableFactAttribute), typeof(ScaledSkippableTheoryAttribute) })
        {
            var parameters = Assert.Single(type.GetConstructors()).GetParameters();
            Assert.Equal(typeof(Type[]), Assert.Single(parameters).ParameterType);
        }
    }
}
