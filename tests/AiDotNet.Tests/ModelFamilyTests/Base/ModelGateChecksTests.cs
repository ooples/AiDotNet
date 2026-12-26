using AiDotNet.Models.Options;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>What the model gates accept and how they describe a value.</summary>
public sealed class ModelGateChecksTests
{
    [Theory]
    [InlineData(double.NaN, false)]
    [InlineData(double.NaN, true)]
    [InlineData(double.PositiveInfinity, false)]
    public void EqualAnswersThatAreNotFinite_AreNoAgreement(double answer, bool infinityIsAnAnswer)
        => Assert.Contains("not finite",
            ModelLifecycleGate.Difference<double>(new[] { 1, answer }, new[] { 1, answer }, 0, infinityIsAnAnswer));

    [Fact]
    public void AnInfiniteSurvivalTime_IsAnAnswer()
    {
        double[] times = { 1, double.PositiveInfinity };
        Assert.Null(ModelLifecycleGate.Difference<double>(times, new[] { 1, double.PositiveInfinity }, 0, infinityIsAnAnswer: true));
        // The infinite time is no measure of how much the other one may round.
        string? difference = ModelLifecycleGate.Difference<double>(times, new[] { 2, double.PositiveInfinity }, 0, infinityIsAnAnswer: true);
        Assert.DoesNotContain("rounding", difference, System.StringComparison.OrdinalIgnoreCase);
        Assert.NotNull(ModelLifecycleGate.Difference<double>(times, new double[] { 1, 5 }, 0, infinityIsAnAnswer: true));
    }

    [Theory]
    [InlineData(double.PositiveInfinity, 5)]
    [InlineData(5, double.PositiveInfinity)]
    [InlineData(double.PositiveInfinity, double.NegativeInfinity)]
    public void AnInfiniteTimeThatChanges_IsADifference_WhateverTheTolerance(double before, double after)
    {
        Assert.NotNull(ModelLifecycleGate.Difference<double>(new[] { before }, new[] { after }, 1e-3, infinityIsAnAnswer: true));
        Assert.Null(ModelLifecycleGate.Difference<double>(new[] { before }, new[] { before }, 1e-3, infinityIsAnAnswer: true));
    }

    /// <summary>The name of the array type stayed the same when a value changed, so the list did not see the change.</summary>
    [Fact]
    public void AnArrayOfOwnEnumValues_IsDescribedByItsValues()
        => Assert.Equal("[MaxPool, AvgPool]", TrainingDefaultsGate.Describe(new[] { NHiTSPoolingMode.MaxPool, NHiTSPoolingMode.AvgPool }));
}
