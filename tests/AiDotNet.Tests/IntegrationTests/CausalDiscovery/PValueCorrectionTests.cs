using System;
using AiDotNet.CausalDiscovery;
using AiDotNet.Evaluation.Options;

using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>Adjusted p-values, compared with values worked out by hand from the definitions.</summary>
public class PValueCorrectionTests
{
    private static readonly double[] PValues = { 0.01, 0.04, 0.03, 0.005 };

    [Theory]
    [InlineData(MultipleTestingCorrectionMethod.None, 0.01, 0.04, 0.03, 0.005)]
    [InlineData(MultipleTestingCorrectionMethod.Bonferroni, 0.04, 0.16, 0.12, 0.02)]
    [InlineData(MultipleTestingCorrectionMethod.BonferroniHolm, 0.03, 0.06, 0.06, 0.02)]
    [InlineData(MultipleTestingCorrectionMethod.BenjaminiHochberg, 0.02, 0.04, 0.04, 0.02)]
    [InlineData(MultipleTestingCorrectionMethod.BenjaminiYekutieli, 0.5 / 12, 1.0 / 12, 1.0 / 12, 0.5 / 12)]
    public void Adjust_MatchesTheDefinition(MultipleTestingCorrectionMethod method, params double[] expected)
    {
        var adjusted = PValueCorrection.Adjust(PValues, method);
        Assert.Equal(expected.Length, adjusted.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], adjusted[i], 12);
    }

    [Theory]
    [InlineData(MultipleTestingCorrectionMethod.Bonferroni)]
    [InlineData(MultipleTestingCorrectionMethod.BonferroniHolm)]
    [InlineData(MultipleTestingCorrectionMethod.BenjaminiHochberg)]
    [InlineData(MultipleTestingCorrectionMethod.BenjaminiYekutieli)]
    public void AMissingPValue_CountsAsATestThatFoundNothing(MultipleTestingCorrectionMethod method)
    {
        var missing = PValueCorrection.Adjust(new[] { 0.01, double.NaN, 0.02 }, method);
        var one = PValueCorrection.Adjust(new[] { 0.01, 1.0, 0.02 }, method);
        Assert.Equal(one, missing);
        Assert.Equal(1.0, missing[1]);
    }

    [Fact]
    public void Adjust_LeavesTheInputAlone_AndAcceptsNoTests()
    {
        var input = (double[])PValues.Clone();
        foreach (MultipleTestingCorrectionMethod method in Enum.GetValues(typeof(MultipleTestingCorrectionMethod)))
        {
            Assert.NotSame(input, PValueCorrection.Adjust(input, method));
            Assert.Equal(PValues, input);
            Assert.Empty(PValueCorrection.Adjust(Array.Empty<double>(), method));
        }
    }

    [Fact]
    public void InvalidInput_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            () => PValueCorrection.Adjust(new[] { 1.5 }, MultipleTestingCorrectionMethod.Bonferroni));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => PValueCorrection.Adjust(PValues, (MultipleTestingCorrectionMethod)99));
    }
}
