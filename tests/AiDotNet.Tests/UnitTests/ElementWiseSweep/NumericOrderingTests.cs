using System;
using AiDotNet.Helpers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ElementWiseSweep;

/// <summary>
/// The arg-max, arg-min, equality and range scans used by curriculum learning, MMR and the genetic prompt optimizer
/// compare in the numeric type itself. These decimals differ below double precision (both convert to the same
/// double), so a scan over a double image would get each case wrong; the double cases check the ordinary path.
/// </summary>
public class NumericOrderingTests
{
    private const decimal Half = 0.5m;
    private const decimal HalfPlus = 0.5000000000000000000000000001m;

    [Fact]
    public void Decimal_ValuesBelowDoublePrecision_AreDistinctAsDoubles()
    {
        Assert.Equal((double)Half, (double)HalfPlus);
        Assert.NotEqual(Half, HalfPlus);
    }

    [Fact]
    public void IndexOfMax_Decimal_KeepsTheLargerValue()
        => Assert.Equal(1, NumericOrdering.IndexOfMax<decimal>(new[] { Half, HalfPlus }));

    [Fact]
    public void IndexOfMin_Decimal_KeepsTheSmallerValue()
        => Assert.Equal(1, NumericOrdering.IndexOfMin<decimal>(new[] { HalfPlus, Half }));

    [Fact]
    public void IndexOfExtreme_Double_FirstOfTiesWins()
    {
        Assert.Equal(1, NumericOrdering.IndexOfExtreme<double>(new[] { 1.0, 3.0, 3.0, 2.0 }, +1));
        Assert.Equal(0, NumericOrdering.IndexOfExtreme<double>(new[] { 1.0, 3.0, 1.0 }, -1));
        Assert.Equal(-1, NumericOrdering.IndexOfExtreme<double>(Array.Empty<double>(), +1));
    }

    [Fact]
    public void IndexOfFoldMin_Decimal_KeepsTheSmallerLossAndMovesOnTies()
    {
        Assert.Equal(0, NumericOrdering.IndexOfFoldMin<decimal>(new[] { Half, HalfPlus }));
        Assert.Equal(1, NumericOrdering.IndexOfFoldMin<double>(new[] { 2.0, 2.0 }));
    }

    [Fact]
    public void ElementsEqual_Decimal_DetectsDifferencesBelowDoublePrecision()
    {
        Assert.False(NumericOrdering.ElementsEqual<decimal>(new[] { 0m, Half }, new[] { 0m, HalfPlus }));
        Assert.True(NumericOrdering.ElementsEqual<decimal>(new[] { 0m, Half }, new[] { 0m, Half }));
        Assert.False(NumericOrdering.ElementsEqual<double>(new[] { 1.0 }, new[] { 1.0, 2.0 }));
    }

    [Fact]
    public void RequireNonDecreasingWithin_Decimal_RejectsHiddenExcessAndDecrease()
    {
        Assert.Throws<ArgumentException>(() => NumericOrdering.RequireNonDecreasingWithin<decimal>(
            new[] { 1.0000000000000000000000000001m }, 0m, 1m, "range", "order"));
        var decrease = Assert.Throws<ArgumentException>(() => NumericOrdering.RequireNonDecreasingWithin<decimal>(
            new[] { HalfPlus, Half }, 0m, 1m, "range", "order"));
        Assert.Equal("order", decrease.Message);
        NumericOrdering.RequireNonDecreasingWithin<double>(new[] { 0.0, 0.5, 0.5, 1.0 }, 0.0, 1.0, "range", "order");
    }

    [Fact]
    public void IndexOfGreatest_Decimal_KeepsTheHigherScore()
        => Assert.Equal(1, NumericOrdering.IndexOfGreatest<decimal>(new[] { 1m, 1.0000000000000000000000000001m, 0m }));

    [Fact]
    public void IndexOfGreatestAbove_IgnoresValuesAtOrBelowTheFloor()
    {
        Assert.Equal(-1, NumericOrdering.IndexOfGreatestAbove<double>(new[] { 0.0, -1.0 }, 0.0));
        Assert.Equal(2, NumericOrdering.IndexOfGreatestAbove<double>(new[] { double.NaN, 0.2, 0.7, 0.7 }, 0.0));
        Assert.Equal(1, NumericOrdering.IndexOfGreatestAbove<decimal>(new[] { Half, HalfPlus }, 0m));
    }
}
