using System;
using System.Linq;
using AiDotNet.CausalDiscovery.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>Mean removal and time-shifted surrogates inside each recording.</summary>
public class RecordingTransformsTests
{
    [Fact]
    public void RemoveMeans_UsesEachRecordingsOwnMean()
    {
        // Recordings of 3 and 2 rows; the second variable is constant in each of them.
        double[] table = { 1, 0.1, 2, 0.1, 6, 0.1, 10, 0.7, 20, 0.7 };
        var transforms = new RecordingTransforms(5, new[] { 3, 2 });

        Assert.Equal(new double[] { -2, 0, -1, 0, 3, 0, -5, 0, 5, 0 }, transforms.RemoveMeans(table, 2));
        Assert.Equal(1.0, table[0]);
    }

    [Fact]
    public void RemoveMeans_LeavesMissingValuesOut()
    {
        double[] table = { 1, double.NaN, 3, double.NaN, double.NaN };
        var centred = new RecordingTransforms(5, new[] { 3, 2 }).RemoveMeans(table, 1);
        Assert.Equal(new[] { -1, double.NaN, 1, double.NaN, double.NaN }, centred);
    }

    [Fact]
    public void ShiftInTime_RotatesEveryRecordingByAnAllowedShift()
    {
        double[] series = Enumerable.Range(0, 17).Select(t => (double)t).ToArray();
        var transforms = new RecordingTransforms(17, new[] { 10, 7 });
        var random = new Random(5);
        var shifts = new System.Collections.Generic.HashSet<int>();
        for (int draw = 0; draw < 200; draw++)
        {
            double[] shifted = transforms.ShiftInTime(series, 3, random);
            foreach (var (start, length) in new[] { (0, 10), (10, 7) })
            {
                int shift = Array.IndexOf(shifted, (double)start) - start;
                Assert.InRange(shift, 3, length - 3);
                for (int t = 0; t < length; t++)
                    Assert.Equal(series[start + t], shifted[start + (t + shift) % length]);
                if (length == 10) shifts.Add(shift);
            }
        }

        Assert.Equal(new[] { 3, 4, 5, 6, 7 }, shifts.OrderBy(shift => shift));
    }

    [Fact]
    public void InvalidInput_IsRejected()
    {
        Assert.Throws<ArgumentException>(() => new RecordingTransforms(5, new[] { 3, 3 }));
        Assert.Throws<ArgumentException>(() => new RecordingTransforms(5, new[] { 5, 0 }));
        var transforms = new RecordingTransforms(5, null);
        Assert.Throws<ArgumentException>(() => transforms.RemoveMeans(new double[4], 1));
        Assert.Throws<ArgumentException>(() => transforms.ShiftInTime(new double[5], 3, new Random(1)));
        Assert.Throws<ArgumentOutOfRangeException>(() => transforms.ShiftInTime(new double[5], 0, new Random(1)));
    }
}
