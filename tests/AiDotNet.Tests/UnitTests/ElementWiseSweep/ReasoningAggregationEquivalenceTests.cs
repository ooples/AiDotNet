using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Reasoning.Aggregation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ElementWiseSweep;

/// <summary>
/// The weighted aggregator now converts the confidence scores once and sums each answer's weight in double. These check
/// it picks the answer with the largest total confidence (case-insensitive, blanks skipped), for float and double.
/// </summary>
public class ReasoningAggregationEquivalenceTests
{
    private static readonly List<string> Answers = new() { "42", " 41", "42 ", "", "41", "forty-two", "41" };
    private static readonly double[] Scores = { 0.4, 0.3, 0.35, 0.9, 0.2, 0.7, 0.3 };

    [Fact]
    public void WeightedAggregator_Double_PicksLargestTotal() => AssertAggregate<double>(v => v);

    [Fact]
    public void WeightedAggregator_Float_PicksLargestTotal() => AssertAggregate<float>(v => (float)v);

    private static void AssertAggregate<T>(Func<double, T> convert)
    {
        var aggregator = new WeightedAggregator<T>();
        var winner = aggregator.Aggregate(Answers, new Vector<T>(Scores.Select(convert).ToArray()));

        // Reference: per-answer totals in the score type, then the largest.
        var totals = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < Answers.Count; i++)
        {
            if (string.IsNullOrWhiteSpace(Answers[i]))
            {
                continue;
            }

            string key = Answers[i].Trim();
            totals[key] = (totals.TryGetValue(key, out var t) ? t : 0.0) + Convert.ToDouble(convert(Scores[i]));
        }

        string expected = totals.OrderByDescending(kvp => kvp.Value).First().Key;
        Assert.Equal(expected, winner);
        Assert.Equal("41", winner);
    }
}
