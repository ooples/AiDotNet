using System;
using System.Linq;
using System.Reflection;
using AiDotNet.CurriculumLearning.DifficultyEstimators;
using AiDotNet.CurriculumLearning.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ElementWiseSweep;

/// <summary>
/// The ensemble difficulty combiners now reduce with engine ops or in double. These compare them with direct double
/// formulas, for float and double.
/// </summary>
public class CurriculumEquivalenceTests
{
    private static readonly double[] Difficulties = { 0.2, 0.9, 0.05, 0.6 };
    private static readonly double[] Weights = { 1.0, 2.0, 0.5, 1.5 };

    [Fact]
    public void EnsembleCombiners_Double_MatchFormulas() => AssertCombiners<double>(v => v, 1e-12);

    [Fact]
    public void EnsembleCombiners_Float_MatchFormulas() => AssertCombiners<float>(v => (float)v, 1e-5);

    private static double Combine<T>(EnsembleDifficultyEstimator<T, Vector<T>, Vector<T>> ensemble, string name, T[] values)
    {
        var method = typeof(EnsembleDifficultyEstimator<T, Vector<T>, Vector<T>>).GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"{name} not found");
        return Convert.ToDouble(method.Invoke(ensemble, new object[] { values }));
    }

    private static void AssertCombiners<T>(Func<double, T> convert, double tolerance)
    {
        var members = Weights.Select(_ => (IDifficultyEstimator<T, Vector<T>, Vector<T>>)new ComplexityBasedDifficultyEstimator<T, Vector<T>, Vector<T>>()).ToArray();
        var ensemble = new EnsembleDifficultyEstimator<T, Vector<T>, Vector<T>>(members, Weights.Select(convert));
        var values = Difficulties.Select(convert).ToArray();
        var d = values.Select(v => Convert.ToDouble(v)).ToArray();
        var w = Weights.Select(v => Convert.ToDouble(convert(v))).ToArray();

        Assert.Equal(d.Zip(w, (a, b) => a * b).Sum() / w.Sum(), Combine(ensemble, "CombineWeightedAverage", values), tolerance);
        Assert.Equal(d.Max(), Combine(ensemble, "CombineMaximum", values), tolerance);
        Assert.Equal(d.Min(), Combine(ensemble, "CombineMinimum", values), tolerance);
        Assert.Equal(Math.Exp(d.Select(v => Math.Log(v)).Average()), Combine(ensemble, "CombineGeometricMean", values), tolerance);
        Assert.Equal(d.Length / d.Sum(v => 1.0 / v), Combine(ensemble, "CombineHarmonicMean", values), tolerance);
    }
}
