using System;
using System.Linq;
using System.Reflection;
using AiDotNet.PromptEngineering.FewShot;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ElementWiseSweep;

/// <summary>
/// The few-shot selectors' cosine similarity and squared distance are now engine dot products. These compare them
/// with direct double formulas, for float and double.
/// </summary>
public class PromptEngineeringEquivalenceTests
{
    private static readonly double[] A = { 0.5, -1.25, 2.0, 0.0, 3.5 };
    private static readonly double[] B = { -0.75, 0.5, 1.0, 4.0, -2.0 };

    [Fact]
    public void Similarity_Double_MatchesFormula() => AssertSimilarity<double>(v => v, 1e-12);

    [Fact]
    public void Similarity_Float_MatchesFormula() => AssertSimilarity<float>(v => (float)v, 1e-5);

    private static double Call<T>(string name, Vector<T> a, Vector<T> b)
    {
        var method = typeof(FewShotExampleSelectorBase<T>).GetMethod(name, BindingFlags.Static | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"{name} not found");
        return Convert.ToDouble(method.Invoke(null, new object[] { a, b }));
    }

    private static void AssertSimilarity<T>(Func<double, T> convert, double tolerance)
    {
        var a = new Vector<T>(A.Select(convert).ToArray());
        var b = new Vector<T>(B.Select(convert).ToArray());

        double dot = A.Zip(B, (x, y) => x * y).Sum();
        double cosine = dot / (Math.Sqrt(A.Sum(x => x * x)) * Math.Sqrt(B.Sum(x => x * x)));
        double distance = A.Zip(B, (x, y) => (x - y) * (x - y)).Sum();

        Assert.Equal(cosine, Call("CosineSimilarity", a, b), tolerance);
        Assert.Equal(distance, Call("EuclideanDistanceSquared", a, b), tolerance * 10);
        Assert.Equal(0.0, Call("CosineSimilarity", new Vector<T>(0), new Vector<T>(0)));
    }
}
