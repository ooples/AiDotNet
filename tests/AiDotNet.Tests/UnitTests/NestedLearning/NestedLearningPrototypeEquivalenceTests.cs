using System;
using System.Linq;
using AiDotNet.NestedLearning;
using AiDotNet.Prototypes;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NestedLearning;

/// <summary>
/// Associative-memory retrieval and association matrices, and the prototype models' flat matrix products, now run on
/// engine ops and bulk conversions. These compare them with direct loops, for float and double.
/// </summary>
public class NestedLearningPrototypeEquivalenceTests
{
    [Fact]
    public void AssociativeMemory_Double_MatchesLoops() => AssertMemory<double>(v => v, 1e-10);

    [Fact]
    public void AssociativeMemory_Float_MatchesLoops() => AssertMemory<float>(v => (float)v, 1e-4);

    [Fact]
    public void PrototypeMath_Double_MatchesLoops() => AssertPrototypeMath<double>(v => v, 1e-12);

    [Fact]
    public void PrototypeMath_Float_MatchesLoops() => AssertPrototypeMath<float>(v => (float)v, 1e-5);

    private static void AssertMemory<T>(Func<double, T> convert, double tolerance)
    {
        const int d = 3;
        var inputs = new[] { new[] { 1.0, 0.0, 0.5 }, new[] { -0.5, 1.0, 0.25 } };
        var targets = new[] { new[] { 0.2, -0.4, 0.6 }, new[] { 1.0, 0.5, -1.0 } };
        var memory = new AssociativeMemory<T>(d, capacity: 10, inverseTemperature: 2.0);
        for (int m = 0; m < inputs.Length; m++)
        {
            memory.Associate(new Vector<T>(inputs[m].Select(convert).ToArray()), new Vector<T>(targets[m].Select(convert).ToArray()));
        }

        // Association matrix: sum over memories of target * input^T.
        var matrix = memory.GetAssociationMatrix();
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j < d; j++)
            {
                double expected = 0;
                for (int m = 0; m < inputs.Length; m++) expected += targets[m][i] * inputs[m][j];
                Assert.Equal(expected, Convert.ToDouble(matrix[i, j]), tolerance);
            }
        }

        // Retrieval: softmax(beta * <input_m, q>) weighted sum of targets.
        var query = new[] { 0.3, 0.7, -0.2 };
        var retrieved = memory.Retrieve(new Vector<T>(query.Select(convert).ToArray()));
        var scores = inputs.Select(input => 2.0 * input.Zip(query, (a, b) => a * b).Sum()).ToArray();
        double max = scores.Max();
        var exps = scores.Select(s => Math.Exp(s - max)).ToArray();
        double total = exps.Sum() + 1e-10;
        for (int i = 0; i < d; i++)
        {
            double expected = 0;
            for (int m = 0; m < inputs.Length; m++) expected += exps[m] / total * targets[m][i];
            Assert.Equal(expected, Convert.ToDouble(retrieved[i]), tolerance);
        }
    }

    private static void AssertPrototypeMath<T>(Func<double, T> convert, double tolerance)
    {
        const int rows = 2, cols = 3;
        var flat = new[] { 1.0, -2.0, 0.5, 3.0, 0.25, -1.5 };
        var x = new[] { 0.5, -1.0, 2.0 };
        var y = new[] { 1.5, -0.5 };
        var matrix = new PrototypeVector<T>(flat.Select(convert).ToArray());

        var mv = PrototypeMath.MatVec(matrix, new PrototypeVector<T>(x.Select(convert).ToArray()), rows, cols);
        var mtv = PrototypeMath.MatTVec(matrix, new PrototypeVector<T>(y.Select(convert).ToArray()), rows, cols);
        for (int r = 0; r < rows; r++)
        {
            double expected = 0;
            for (int c = 0; c < cols; c++) expected += flat[r * cols + c] * x[c];
            Assert.Equal(expected, Convert.ToDouble(mv[r]), tolerance);
        }

        for (int c = 0; c < cols; c++)
        {
            double expected = 0;
            for (int r = 0; r < rows; r++) expected += flat[r * cols + c] * y[r];
            Assert.Equal(expected, Convert.ToDouble(mtv[c]), tolerance);
        }

        var outer = PrototypeMath.OuterProduct(new PrototypeVector<T>(y.Select(convert).ToArray()), new PrototypeVector<T>(x.Select(convert).ToArray()));
        for (int r = 0; r < y.Length; r++)
        {
            for (int c = 0; c < x.Length; c++)
            {
                Assert.Equal(y[r] * x[c], Convert.ToDouble(outer[r * x.Length + c]), tolerance);
            }
        }

        Assert.Equal(flat.Sum(), Convert.ToDouble(PrototypeMath.Sum(matrix)), tolerance);
    }
}
