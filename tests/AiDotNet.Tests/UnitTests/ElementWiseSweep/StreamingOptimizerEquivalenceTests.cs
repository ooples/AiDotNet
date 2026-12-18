using System;
using System.Linq;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ElementWiseSweep;

/// <summary>
/// The full-precision streaming optimizer now converts the parameter and gradient once and writes the parameter back
/// in one copy. These run two Adam steps and compare with the per-element formula, for float and double.
/// </summary>
public class StreamingOptimizerEquivalenceTests
{
    private static readonly double[] Initial = { 0.5, -0.25, 1.5, 0.0, -2.0, 0.75 };
    private static readonly double[] Gradient = { 0.1, -0.3, 0.05, 0.2, -0.01, 0.4 };

    [Fact]
    public void FullPrecisionStreamingAdam_Double_MatchesFormula() => AssertAdam<double>(v => v, 1e-12);

    [Fact]
    public void FullPrecisionStreamingAdam_Float_MatchesFormula() => AssertAdam<float>(v => (float)v, 1e-6);

    private static void AssertAdam<T>(Func<double, T> convert, double tolerance)
    {
        const double lr = 0.01, beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
        var param = new Tensor<T>(Initial.Select(convert).ToArray(), new[] { 2, 3 });
        var grad = new Tensor<T>(Gradient.Select(convert).ToArray(), new[] { 2, 3 });
        using var optimizer = new FullPrecisionStreamingAdam<T>(lr, beta1, beta2, eps);

        // Reference in double from the stored (T-rounded) values.
        var p = Initial.Select(v => Convert.ToDouble(convert(v))).ToArray();
        var g = Gradient.Select(v => Convert.ToDouble(convert(v))).ToArray();
        var m = new double[p.Length];
        var v2 = new double[p.Length];

        for (int step = 1; step <= 2; step++)
        {
            optimizer.BeginStep();
            optimizer.Apply(param, grad);
            for (int i = 0; i < p.Length; i++)
            {
                m[i] = beta1 * m[i] + (1 - beta1) * g[i];
                v2[i] = beta2 * v2[i] + (1 - beta2) * g[i] * g[i];
                double update = lr * (m[i] / (1 - Math.Pow(beta1, step))) / (Math.Sqrt(v2[i] / (1 - Math.Pow(beta2, step))) + eps);
                p[i] = Convert.ToDouble(convert(p[i] - update));
            }
        }

        var actual = param.ToArray();
        for (int i = 0; i < p.Length; i++)
        {
            Assert.Equal(p[i], Convert.ToDouble(actual[i]), tolerance);
        }
    }
}
