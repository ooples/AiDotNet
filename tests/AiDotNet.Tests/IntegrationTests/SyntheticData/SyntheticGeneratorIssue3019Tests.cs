using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.SyntheticData;

/// <summary>
/// Issue #3019 items 8-10: the tabular generators' causal SEM, TabLLMGen training and MisGAN's missing values.
/// Expected values come from numpy (numpy.linalg.inv for the SEM) with w(k, a) = a·sin(0.7548776662466927k + 0.3).
/// </summary>
public class SyntheticGeneratorIssue3019Tests
{
    private static double W(int k, double a) => a * Math.Sin(0.7548776662466927 * k + 0.3);

    [Fact(Timeout = 120000)]
    public async Task CausalGan_PropagatesEffectsToEveryDescendant_AsTheLinearSem()
    {
        await Task.Yield();
        const int n = 4;
        var adjacency = new Tensor<double>(new[] { n, n });
        int k = 0;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                adjacency[i, j] = W(100 + k++, 0.8);
        var z = new Tensor<double>(new[] { 2, n });
        for (int i = 0; i < z.Length; i++) z[i] = W(5000 + i, 1.0);

        var x = new CausalGANGenerator<double>().PropagateLinearSem(z, adjacency);

        // numpy: z @ inv(I - W). The one-hop form z(I + W) gave -0.9788 and 0.0740 for row 0's last two entries.
        double[] expected =
        {
            -0.9979039369147973, -0.9856632809782022, -1.0924372190796512, 0.886430800052398,
            0.9983574269027271, 1.069729370208091, 1.2460708625364818, -0.9152338635061863,
        };
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], x[i], 12);
    }
}
