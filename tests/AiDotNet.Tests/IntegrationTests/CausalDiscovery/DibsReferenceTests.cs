using System;
using System.IO;
using System.Linq;
using AiDotNet.CausalDiscovery;
using AiDotNet.CausalDiscovery.Bayesian;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// The parts of DiBS against the authors' implementation (ReferenceData/causal_dibs_reference.json, written by
/// scripts/reference-fixtures/causal_dibs.py).
/// </summary>
public class DibsReferenceTests
{
    private readonly JObject _reference = JObject.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory,
        "IntegrationTests", "CausalDiscovery", "ReferenceData", "causal_dibs_reference.json")));

    private double[] Values(string name) => Values(_reference[name]);

    private static double[] Values(JToken? token) => (token ?? throw new InvalidDataException("Missing reference values."))
        .Select(value => value.Value<double>()).ToArray();

    private static void AssertClose(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.InRange(actual[i] - expected[i], -1e-10 * Math.Max(1, Math.Abs(expected[i])), 1e-10 * Math.Max(1, Math.Abs(expected[i])));
    }

    [Fact]
    public void BgeScore_MatchesTheAuthorsImplementation()
    {
        var score = new BgeScore(new GaussianStatistics(Values("data"), _reference.Value<int>("samples"), _reference.Value<int>("variables")));
        var graphs = _reference["graphs"] ?? throw new InvalidDataException("Missing graphs.");
        AssertClose(Values("logMarginalLikelihood"),
            graphs.Select(graph => score.LogLikelihood(Values(graph).Select(edge => edge != 0).ToArray())).ToArray());
    }

    [Fact]
    public void ParticleRepulsion_MatchesTheAuthorsImplementation()
    {
        double[] kernel = Values("kernel"), particles = Values("particles");
        int count = (int)Math.Sqrt(kernel.Length);
        var repulsion = DiBSAlgorithm<double>.SvgdKernelGradient(new Tensor<double>(kernel, new[] { count, count }),
            new Tensor<double>(particles, new[] { count, particles.Length / count }), _reference.Value<double>("bandwidth"));
        AssertClose(Values("repulsion"), repulsion.ToArray());
    }
}
