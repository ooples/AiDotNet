using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CausalDiscovery.DeepLearning;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>CausalVAE against the authors' layers, from scripts/reference-fixtures/causal_vae.py.</summary>
public class CausalVaeReferenceTests
{
    [Fact(Timeout = 120000)]
    public async Task CausalVae_HasTheLossAndTheGradientsOfTheAuthorsLayers()
    {
        await Task.Yield();
        var fixture = JObject.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "IntegrationTests",
            "CausalDiscovery", "ReferenceData", "causal_vae_reference.json")));
        double[] Values(string name) => fixture[name]?.ToObject<double[]>() ?? throw new InvalidDataException(name);
        double[][] Lists(string name) => fixture[name]?.ToObject<double[][]>() ?? throw new InvalidDataException(name);

        var rows = Values("rows");
        var model = new CausalVaeModel(3, 5, new Random(1));
        var parameters = Lists("parameters");
        Assert.Equal(parameters.Length, model.Parameters.Count);
        for (int p = 0; p < parameters.Length; p++)
        {
            Assert.Equal(parameters[p].Length, model.Parameters[p].Length);
            model.Parameters[p] = new Tensor<double>(parameters[p], model.Parameters[p].Shape.ToArray());
        }

        int n = rows.Length / 3;
        var (loss, gradients) = model.LossAndGradients(
            new Tensor<double>(rows, new[] { n, 3 }), new Tensor<double>(Values("noise"), new[] { n, 3, 4 }));
        Assert.Equal((double)(fixture["loss"] ?? double.NaN), loss, 10);
        var expected = Lists("gradients");
        for (int p = 0; p < expected.Length; p++)
        {
            var actual = gradients[p].ToVector();
            for (int k = 0; k < expected[p].Length; k++) Assert.Equal(expected[p][k], actual[k], 10);
        }
    }
}
