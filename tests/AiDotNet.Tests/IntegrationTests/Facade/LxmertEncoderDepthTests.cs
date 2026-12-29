using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.VisionLanguage.Foundational;
using Newtonsoft.Json;
using Xunit;
using Builder = AiDotNet.AiModelBuilder<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using Result = AiDotNet.Models.Results.AiModelResult<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;

namespace AiDotNet.Tests.IntegrationTests.Facade;

public class LxmertEncoderDepthTests
{
    [Fact]
    public void BothNamesSetOneDepthAndPreserveThePublishedTopology()
    {
        var options = new LXMERTOptions();
        FoundationalVLMOptions shared = options;
        Assert.Equal((5, 9, 5), (shared.NumVisionLayers, shared.NumTextLayers, shared.NumFusionLayers));
        options.NumRelationshipLayers = 3;
        shared.NumVisionLayers = 7;
        shared.NumFusionLayers = 1;
        options.NumCrossModalityLayers = 4;
        Assert.Equal((7, 4), (options.NumRelationshipLayers, options.NumFusionLayers));
        var copy = new LXMERTOptions(options);
        copy.NumVisionLayers = 1;
        copy.NumCrossModalityLayers = 2;
        Assert.Equal((1, 2), (copy.NumRelationshipLayers, copy.NumFusionLayers));
        Assert.Equal((7, 4), (shared.NumVisionLayers, options.NumCrossModalityLayers));
    }

    [Theory]
    [InlineData("{\"NumRelationshipLayers\":2,\"NumCrossModalityLayers\":1,\"NumVisionLayers\":12,\"NumFusionLayers\":5}")]
    [InlineData("{\"NumVisionLayers\":12,\"NumFusionLayers\":5,\"NumRelationshipLayers\":2,\"NumCrossModalityLayers\":1}")]
    [InlineData("{\"NumVisionLayers\":2,\"NumFusionLayers\":1}")]
    public void HistoricalCheckpointsKeepTheDepthsThatSizedTheirWeights(string json)
    {
        var options = JsonConvert.DeserializeObject<LXMERTOptions>(json)!;
        Assert.Equal((2, 1), (options.NumVisionLayers, options.NumFusionLayers));
        Assert.Equal((2, 1), (options.NumRelationshipLayers, options.NumCrossModalityLayers));
        options.NumVisionLayers = 3;
        options.NumFusionLayers = 2;
        var restored = JsonConvert.DeserializeObject<LXMERTOptions>(JsonConvert.SerializeObject(options))!;
        Assert.Equal((3, 2), (restored.NumRelationshipLayers, restored.NumCrossModalityLayers));
    }

    [Fact]
    public async Task BothDepthsReachTrainingAndSurviveCloneAndReload()
    {
        var outside = AiDotNetEngine.Current;
        var random = new Random(211);
        Tensor<float> Images(int count) => new(
            Enumerable.Range(0, count * 3 * 32 * 32).Select(_ => (float)random.NextDouble()).ToArray(),
            [count, 3, 32, 32]);
        using var input = Images(4);
        using var target = Images(4);
        using var probe = Images(1);
        async Task<int> Fit(int vision, int fusion)
        {
            var architecture = new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional,
                NeuralNetworkTaskType.Regression, inputWidth: 32, inputHeight: 32, inputDepth: 3, outputSize: 4)
            { RandomSeed = 211 };
            var network = new LXMERT<float>(architecture, new LXMERTOptions
            {
                ImageSize = 32, VisionDim = 32, TextDim = 32, FusionDim = 32,
                NumVisionLayers = vision, NumFusionLayers = fusion, NumTextLayers = 1,
                NumHeads = 4, DropoutRate = 0, Seed = 211,
            });
            var builder = new Builder();
            builder.ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu });
            builder.ConfigureModel(network);
            builder.ConfigureOptimizer(new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
                { InitialLearningRate = 0.001, MaxIterations = 1, BatchSize = 2 }));
            using var result = await builder.BuildAsync(input, target);
            using var prediction = result.Predict(probe);
            var parameters = result.GetParameters().ToArray();
            Assert.Equal(parameters, network.GetParameterChunks().SelectMany(chunk => chunk.ToArray()).ToArray());
            Assert.Equal(OptionSensitivityHarness.Fingerprint(parameters.Select(v => (double)v)),
                OptionSensitivityHarness.FingerprintFlatParameters(network.GetParameterChunks()));
            using var clone = Assert.IsType<Result>(result.Clone());
            using var restored = new Builder().DeserializeModel(builder.SerializeModel(result));
            foreach (var replay in new[] { clone, restored })
            {
                using var actual = replay.Predict(probe);
                Assert.Equal(prediction.ToArray(), actual.ToArray());
                Assert.Equal(parameters, replay.GetParameters().ToArray());
            }
            Assert.Same(outside, AiDotNetEngine.Current);
            return parameters.Length;
        }

        int baseline = await Fit(1, 1);
        Assert.True(await Fit(2, 1) > baseline);
        Assert.True(await Fit(1, 2) > baseline);
    }
}
