using AiDotNet;
using AiDotNet.Data.Loaders;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Builder = AiDotNet.AiModelBuilder<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;

namespace AiDotNet.Tests.UnitTests.Diffusion;

public sealed class LatentRecipeTests
{
    [Theory]
    [InlineData("KandinskyModel")]
    [InlineData("Magic3DModel")]
    public async Task TwoStageModelReloadsBothDenoisers(string type)
    {
        var file = Path.GetTempFileName();
        try
        {
            File.WriteAllText(file, $$"""
                model:
                  family: latentDiffusion
                  type: {{type}}
                  inputHeight: 4
                  inputWidth: 4
                  options:
                    seed: 401
                    trainingSampleSpace: Latent
                    latentChannels: 4
                    imageChannels: 3
                    baseChannels: 8
                    channelMultipliers: [1, 1]
                    residualBlocks: 1
                    attentionResolutions: []
                    contextDimension: 8
                    heads: 2
                """);

            static Tensor<float> Sample(int row, float scale) =>
                new(Enumerable.Range(0, 64).Select(i => scale * MathF.Sin(i + row)).ToArray(), [4, 4, 4]);

            var builder = new Builder(file);
            var loader = DataLoaders.Streaming<float, Tensor<float>, Tensor<float>>(2,
                (row, _) => Task.FromResult((Sample(row, 1), Sample(row, .5f))), batchSize: 2);
            builder.ConfigureDataLoader(loader, new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 401,
                MaxSteps = 1
            });
            using var result = await builder.BuildAsync();
            using var query = new Tensor<float>(Sample(3, 1).ToArray(), [1, 4, 4, 4]);
            var before = result.Predict(query).ToArray();
            Assert.NotEmpty(before);
            Assert.All(before, value => Assert.True(!float.IsNaN(value) && !float.IsInfinity(value)));

            using var loaded = new Builder(file).DeserializeModel(result.Serialize());
            var after = loaded.Predict(query).ToArray();
            Assert.Equal(before.Length, after.Length);
            for (var i = 0; i < before.Length; i++)
                Assert.Equal(before[i], after[i], precision: 5);
        }
        finally
        {
            File.Delete(file);
        }
    }
}
