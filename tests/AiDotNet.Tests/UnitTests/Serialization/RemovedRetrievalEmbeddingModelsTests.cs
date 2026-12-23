using AiDotNet.Helpers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serialization;

public class RemovedRetrievalEmbeddingModelsTests
{
    [Theory]
    [InlineData("AiDotNet.NeuralNetworks.SentenceTransformersFineTuner`1[[System.Double]]", "TransformerEmbeddingNetwork")]
    [InlineData("LocalTransformerEmbedding", "ONNXSentenceTransformer")]
    [InlineData("MultiModalEmbeddingModel`1", "ClipNeuralNetwork")]
    public void ARemovedEmbeddingModel_IsNamedWithItsReplacement(string savedName, string replacement)
    {
        string? advice = RemovedModels.Advice(savedName);
        Assert.NotNull(advice);
        Assert.Contains(replacement, advice);
    }
}
