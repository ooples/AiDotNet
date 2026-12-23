using System;
using System.Text;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serialization;

public class RemovedEmbeddingModelsTests
{
    [Theory]
    [InlineData("SiameseNeuralNetwork`1", "TransformerEmbeddingNetwork")]
    [InlineData("AiDotNet.NeuralNetworks.SentenceTransformersFineTuner`1[[System.Double]]", "TransformerEmbeddingNetwork")]
    [InlineData("LocalTransformerEmbedding", "ONNXSentenceTransformer")]
    [InlineData("MultiModalEmbeddingModel`1", "ClipNeuralNetwork")]
    public void ARemovedEmbeddingModel_IsNamedWithItsReplacement(string savedName, string replacement)
    {
        string? advice = RemovedModels.Advice(savedName);
        Assert.NotNull(advice);
        Assert.Contains(replacement, advice);
    }

    [Fact]
    public void AFileOfARemovedEmbeddingModel_NamesTheReplacement()
    {
        // The class is gone, so the file is written under a name of the same length and renamed afterwards.
        byte[] file = ModelFileHeader.WrapWithHeader(
            new byte[] { 1, 2 }, new XiameseNeuralNetwork(), new[] { 4 }, new[] { 1 }, SerializationFormat.Binary);
        byte[] written = Encoding.UTF8.GetBytes(nameof(XiameseNeuralNetwork));
        int renamed = 0;
        for (int i = 0; i + written.Length <= file.Length; i++)
        {
            if (!file.AsSpan(i, written.Length).SequenceEqual(written)) continue;
            file[i] = (byte)'S';
            renamed++;
        }

        Assert.True(renamed > 0);
        var error = Assert.Throws<InvalidOperationException>(() => ModelLoader.LoadFromBytes<double>(file));
        Assert.Contains("SiameseNeuralNetwork was removed", error.Message);
        Assert.Contains("TransformerEmbeddingNetwork<T>", error.Message);
    }

    private sealed class XiameseNeuralNetwork : IModelSerializer, IModelShape
    {
        public byte[] Serialize() => Array.Empty<byte>();

        public void Deserialize(byte[] data)
        {
        }

        public void SaveModel(string filePath) => throw new NotSupportedException();

        public void LoadModel(string filePath) => throw new NotSupportedException();

        public int[] GetInputShape() => new[] { 4 };

        public int[] GetOutputShape() => new[] { 1 };

        public DynamicShapeInfo GetDynamicShapeInfo() => DynamicShapeInfo.None;
    }
}
