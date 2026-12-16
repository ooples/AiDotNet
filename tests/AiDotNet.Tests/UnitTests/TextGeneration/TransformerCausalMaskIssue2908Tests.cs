using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TextGeneration;

/// <summary>
/// Issue #2908: a TextGeneration <see cref="Transformer{T}"/> must be causal. Changing only the last token may not
/// change the outputs at any earlier position, for decoder-only, encoder-only and encoder+decoder default stacks.
/// </summary>
public class TransformerCausalMaskIssue2908Tests
{
    private const int Length = 6;
    private const int Vocabulary = 8;

    [Theory]
    [InlineData(0, 1)]
    [InlineData(1, 0)]
    [InlineData(1, 1)]
    public void ChangingTheLastToken_LeavesEveryEarlierPositionUnchanged(int encoderLayers, int decoderLayers)
    {
        var architecture = new TransformerArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.TextGeneration,
            numEncoderLayers: encoderLayers, numDecoderLayers: decoderLayers, numHeads: 2, modelDimension: 16,
            feedForwardDimension: 32, inputSize: Length, outputSize: Vocabulary, dropoutRate: 0.0,
            maxSequenceLength: Length, vocabularySize: Vocabulary, randomSeed: 1);
        var network = new Transformer<double>(architecture);

        var a = network.Predict(new Tensor<double>(new double[] { 1, 2, 3, 4, 5, 6 }, new[] { 1, Length })).ToArray();
        var b = network.Predict(new Tensor<double>(new double[] { 1, 2, 3, 4, 5, 0 }, new[] { 1, Length })).ToArray();

        Assert.Equal(Length * Vocabulary, a.Length);
        Assert.Equal(a.Length, b.Length);
        for (int position = 0; position < Length - 1; position++)
        {
            for (int v = 0; v < Vocabulary; v++)
            {
                int i = position * Vocabulary + v;
                Assert.True(Math.Abs(a[i] - b[i]) <= 1e-12,
                    $"position {position} saw the future token: |delta| = {Math.Abs(a[i] - b[i])}");
            }
        }

        // The last position does read its own token.
        double lastDelta = 0;
        for (int v = 0; v < Vocabulary; v++)
            lastDelta = Math.Max(lastDelta, Math.Abs(a[(Length - 1) * Vocabulary + v] - b[(Length - 1) * Vocabulary + v]));
        Assert.True(lastDelta > 1e-9, "the last position ignored its own token");
    }

    [Fact]
    public void CloningADefaultTextGenerationBlock_KeepsItsCausalMasks()
    {
        var architecture = new TransformerArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.TextGeneration,
            numEncoderLayers: 1, numDecoderLayers: 1, numHeads: 2, modelDimension: 16,
            feedForwardDimension: 32, inputSize: Length, outputSize: Vocabulary, dropoutRate: 0.0,
            maxSequenceLength: Length, vocabularySize: Vocabulary, randomSeed: 1);
        var network = new Transformer<double>(architecture);

        var encoder = network.Layers.OfType<TransformerEncoderBlock<double>>().Single();
        var decoder = network.Layers.OfType<TransformerDecoderBlock<double>>().Single();
        var encoderClone = Assert.IsType<TransformerEncoderBlock<double>>(encoder.Clone());
        var decoderClone = Assert.IsType<TransformerDecoderBlock<double>>(decoder.Clone());

        Assert.True(Assert.IsType<MultiHeadAttentionLayer<double>>(encoderClone.AttentionLayer).UseCausalMask);
        Assert.True(Assert.IsType<MultiHeadAttentionLayer<double>>(decoderClone.SelfAttentionLayer).UseCausalMask);
        Assert.True(decoderClone.CrossAttentionLayer.UseCausalMask);
    }
}
