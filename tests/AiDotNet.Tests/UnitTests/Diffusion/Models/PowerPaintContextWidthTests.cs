using AiDotNet.Diffusion.ImageEditing;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Models;

/// <summary>
/// PowerPaint's cross-attention width follows what it was given: the release's CLIP ViT-L/14 (768) by default, a
/// supplied conditioner's embedding width when only the conditioner is supplied, and the metadata reports the width the
/// active predictor actually reads.
/// </summary>
public class PowerPaintContextWidthTests
{
    [Fact]
    public void DefaultPredictor_UsesTheReleasesClipVitLWidth()
    {
        using var model = new PowerPaintModel<float>(seed: 1);
        Assert.Equal(768, model.NoisePredictor.ContextDimension);
    }

    [Fact]
    public void DefaultPredictor_MatchesASuppliedConditionersWidth()
    {
        using var model = new PowerPaintModel<float>(conditioner: new WidthConditioner(1024), seed: 1);
        Assert.Equal(1024, model.NoisePredictor.ContextDimension);
    }

    [Fact]
    public void Metadata_ReportsASuppliedPredictorsWidth()
    {
        using var model = new PowerPaintModel<float>(
            predictor: new UNetNoisePredictor<float>(
                inputChannels: 9, outputChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1, 2 },
                numResBlocks: 1, attentionResolutions: new[] { 1 }, contextDim: 1024, numHeads: 4, inputHeight: 16,
                seed: 42),
            seed: 42);
        Assert.Equal(1024, model.GetModelMetadata().Properties["context_dim"]);
    }

    private sealed class WidthConditioner : IConditioningModule<float>
    {
        public WidthConditioner(int width) => EmbeddingDimension = width;

        public int EmbeddingDimension { get; }
        public ConditioningType ConditioningType => ConditioningType.Text;
        public bool ProducesPooledOutput => false;
        public int MaxSequenceLength => 1;

        public Tensor<float> Encode(Tensor<float> input) => EncodeText(input);

        public Tensor<float> EncodeText(Tensor<float> tokenIds, Tensor<float>? attentionMask = null)
            => new(new[] { tokenIds.Shape[0], 1, EmbeddingDimension });

        public Tensor<float> GetPooledEmbedding(Tensor<float> sequenceEmbeddings)
            => new(new[] { sequenceEmbeddings.Shape[0], EmbeddingDimension });

        public Tensor<float> GetUnconditionalEmbedding(int batchSize)
            => new(new[] { batchSize, 1, EmbeddingDimension });

        public Tensor<float> Tokenize(string text) => new(new float[1], new[] { 1, 1 });

        public Tensor<float> TokenizeBatch(string[] texts) => new(new float[texts.Length], new[] { texts.Length, 1 });
    }
}
