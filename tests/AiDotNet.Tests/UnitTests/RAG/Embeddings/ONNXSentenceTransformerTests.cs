#nullable disable
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.RetrievalAugmentedGeneration.EmbeddingModels;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNetTests.UnitTests.RAG.Embeddings
{
    public class ONNXSentenceTransformerTests
    {
        [Theory]
        [InlineData(EmbeddingPoolingStrategy.ClsToken, 1f, 8f)]
        [InlineData(EmbeddingPoolingStrategy.Mean, 2.5f, 5f)]
        [InlineData(EmbeddingPoolingStrategy.Max, 4f, 8f)]
        [InlineData(EmbeddingPoolingStrategy.LastToken, 4f, 2f)]
        [InlineData(EmbeddingPoolingStrategy.WeightedMean, 3f, 4f)]
        public void Pool_ReadsTheTextAndNotThePadding(EmbeddingPoolingStrategy pooling, float first, float second)
        {
            var tokens = new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>(new[] { 1f, 8f, 4f, 2f, 99f, 99f }, new[] { 1, 3, 2 });

            Assert.Equal(new[] { first, second }, ONNXSentenceTransformer<double>.Pool(tokens, new long[] { 1, 1, 0 }, pooling));
        }

        [Fact]
        public void ReadPooling_FollowsTheModelsOwnSetting()
        {
            string folder = Path.Combine(Path.GetTempPath(), "aidotnet-pooling-" + Guid.NewGuid().ToString("N"));
            string onnx = Path.Combine(folder, "onnx");
            string file = Path.Combine(folder, "1_Pooling", "config.json");
            Directory.CreateDirectory(onnx);
            Directory.CreateDirectory(Path.Combine(folder, "1_Pooling"));
            try
            {
                Assert.Equal(EmbeddingPoolingStrategy.Mean, ONNXSentenceTransformer<double>.ReadPooling(onnx));
                File.WriteAllText(file, "{\"word_embedding_dimension\": 384, \"pooling_mode_cls_token\": true, \"pooling_mode_mean_tokens\": false}");
                Assert.Equal(EmbeddingPoolingStrategy.ClsToken, ONNXSentenceTransformer<double>.ReadPooling(onnx));
                File.WriteAllText(file, "{\"pooling_mode_cls_token\": true, \"pooling_mode_mean_tokens\": true}");
                Assert.Throws<NotSupportedException>(() => ONNXSentenceTransformer<double>.ReadPooling(onnx));
            }
            finally
            {
                Directory.Delete(folder, recursive: true);
            }
        }

        [Fact(Timeout = 60000)]
        public async Task Constructor_WithValidParameters_CreatesInstance()
        {
            // Arrange & Act
            var model = new ONNXSentenceTransformer<double>("test-model-path.onnx", 384, 512);

            // Assert
            Assert.NotNull(model);
            Assert.Equal(384, model.EmbeddingDimension);
            Assert.Equal(512, model.MaxTokens);
        }

        [Fact(Timeout = 60000)]
        public async Task Constructor_WithDefaultParameters_CreatesInstance()
        {
            // Arrange & Act
            var model = new ONNXSentenceTransformer<double>("test-model-path.onnx");

            // Assert
            Assert.NotNull(model);
            Assert.Equal(384, model.EmbeddingDimension);
            Assert.Equal(512, model.MaxTokens);
        }

        [Fact(Timeout = 60000)]
        public async Task Constructor_WithNullModelPath_ThrowsArgumentException()
        {
            // Arrange & Act & Assert
            var exception = Assert.Throws<ArgumentException>(() =>
                new ONNXSentenceTransformer<double>(null, 384, 512));
            Assert.Contains("Model path cannot be empty", exception.Message);
        }

        [Fact(Timeout = 60000)]
        public async Task Constructor_WithEmptyModelPath_ThrowsArgumentException()
        {
            // Arrange & Act & Assert
            var exception = Assert.Throws<ArgumentException>(() =>
                new ONNXSentenceTransformer<double>("", 384, 512));
            Assert.Contains("Model path cannot be empty", exception.Message);
        }

        [Fact(Timeout = 60000)]
        public async Task Constructor_WithWhitespaceModelPath_ThrowsArgumentException()
        {
            // Arrange & Act & Assert
            var exception = Assert.Throws<ArgumentException>(() =>
                new ONNXSentenceTransformer<double>("   ", 384, 512));
            Assert.Contains("Model path cannot be empty", exception.Message);
        }

        [Fact(Timeout = 60000)]
        public async Task Constructor_WithZeroDimension_ThrowsArgumentException()
        {
            // Arrange & Act & Assert
            var exception = Assert.Throws<ArgumentException>(() =>
                new ONNXSentenceTransformer<double>("test-model-path.onnx", 0, 512));
            Assert.Contains("Dimension must be positive", exception.Message);
        }

        [Fact(Timeout = 60000)]
        public async Task Constructor_WithNegativeDimension_ThrowsArgumentException()
        {
            // Arrange & Act & Assert
            var exception = Assert.Throws<ArgumentException>(() =>
                new ONNXSentenceTransformer<double>("test-model-path.onnx", -1, 512));
            Assert.Contains("Dimension must be positive", exception.Message);
        }

        [Fact(Timeout = 60000)]
        public async Task Constructor_WithZeroMaxTokens_ThrowsArgumentException()
        {
            // Arrange & Act & Assert
            var exception = Assert.Throws<ArgumentException>(() =>
                new ONNXSentenceTransformer<double>("test-model-path.onnx", 384, 0));
            Assert.Contains("Max tokens must be positive", exception.Message);
        }

        [Fact(Timeout = 60000)]
        public async Task Constructor_WithNegativeMaxTokens_ThrowsArgumentException()
        {
            // Arrange & Act & Assert
            var exception = Assert.Throws<ArgumentException>(() =>
                new ONNXSentenceTransformer<double>("test-model-path.onnx", 384, -1));
            Assert.Contains("Max tokens must be positive", exception.Message);
        }

        [Fact(Timeout = 60000)]
        public async Task Embed_WithMissingModelFile_ThrowsFileNotFoundException()
        {
            // Arrange
            var model = new ONNXSentenceTransformer<double>("test-model-path.onnx", 384, 512);

            // Act & Assert
            Assert.Throws<FileNotFoundException>(() => model.Embed("This is a test sentence."));
        }

        [Fact(Timeout = 60000)]
        public async Task Embed_WithNullText_ThrowsArgumentException()
        {
            // Arrange
            var model = new ONNXSentenceTransformer<double>("test-model-path.onnx");

            // Act & Assert
            Assert.Throws<ArgumentException>(() => model.Embed(null));
        }

        [Fact(Timeout = 60000)]
        public async Task Embed_WithEmptyText_ThrowsArgumentException()
        {
            // Arrange
            var model = new ONNXSentenceTransformer<double>("test-model-path.onnx");

            // Act & Assert
            Assert.Throws<ArgumentException>(() => model.Embed(string.Empty));
        }

        [Fact(Timeout = 60000)]
        public async Task Embed_WithWhitespaceText_ThrowsArgumentException()
        {
            // Arrange
            var model = new ONNXSentenceTransformer<double>("test-model-path.onnx");

            // Act & Assert
            Assert.Throws<ArgumentException>(() => model.Embed("   "));
        }

        [Fact(Timeout = 60000)]
        public async Task EmbedBatch_WithMissingModelFile_ThrowsFileNotFoundException()
        {
            // Arrange
            var model = new ONNXSentenceTransformer<double>("test-model-path.onnx", 384, 512);
            var texts = new List<string> { "First text", "Second text", "Third text" };

            // Act & Assert
            Assert.Throws<FileNotFoundException>(() => model.EmbedBatch(texts));
        }

        [Fact(Timeout = 60000)]
        public async Task EmbedBatch_WithNullTexts_ThrowsArgumentNullException()
        {
            // Arrange
            var model = new ONNXSentenceTransformer<double>("test-model-path.onnx");

            // Act & Assert
            Assert.Throws<ArgumentNullException>(() => model.EmbedBatch(null));
        }

        [Fact(Timeout = 60000)]
        public async Task EmbedBatch_WithEmptyCollection_ThrowsArgumentException()
        {
            // Arrange
            var model = new ONNXSentenceTransformer<double>("test-model-path.onnx");
            var texts = new List<string>();

            // Act & Assert
            Assert.Throws<ArgumentException>(() => model.EmbedBatch(texts));
        }

        [Fact(Timeout = 60000)]
        public async Task Embed_WithFloatType_MissingModelFile_ThrowsFileNotFoundException()
        {
            // Arrange
            var model = new ONNXSentenceTransformer<float>("test-model-path.onnx", 384, 512);

            // Act & Assert
            Assert.Throws<FileNotFoundException>(() => model.Embed("Test with float type"));
        }

        [Fact(Timeout = 60000)]
        public async Task Embed_WithCustomDimension_MissingModelFile_ThrowsFileNotFoundException()
        {
            // Arrange
            var customDimension = 768;
            var model = new ONNXSentenceTransformer<double>("test-model-path.onnx", customDimension, 512);

            // Act & Assert
            Assert.Throws<FileNotFoundException>(() => model.Embed("Testing custom dimension"));
        }

#if NET10_0_OR_GREATER
        // Regression for the token_type_ids shape bug: when a sentence-transformer
        // ONNX (e.g. all-MiniLM-L6-v2) declares token_type_ids, the builder must emit
        // an all-zeros int64 tensor with the SAME shape as input_ids — NOT an empty
        // tensor (which made onnxruntime throw "Length of memory (0) must match
        // product of dimensions (seqLen)").
        [Fact(Timeout = 60000)]
        public async Task BuildOnnxInputs_WhenTokenTypeIdsDeclared_ProducesZerosMatchingInputIdsLength()
        {
            await Task.Yield();
            // Arrange
            var inputIds = new long[] { 101, 7592, 2088, 102 };
            var attentionMask = new long[] { 1, 1, 1, 1 };
            var inputShape = new[] { 1, inputIds.Length };
            var declared = new HashSet<string> { "input_ids", "attention_mask", "token_type_ids" };

            // Act
            var inputs = ONNXSentenceTransformer<double>.BuildOnnxInputs(
                declared, inputIds, attentionMask, inputShape);

            // Assert
            var tokenTypeValue = inputs.Single(v => v.Name == "token_type_ids");
            var tensor = tokenTypeValue.AsTensor<long>();
            Assert.Equal(inputIds.Length, tensor.Length); // not 0
            Assert.Equal(inputShape, tensor.Dimensions.ToArray());
            foreach (var x in tensor)
            {
                Assert.Equal(0L, x); // single sentence => all segment 0
            }
        }

        [Fact(Timeout = 60000)]
        public async Task BuildOnnxInputs_WhenTokenTypeIdsNotDeclared_OmitsIt()
        {
            await Task.Yield();
            // Arrange
            var inputIds = new long[] { 101, 7592, 102 };
            var attentionMask = new long[] { 1, 1, 1 };
            var inputShape = new[] { 1, inputIds.Length };
            var declared = new HashSet<string> { "input_ids", "attention_mask" };

            // Act
            var inputs = ONNXSentenceTransformer<double>.BuildOnnxInputs(
                declared, inputIds, attentionMask, inputShape);

            // Assert
            Assert.DoesNotContain(inputs, v => v.Name == "token_type_ids");
            Assert.Contains(inputs, v => v.Name == "input_ids");
            Assert.Contains(inputs, v => v.Name == "attention_mask");
        }

        [Fact(Timeout = 60000)]
        public async Task BuildOnnxInputs_AlwaysIncludesInputIdsWithCorrectShape()
        {
            await Task.Yield();
            // Arrange
            var inputIds = new long[] { 101, 7592, 2088, 999, 102 };
            var attentionMask = new long[] { 1, 1, 1, 1, 1 };
            var inputShape = new[] { 1, inputIds.Length };
            var declared = new HashSet<string> { "input_ids" };

            // Act
            var inputs = ONNXSentenceTransformer<double>.BuildOnnxInputs(
                declared, inputIds, attentionMask, inputShape);

            // Assert
            var idsTensor = inputs.Single(v => v.Name == "input_ids").AsTensor<long>();
            Assert.Equal(inputIds.Length, idsTensor.Length);
            Assert.Equal(inputShape, idsTensor.Dimensions.ToArray());
        }
#endif
    }
}
