using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Onnx;
using AiDotNet.Tokenization.Interfaces;
using Microsoft.ML.OnnxRuntime;
using AiDotNet.Validation;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// CLIP (Contrastive Language-Image Pre-training) neural network that encodes both text
/// and images into a shared embedding space, enabling cross-modal similarity and zero-shot classification.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> CLIP learns to connect images and text by training on millions
/// of image-caption pairs from the internet. It creates a shared space where similar images
/// and text descriptions are close together. This enables powerful capabilities like zero-shot
/// image classification (categorizing images without specific training), image search using
/// text queries, and measuring how well an image matches a description.</para>
/// </remarks>
/// <example>
/// <code>
/// var options = new ClipOptions { };
/// var image = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 3, 224, 224 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new ClipNeuralNetwork&lt;float&gt;(
///         architecture,
///         imageEncoderPath: "image_encoder.onnx", textEncoderPath: "text_encoder.onnx",
///         tokenizer: CharacterTokenizer.CreateAscii()))
///     .Build(trainX, trainY);
/// var embedding = result.Predict(image);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Multimodal)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.EmbeddingModel)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Learning Transferable Visual Models From Natural Language Supervision", "https://arxiv.org/abs/2103.00020", Year = 2021, Authors = "Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, Ilya Sutskever")]
public partial class ClipNeuralNetwork<T> : MultimodalModelLayoutBase<T>, IMultimodalEmbedding<T>, IDisposable
{
    private readonly ClipOptions _options;

    private string _imageEncoderPath;
    private string _textEncoderPath;
    private readonly ITokenizer _tokenizer;
    private int _embeddingDimension;
    private int _maxSequenceLength;
    private int _imageSize;
    private InferenceSession _imageSession;
    private InferenceSession _textSession;
    private string _imageOutputName = string.Empty;
    private string _textOutputName = string.Empty;
    private const OnnxEmbeddingLayouts EmbeddingLayouts = OnnxEmbeddingLayouts.BatchedVector | OnnxEmbeddingLayouts.FirstToken;
    private bool _disposed;

    /// <summary>
    /// Gets the embedding dimension of the CLIP model.
    /// </summary>
    public int EmbeddingDimension => _embeddingDimension;

    /// <summary>
    /// Gets the maximum sequence length for text input.
    /// </summary>
    public int MaxSequenceLength => _maxSequenceLength;

    /// <summary>
    /// Gets the expected image size (square images: ImageSize x ImageSize pixels).
    /// </summary>
    public int ImageSize => _imageSize;

    /// <summary>
    /// Gets whether this network supports training.
    /// </summary>
    public override bool SupportsTraining => false;

    /// <summary>
    /// Initializes a new instance of the CLIP neural network.
    /// </summary>
    /// <param name="architecture">The network architecture configuration.</param>
    /// <param name="imageEncoderPath">Path to the ONNX image encoder model.</param>
    /// <param name="textEncoderPath">Path to the ONNX text encoder model.</param>
    /// <param name="tokenizer">The tokenizer for text processing.</param>
    /// <param name="options">Optional embedding dimension, text sequence length and image-size configuration.
    /// Null uses the shipped defaults. Values must match the supplied ONNX models; these settings do not resize their graphs.</param>
    /// <param name="lossFunction">The loss function (optional for inference-only use).</param>
    public ClipNeuralNetwork(
        NeuralNetworkArchitecture<T> architecture,
        string imageEncoderPath,
        string textEncoderPath,
        ITokenizer tokenizer,
        ClipOptions? options = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new ClipOptions();
        Options = _options;

        if (string.IsNullOrWhiteSpace(imageEncoderPath))
            throw new ArgumentException("Image encoder path cannot be null or empty.", nameof(imageEncoderPath));
        if (string.IsNullOrWhiteSpace(textEncoderPath))
            throw new ArgumentException("Text encoder path cannot be null or empty.", nameof(textEncoderPath));

        Guard.NotNull(tokenizer);
        _tokenizer = tokenizer;

        if (!File.Exists(imageEncoderPath))
            throw new FileNotFoundException($"Image encoder model file not found: {imageEncoderPath}", imageEncoderPath);
        if (!File.Exists(textEncoderPath))
            throw new FileNotFoundException($"Text encoder model file not found: {textEncoderPath}", textEncoderPath);

        // After the path checks: a missing model file is reported as such even when the options
        // are also wrong, and the options are still checked before any value is read from them.
        _options.Validate();

        _imageEncoderPath = imageEncoderPath;
        _textEncoderPath = textEncoderPath;
        _embeddingDimension = _options.EmbeddingDimension;
        _maxSequenceLength = _options.MaxSequenceLength;
        _imageSize = _options.ImageSize;

        InferenceSession? imageSession = null;
        InferenceSession? textSession = null;
        using var sessionOptions = new SessionOptions();
        try
        {
            imageSession = new InferenceSession(imageEncoderPath, sessionOptions);
            textSession = new InferenceSession(textEncoderPath, sessionOptions);
            var imageGraph = new OnnxGraphSignature(OnnxModelRole.ImageEncoder, imageSession);
            var textGraph = new OnnxGraphSignature(OnnxModelRole.TextEncoder, textSession);
            imageGraph.RequireInputSet("pixel_values");
            imageGraph.RequireInput("pixel_values", Microsoft.ML.OnnxRuntime.Tensors.TensorElementType.Float, 1, 3, _imageSize, _imageSize);
            textGraph.RequireInputSet("input_ids", "attention_mask");
            textGraph.RequireInput("input_ids", Microsoft.ML.OnnxRuntime.Tensors.TensorElementType.Int64, 1, _maxSequenceLength);
            textGraph.RequireInput("attention_mask", Microsoft.ML.OnnxRuntime.Tensors.TensorElementType.Int64, 1, _maxSequenceLength);
            string imageOutputName = imageGraph.RequireEmbeddingOutput(_embeddingDimension, EmbeddingLayouts,
                "image_embeds", "pooler_output", "last_hidden_state");
            string textOutputName = textGraph.RequireEmbeddingOutput(_embeddingDimension, EmbeddingLayouts,
                "text_embeds", "pooler_output", "last_hidden_state");
            var configuration = new OnnxMultimodalConfiguration(_embeddingDimension, _maxSequenceLength,
                _imageSize, _tokenizer.VocabularySize, null, 3, imageGraph, textGraph);
            InitializeLayers();
            _imageSession = imageSession;
            _textSession = textSession;
            _imageOutputName = imageOutputName;
            _textOutputName = textOutputName;
            OnnxConfiguration = configuration;
        }
        catch
        {
            try { textSession?.Dispose(); }
            finally { imageSession?.Dispose(); }
            throw;
        }
    }

    protected override void InitializeLayers()
    {
        ClearLayers();
    }

    /// <inheritdoc />
    public override AiDotNet.Tensors.LinearAlgebra.Tensor<T> Predict(AiDotNet.Tensors.LinearAlgebra.Tensor<T> input)
    {
        if (input == null)
            throw new ArgumentNullException(nameof(input));
        // This override does not reach the base predict funnel, so it applies the model's own compilation settings.
        using var ownCompilation = PushOwnCompilationSettings();

        // The ONNX image encoder takes float pixels, so convert the tensor once in bulk.
        var embedding = EncodeImagePixels(input.Contiguous().Cast<float>().ToVector().ToArray());
        return new AiDotNet.Tensors.LinearAlgebra.Tensor<T>(
            new[] { 1, _embeddingDimension },
            embedding.GetSubVector(0, _embeddingDimension));
    }

    /// <inheritdoc />
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
    {
        throw new NotSupportedException("CLIP neural network in inference mode does not support training.");
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "ClipNeuralNetwork",
            FeatureCount = 3 * _imageSize * _imageSize,
            Complexity = _embeddingDimension * _maxSequenceLength,
            Description = $"CLIP multimodal embedding model with {_embeddingDimension}-dimensional embeddings",
            AdditionalInfo = new Dictionary<string, object>
            {
                { "EmbeddingDimension", _embeddingDimension },
                { "MaxSequenceLength", _maxSequenceLength },
                { "ImageSize", _imageSize },
                { nameof(OnnxConfiguration), OnnxConfiguration
                    ?? throw new InvalidOperationException("ONNX configuration has not been initialized.") },
                { "ImageEncoderPath", _imageEncoderPath },
                { "TextEncoderPath", _textEncoderPath }
            }
        };
    }





    /// <inheritdoc/>
    public Vector<T> EncodeText(string text)
    {
        var tokens = _tokenizer.Encode(text).TokenIds.ToArray();
        var attentionMask = new long[_maxSequenceLength];
        for (int i = 0; i < Math.Min(tokens.Length, _maxSequenceLength); i++)
            attentionMask[i] = 1;

        return GenerateTextEmbedding(PadOrTruncateTokens(tokens, _maxSequenceLength), attentionMask);
    }

    /// <inheritdoc/>
    public Task<Vector<T>> EmbedAsync(string text)
    {
        return Task.FromResult(EncodeText(text));
    }

    /// <inheritdoc/>
    public Matrix<T> EncodeTextBatch(IEnumerable<string> texts)
    {
        var textList = texts.ToList();
        var result = new Matrix<T>(textList.Count, _embeddingDimension);
        for (int i = 0; i < textList.Count; i++)
        {
            result.SetRow(i, EncodeText(textList[i]).GetSubVector(0, _embeddingDimension));
        }
        return result;
    }

    /// <inheritdoc/>
    public Task<Matrix<T>> EmbedBatchAsync(IEnumerable<string> texts)
    {
        return Task.FromResult(EncodeTextBatch(texts));
    }


    /// <inheritdoc />
    public Vector<T> EncodeImage(double[] imageData)
    {
        if (imageData == null || imageData.Length == 0)
            throw new ArgumentException("Image data cannot be null or empty", nameof(imageData));

        return EncodeImagePixels(imageData.Select(d => (float)d).ToArray());
    }

    private Vector<T> EncodeImagePixels(float[] imageData)
    {
        if (imageData.Length == 0)
            throw new ArgumentException("Image data cannot be null or empty", nameof(imageData));

        int expectedSize = 3 * _imageSize * _imageSize;
        if (imageData.Length != expectedSize)
            throw new ArgumentException($"Image data has {imageData.Length} elements but expected {expectedSize}", nameof(imageData));

        var embedding = GenerateImageEmbedding(imageData);
        return embedding.SafeNormalize();
    }

    /// <inheritdoc />
    public Matrix<T> EncodeImageBatch(IEnumerable<double[]> imageDataBatch)
    {
        if (imageDataBatch == null) throw new ArgumentNullException(nameof(imageDataBatch));
        var imageList = imageDataBatch.ToList();
        if (imageList.Count == 0) return new Matrix<T>(0, _embeddingDimension);

        var embeddings = new Matrix<T>(imageList.Count, _embeddingDimension);
        for (int i = 0; i < imageList.Count; i++)
        {
            embeddings.SetRow(i, EncodeImage(imageList[i]).GetSubVector(0, _embeddingDimension));
        }

        return embeddings;
    }

    /// <inheritdoc />
    public T ComputeSimilarity(Vector<T> embedding1, Vector<T> embedding2)
    {
        if (embedding1 == null || embedding2 == null)
            throw new ArgumentNullException(embedding1 == null ? nameof(embedding1) : nameof(embedding2));

        if (embedding1.Length != embedding2.Length)
            throw new ArgumentException($"Embeddings have different lengths: {embedding1.Length} vs {embedding2.Length}");

        return embedding1.DotProduct(embedding2);
    }

    /// <inheritdoc />
    public Dictionary<string, T> ZeroShotClassify(double[] imageData, IEnumerable<string> labels)
    {
        if (imageData == null || imageData.Length == 0)
            throw new ArgumentException("Image data cannot be null or empty", nameof(imageData));

        Guard.NotNull(labels);
        var labelList = labels.ToList();
        if (labelList.Count == 0)
            throw new ArgumentException("Labels collection cannot be empty", nameof(labels));

        var imageEmbedding = EncodeImage(imageData);
        var textEmbeddings = labelList.Select(l => EncodeText($"a photo of a {l}")).ToList();

        var similarities = new Vector<T>(textEmbeddings.Select(t => ComputeSimilarity(imageEmbedding, t)));

        var probabilities = ScaledSoftmax(similarities).ToArray();
        var result = new Dictionary<string, T>();
        foreach (var (label, probability) in labelList.Zip(probabilities, (l, p) => (l, p)))
        {
            result[label] = probability;
        }

        return result;
    }

    private Vector<T> GenerateTextEmbedding(int[] tokens, long[] attentionMask)
    {
        var inputIds = tokens.Select(t => (long)t).ToArray();
        var shape = new[] { 1, _maxSequenceLength };

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<long>(inputIds, shape)),
            NamedOnnxValue.CreateFromTensor("attention_mask", new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<long>(attentionMask, shape))
        };

        using var results = _textSession.Run(inputs);
        var output = results.First(result => result.Name == _textOutputName).AsTensor<float>();
        return OnnxEmbeddingContract.Read<T>(output, _embeddingDimension, EmbeddingLayouts, OnnxModelRole.TextEncoder);
    }

    private Vector<T> GenerateImageEmbedding(float[] floatData)
    {
        var shape = new[] { 1, 3, _imageSize, _imageSize };
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("pixel_values", new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>(floatData, shape))
        };

        using var results = _imageSession.Run(inputs);
        var output = results.First(result => result.Name == _imageOutputName).AsTensor<float>();
        return OnnxEmbeddingContract.Read<T>(output, _embeddingDimension, EmbeddingLayouts, OnnxModelRole.ImageEncoder);
    }

    private static int[] PadOrTruncateTokens(int[] tokens, int targetLength)
    {
        var result = new int[targetLength];
        Array.Copy(tokens, result, Math.Min(tokens.Length, targetLength));
        return result;
    }

    private Vector<T> ScaledSoftmax(Vector<T> scores)
    {
        // CLIP's logit scale of 100: exp((s - max) * 100) / sum.
        var scoreTensor = AiDotNet.Tensors.LinearAlgebra.Tensor<T>.FromVector(scores).Cast<double>();
        double max = Engine.TensorMaxValue(scoreTensor);
        var expScores = Engine.TensorExp(
            Engine.TensorMultiplyScalar(Engine.TensorSubtractScalar(scoreTensor, max), 100.0));
        return Engine.TensorDivideScalar(expScores, Engine.TensorSum(expScores)).Cast<T>().ToVector();
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (!_disposed)
        {
            if (disposing)
            {
                _imageSession?.Dispose();
                _textSession?.Dispose();
            }

            _disposed = true;
        }

        base.Dispose(disposing);
    }
}


