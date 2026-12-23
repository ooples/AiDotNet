using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.RetrievalAugmentedGeneration.Embeddings;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.RetrievalAugmentedGeneration.EmbeddingModels
{
    /// <summary>
    /// Production-ready sentence transformer for generating semantic embeddings using ONNX Runtime.
    /// </summary>
    /// <typeparam name="T">The numeric type for vector operations.</typeparam>
    /// <remarks>
    /// <para>
    /// The token vectors are pooled as the model's own <c>1_Pooling/config.json</c> says, next to the ONNX file or one folder
    /// up; a model without that file is mean-pooled. Embeddings are normalized to length 1.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Point this at a downloaded sentence-transformers model with its tokenizer files, and it turns
    /// sentences into vectors on your own computer.
    /// </para>
    /// </remarks>
    [ModelDomain(ModelDomain.Language)]
    [ModelCategory(ModelCategory.NeuralNetwork)]
    [ModelTask(ModelTask.FeatureExtraction)]
    [ModelComplexity(ModelComplexity.Medium)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    public class ONNXSentenceTransformer<T> : EmbeddingModelBase<T>
    {
        private readonly string _modelPath;
        private readonly int _dimension;
        private readonly int _maxTokens;
        private readonly EmbeddingPoolingStrategy? _requestedPooling;
        private EmbeddingPoolingStrategy _pooling;
        private volatile InferenceSession? _session;
        private volatile ITokenizer? _tokenizer;
        private readonly object _initLock = new();
        private bool _disposed;

        /// <inheritdoc />
        public override int EmbeddingDimension => _dimension;
        /// <inheritdoc />
        public override int MaxTokens => _maxTokens;

        /// <summary>
        /// Creates the model; its files are read at the first use.
        /// </summary>
        /// <param name="modelPath">The ONNX file. The tokenizer's files lie next to it or one folder up.</param>
        /// <param name="dimension">The width of the model's embeddings; a model of another width is refused.</param>
        /// <param name="maxTokens">The most tokens of a text that are read.</param>
        /// <param name="pooling">How token vectors become one; null reads the model's own setting.</param>
        public ONNXSentenceTransformer(string modelPath, int dimension = 384, int maxTokens = 512, EmbeddingPoolingStrategy? pooling = null)
        {
            if (pooling is { } chosen && !Enum.IsDefined(typeof(EmbeddingPoolingStrategy), chosen))
                throw new ArgumentOutOfRangeException(nameof(pooling), pooling, "Not a pooling strategy.");
            if (string.IsNullOrWhiteSpace(modelPath))
                throw new ArgumentException("Model path cannot be empty", nameof(modelPath));
            if (dimension <= 0)
                throw new ArgumentException("Dimension must be positive", nameof(dimension));
            if (maxTokens <= 0)
                throw new ArgumentException("Max tokens must be positive", nameof(maxTokens));

            _modelPath = modelPath;
            _dimension = dimension;
            _maxTokens = maxTokens;
            _requestedPooling = pooling;
        }

        /// <summary>
        /// Ensures the ONNX model and tokenizer are loaded, loading lazily on first use.
        /// Returns false if the model file is unavailable (caller should use fallback).
        /// </summary>
        private bool EnsureModelLoaded()
        {
            if (_session != null && _tokenizer != null)
            {
                return true;
            }

            lock (_initLock)
            {
                if (_session != null && _tokenizer != null)
                {
                    return true;
                }

                if (!File.Exists(_modelPath))
                {
                    return false;
                }

                var modelDir = Path.GetDirectoryName(Path.GetFullPath(_modelPath)) ?? ".";
                _pooling = _requestedPooling ?? ReadPooling(modelDir);
                var tokenizer = AutoTokenizer.FromPretrained(TokenizerFolder(modelDir));
                var session = new InferenceSession(_modelPath);

                // Assign both atomically so concurrent readers never see a partial state
                _tokenizer = tokenizer;
                _session = session;
                return true;
            }
        }

        /// <summary>
        /// Gets the inference session, ensuring it's loaded.
        /// </summary>
        /// <exception cref="FileNotFoundException">Thrown when the ONNX model file is not found.</exception>
        private InferenceSession Session
        {
            get
            {
                if (!EnsureModelLoaded())
                {
                    throw new FileNotFoundException($"ONNX model file not found: {_modelPath}", _modelPath);
                }
                return _session ?? throw new InvalidOperationException("Failed to load ONNX session.");
            }
        }

        /// <summary>
        /// Gets the tokenizer, ensuring it's loaded.
        /// </summary>
        /// <exception cref="FileNotFoundException">Thrown when the ONNX model file is not found.</exception>
        private ITokenizer Tokenizer
        {
            get
            {
                if (!EnsureModelLoaded())
                {
                    throw new FileNotFoundException($"ONNX model file not found: {_modelPath}", _modelPath);
                }
                return _tokenizer ?? throw new InvalidOperationException("Failed to load tokenizer.");
            }
        }

        /// <inheritdoc />
        protected override Vector<T> EmbedCore(string text)
        {
            if (string.IsNullOrWhiteSpace(text))
                return CreateZeroVector();

            // Throw on missing model — consistent with PyTorch behavior.
            if (!EnsureModelLoaded())
                throw new FileNotFoundException($"ONNX model file not found: {_modelPath}", _modelPath);

            // 1. Tokenize (model is guaranteed loaded at this point)
            var tokenizationResult = Tokenizer.Encode(text, new AiDotNet.Tokenization.Models.EncodingOptions
            {
                MaxLength = _maxTokens,
                Truncation = true,
                Padding = true
            });

            var inputIds = tokenizationResult.TokenIds.Select(id => (long)id).ToArray();
            var attentionMask = tokenizationResult.AttentionMask.Select(m => (long)m).ToArray();

            var seqLength = inputIds.Length;
            var inputShape = new[] { 1, seqLength };

            // 2. Prepare inputs (only the ones the loaded session declares)
            var declaredInputs = new HashSet<string>(Session.InputMetadata.Keys);
            var inputs = BuildOnnxInputs(declaredInputs, inputIds, attentionMask, inputShape);

            // 3. Run inference
            using var results = Session.Run(inputs);

            // 4. Pool the token vectors, unless the model already did
            var tokens = results.FirstOrDefault(r => r.Name is "last_hidden_state" or "token_embeddings");
            float[] embedding;
            if (tokens is not null)
            {
                embedding = Pool(tokens.AsTensor<float>(), attentionMask, _pooling);
            }
            else
            {
                var sentence = results.FirstOrDefault(r => r.Name == "sentence_embedding")
                    ?? throw new InvalidOperationException(
                        $"The model has no output last_hidden_state, token_embeddings or sentence_embedding; it has {string.Join(", ", results.Select(r => r.Name))}.");
                embedding = sentence.AsTensor<float>().ToArray();
            }

            if (embedding.Length != _dimension)
                throw new InvalidOperationException(
                    $"The model's embeddings have {embedding.Length} values, not {_dimension}; pass dimension: {embedding.Length}.");
            return new Tensor<float>(embedding, [embedding.Length]).Cast<T>().ToVector().Normalize();
        }

        /// <summary>The folder with the tokenizer: that of the ONNX file, or the one above when only that has one.</summary>
        private static string TokenizerFolder(string modelDir)
        {
            string? parent = Path.GetDirectoryName(modelDir);
            return !HasTokenizer(modelDir) && parent is not null && HasTokenizer(parent) ? parent : modelDir;
        }

        private static bool HasTokenizer(string folder)
            => new[] { "tokenizer.json", "tokenizer_config.json", "vocab.txt", "vocab.json" }.Any(name => File.Exists(Path.Combine(folder, name)));

        /// <summary>The pooling a sentence-transformers model names in its <c>1_Pooling/config.json</c>; mean when it has none.</summary>
        internal static EmbeddingPoolingStrategy ReadPooling(string modelDir)
        {
            string? path = new[] { modelDir, Path.GetDirectoryName(modelDir) }
                .Where(folder => folder is not null)
                .Select(folder => Path.Combine(folder ?? string.Empty, "1_Pooling", "config.json"))
                .FirstOrDefault(File.Exists);
            if (path is null) return EmbeddingPoolingStrategy.Mean;

            var chosen = Newtonsoft.Json.Linq.JObject.Parse(File.ReadAllText(path)).Properties()
                .Where(property => property.Name.StartsWith("pooling_mode_", StringComparison.Ordinal)
                    && property.Value.Type == Newtonsoft.Json.Linq.JTokenType.Boolean && (bool)property.Value)
                .Select(property => property.Name).ToList();
            if (chosen.Count == 1)
            {
                switch (chosen[0])
                {
                    case "pooling_mode_cls_token": return EmbeddingPoolingStrategy.ClsToken;
                    case "pooling_mode_mean_tokens": return EmbeddingPoolingStrategy.Mean;
                    case "pooling_mode_max_tokens": return EmbeddingPoolingStrategy.Max;
                    case "pooling_mode_weightedmean_tokens": return EmbeddingPoolingStrategy.WeightedMean;
                    case "pooling_mode_lasttoken": return EmbeddingPoolingStrategy.LastToken;
                }
            }

            throw new NotSupportedException(
                $"{path} asks for the pooling {(chosen.Count == 0 ? "(none)" : string.Join(" + ", chosen))}, which is not supported.");
        }

        /// <summary>
        /// Builds the list of ONNX inputs for a sentence-transformer encode call.
        /// </summary>
        /// <param name="declaredInputs">The names of the inputs the loaded session declares (typically <c>Session.InputMetadata.Keys</c>).</param>
        /// <param name="inputIds">Int64 token ids, shape [batch, seqLen].</param>
        /// <param name="attentionMask">Int64 attention mask, same shape as <paramref name="inputIds"/>.</param>
        /// <param name="inputShape">The [batch, seqLen] shape shared by every input tensor.</param>
        /// <remarks>
        /// input_ids is always supplied. attention_mask and token_type_ids are only
        /// added when the session declares them, so models exported without them keep
        /// working. token_type_ids is built here as an all-zeros int64 tensor with the
        /// SAME shape as input_ids (single-sentence embedding → all segment 0). We do
        /// NOT forward the tokenizer's TokenTypeIds, because some sentence-transformer
        /// tokenizers return an empty TokenTypeIds array; feeding that as a length-0
        /// tensor makes onnxruntime throw
        /// "Length of memory (0) must match product of dimensions (seqLen)".
        /// </remarks>
        internal static List<NamedOnnxValue> BuildOnnxInputs(
            ICollection<string> declaredInputs,
            long[] inputIds,
            long[] attentionMask,
            int[] inputShape)
        {
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<long>(inputIds, inputShape))
            };

            if (declaredInputs.Contains("attention_mask"))
            {
                inputs.Add(NamedOnnxValue.CreateFromTensor("attention_mask", new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<long>(attentionMask, inputShape)));
            }

            // Some models (e.g. all-MiniLM-L6-v2) declare token_type_ids. Build it as
            // an all-zeros int64 tensor with the SAME shape as input_ids rather than
            // forwarding a possibly-empty tokenizer array.
            if (declaredInputs.Contains("token_type_ids"))
            {
                var tokenTypeIds = new long[inputIds.Length];
                inputs.Add(NamedOnnxValue.CreateFromTensor("token_type_ids", new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<long>(tokenTypeIds, inputShape)));
            }

            return inputs;
        }

        /// <summary>One vector from the token vectors <c>[1, tokens, width]</c> the mask keeps.</summary>
        internal static float[] Pool(Microsoft.ML.OnnxRuntime.Tensors.Tensor<float> tokens, long[] mask, EmbeddingPoolingStrategy pooling)
        {
            int length = tokens.Dimensions[1], width = tokens.Dimensions[2];
            var states = tokens.ToArray();
            var kept = Enumerable.Range(0, length).Where(i => mask[i] != 0).ToList();
            if (kept.Count == 0) throw new InvalidOperationException("The tokenizer returned no tokens for the text.");
            var pooled = new float[width];
            switch (pooling)
            {
                case EmbeddingPoolingStrategy.ClsToken:
                    Array.Copy(states, kept[0] * width, pooled, 0, width);
                    return pooled;
                case EmbeddingPoolingStrategy.LastToken:
                    Array.Copy(states, kept[kept.Count - 1] * width, pooled, 0, width);
                    return pooled;
                case EmbeddingPoolingStrategy.Max:
                    Array.Copy(states, kept[0] * width, pooled, 0, width);
                    foreach (int i in kept.Skip(1))
                    {
                        for (int d = 0; d < width; d++) pooled[d] = Math.Max(pooled[d], states[i * width + d]);
                    }

                    return pooled;
                case EmbeddingPoolingStrategy.Mean:
                case EmbeddingPoolingStrategy.WeightedMean:
                    double total = 0;
                    var sum = new double[width];
                    foreach (int i in kept)
                    {
                        double weight = pooling == EmbeddingPoolingStrategy.Mean ? 1 : i + 1;
                        total += weight;
                        for (int d = 0; d < width; d++) sum[d] += weight * states[i * width + d];
                    }

                    for (int d = 0; d < width; d++) pooled[d] = (float)(sum[d] / total);
                    return pooled;
                default:
                    throw new NotSupportedException($"{pooling} is not a pooling strategy.");
            }
        }

        private Vector<T> CreateZeroVector()
        {
            var values = new T[_dimension];
            for (int i = 0; i < _dimension; i++)
            {
                values[i] = NumOps.Zero;
            }
            return new Vector<T>(values);
        }

        /// <inheritdoc />
        protected override void Dispose(bool disposing)
        {
            if (!_disposed)
            {
                if (disposing)
                {
                    _session?.Dispose();
                    if (_tokenizer is IDisposable disposableTokenizer)
                    {
                        disposableTokenizer.Dispose();
                    }
                }

                _disposed = true;
            }

            base.Dispose(disposing);
        }
    }
}
