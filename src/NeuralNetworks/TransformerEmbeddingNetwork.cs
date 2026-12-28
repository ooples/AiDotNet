using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.NeuralNetworks
{
    /// <summary>
    /// A customizable Transformer-based embedding network.
    /// This serves as the high-performance foundation for modern sentence and document encoders.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
    /// <remarks>
    /// <para>
    /// This network provides a flexible implementation of the Transformer encoder architecture, 
    /// enabling the generation of high-quality semantic embeddings. It supports multiple 
    /// pooling strategies (Mean, Max, ClsToken) to aggregate token-level information.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is a "universal reading brain." Transformers are the most powerful 
    /// type of AI for understanding language because they can look at every word in a sentence 
    /// at the same time and see how they all relate. This customizable version lets you decide 
    /// how many layers of thinking the brain should have, and how it should summarize its 
    /// thoughts into a final list of numbers (the embedding).
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
    /// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 128 });
    /// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
    /// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
    /// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(new TransformerEmbeddingNetwork&lt;float&gt;(architecture))
    ///     .Build(trainX, trainY);
    /// var embedding = result.Predict(input);
    /// </code>
    /// </example>
    [ModelDomain(ModelDomain.Language)]
    [ModelCategory(ModelCategory.NeuralNetwork)]
    [ModelCategory(ModelCategory.Transformer)]
    [ModelCategory(ModelCategory.EmbeddingModel)]
    [ModelTask(ModelTask.Embedding)]
    [ModelComplexity(ModelComplexity.High)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Attention Is All You Need", "https://arxiv.org/abs/1706.03762")]
    public partial class TransformerEmbeddingNetwork<T> : TextEmbeddingModelLayoutBase<T>, IEmbeddingModel<T>
    {
        /// <inheritdoc/>
        /// <remarks>An architecture may state the embedding width or the maximum token count (#2147).</remarks>
        protected override IReadOnlyCollection<int>? ArchitectureInputSizesFromOptions => new[] { EmbeddingDimension, MaxTokens };

        private readonly TransformerEmbeddingOptions _options;

        #region Fields

        /// <summary>
        /// The tokenizer used to translate raw text into numerical token IDs.
        /// </summary>
        private readonly ITokenizer? _tokenizer;

        /// <summary>
        /// The size of the output embedding vector.
        /// </summary>
        private int _embeddingDimension;

        /// <summary>
        /// The maximum sequence length allowed for input text.
        /// </summary>
        private int _maxSequenceLength;

        /// <summary>
        /// The size of the model's vocabulary (number of unique tokens).
        /// </summary>
        private int _vocabSize;

        /// <summary>
        /// The strategy used to pool token-level representations into a single vector.
        /// </summary>
        private EmbeddingPoolingStrategy _poolingStrategy;

        /// <summary>
        /// The total number of transformer encoder layers in the stack.
        /// </summary>
        private int _numLayers;

        /// <summary>
        /// The number of attention heads used in each multi-head attention layer.
        /// </summary>
        private int _numHeads;

        /// <summary>
        /// The dimensionality of the internal feed-forward hidden layers.
        /// </summary>
        private int _feedForwardDim;

        /// <summary>
        /// The loss function used during training.
        /// </summary>
        private ILossFunction<T> _lossFunction;

        /// <summary>
        /// The optimization algorithm used to refine the network's parameters.
        /// </summary>
        private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

        /// <summary>
        /// Cached fallback tokenizer to avoid per-call creation.
        /// </summary>
        private ITokenizer? _fallbackTokenizer;

        #endregion

        #region Properties

        /// <inheritdoc/>
        public int EmbeddingDimension => _embeddingDimension;

        /// <inheritdoc/>
        public int MaxTokens => _maxSequenceLength;

        #endregion

        #region Constructors

        /// <summary>
        /// Initializes a new instance with default architecture settings.
        /// </summary>
        public TransformerEmbeddingNetwork()
            : this(new NeuralNetworkArchitecture<T>(
                inputType: Enums.InputType.OneDimensional,
                taskType: Enums.NeuralNetworkTaskType.Regression,
                inputSize: 768,
                outputSize: 768))
        {
        }

        /// <summary>
        /// Initializes a new instance of the TransformerEmbeddingNetwork.
        /// </summary>
        /// <param name="architecture">The architecture metadata configuration.</param>
        /// <param name="tokenizer">Optional tokenizer for text processing.</param>
        /// <param name="optimizer">Optional optimizer for training.</param>
        /// <param name="vocabSize">The size of the vocabulary (default: 30522).</param>
        /// <param name="embeddingDimension">The size of the output vectors (default: 768).</param>
        /// <param name="maxSequenceLength">The maximum input sequence length (default: 512).</param>
        /// <param name="numLayers">The number of transformer layers (default: 12).</param>
        /// <param name="numHeads">The number of attention heads (default: 12).</param>
        /// <param name="feedForwardDim">The feed-forward hidden dimension (default: 3072).</param>
        /// <param name="poolingStrategy">The pooling method (default: Mean).</param>
        /// <param name="lossFunction">Optional loss function.</param>
        /// <param name="maxGradNorm">Maximum gradient norm for stability (default: 1.0).</param>
        public TransformerEmbeddingNetwork(
        NeuralNetworkArchitecture<T> architecture,
        TransformerEmbeddingOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
            : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), options?.MaxGradNorm ?? 1.0)
        {
        _options = options ?? new TransformerEmbeddingOptions();
        _options.Validate();
            Options = _options;

            _tokenizer = tokenizer;
            _vocabSize = _options.VocabSize;
            _embeddingDimension = _options.EmbeddingDimension;
            _maxSequenceLength = _options.MaxSequenceLength;
            _poolingStrategy = _options.EmbeddingPoolingStrategy;
            _numLayers = _options.NumLayers;
            _numHeads = _options.NumHeads;
            _feedForwardDim = _options.FeedForwardDim;
            _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
            // Paper-faithful LR: SBERT (Reimers & Gurevych 2019) and SGPT
            // (Muennighoff 2022) fine-tune sentence-embedding transformers at
            // LR=2e-5 to 5e-5. Framework default LR=1e-3 is too aggressive
            // for BERT-class encoders at random init.
            _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, new Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 5e-5 });
            SetBaseTrainOptimizer(_optimizer);

            // Only build default TE encoder layers when this IS the TE class.
            // Subclasses (SGPT, BGE, ColBERT, InstructorEmbedding, SPLADE, SimCSE,
            // MatryoshkaEmbedding) drive their own layer construction in their
            // ctor body using their own field values, which aren't set when the
            // base ctor runs. Calling InitializeLayersCore here for a subclass
            // would append TE encoder layers AND THEN the subclass ctor would
            // append its own layers on top — yielding a 2x-stacked network whose
            // mid-pipeline EmbeddingLayer treats encoder float outputs as token
            // IDs (e.g. SGPT clone test: cloned.Predict() output collapses to 0).
            if (GetType() == typeof(TransformerEmbeddingNetwork<T>))
            {
                InitializeLayersCore(false);
            }
        }

        #endregion

        #region Initialization

        /// <summary>
        /// Sets up the layer stack for the transformer network, including embedding, positional encoding, and transformer blocks.
        /// </summary>
        /// <remarks>
        /// <b>For Beginners:</b> This method builds the brain's internal architecture. It sets up 
        /// the "translator" (embedding layer) to understand IDs, the "clock" (positional encoding) 
        /// to understand word order, and multiple "thinking centers" (transformer encoder layers) 
        /// to process complex context.
        /// </remarks>
        protected override void InitializeLayers()
        {
            InitializeLayersCore(true);
        }

        private void InitializeLayersCore(bool useVirtualValidation)
        {
            ClearLayers();

            if (Architecture.Layers != null && Architecture.Layers.Count > 0)
            {
                Layers.AddRange(Architecture.Layers);
                if (useVirtualValidation)
                {
                    ValidateCustomLayers(Layers);
                }
                else
                {
                    ValidateCustomLayersInternal(Layers);
                }
            }
            else
            {
                Layers.AddRange(LayerHelper<T>.CreateTransformerEmbeddingLayers(
                    _vocabSize, _embeddingDimension, _maxSequenceLength,
                    _numLayers, _numHeads, _feedForwardDim));
            }
        }

        #endregion

        #region Methods

        /// <summary>
        /// Encodes a single string into a normalized summary vector.
        /// </summary>
        /// <param name="text">The text to encode.</param>
        /// <returns>A normalized embedding vector.</returns>
        /// <remarks>
        /// <b>For Beginners:</b> This is the main use case. You give the model a sentence, 
        /// it reads it with all its layers, summarizes the meaning based on your chosen 
        /// pooling strategy (like taking the average meaning), and returns one final 
        /// list of numbers.
        /// </remarks>
        public virtual Vector<T> Embed(string text)
        {
            if (string.IsNullOrWhiteSpace(text))
                return new Vector<T>(_embeddingDimension);

            var tokens = EncodeTokenIds(text, addSpecialTokens: true).Take(_maxSequenceLength).ToList();
            if (tokens.Count == 0) tokens.Add(0);

            return EmbedTokenIds(tokens, 0, tokens.Count);
        }

        /// <summary>
        /// The tokenizer's ids for <paramref name="text"/>, with out-of-vocabulary ids mapped to 0 (the unknown id).
        /// Not truncated: the caller fits the ids to <see cref="MaxTokens"/>.
        /// </summary>
        /// <param name="text">The text to encode.</param>
        /// <param name="addSpecialTokens">Whether the tokenizer wraps the ids in its special-token template (BERT's
        /// <c>[CLS] ... [SEP]</c>); false returns the content ids alone, for a caller that builds one template around
        /// several parts.</param>
        protected List<int> EncodeTokenIds(string text, bool addSpecialTokens)
        {
            var tokenizer = _tokenizer ?? (_fallbackTokenizer ??= Tokenization.LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.OPT));
            var tokens = tokenizer.Encode(text, new Tokenization.Models.EncodingOptions { AddSpecialTokens = addSpecialTokens })
                .TokenIds.ToList();

            // OOV protection: ensure token IDs are within vocabulary bounds
            for (int i = 0; i < tokens.Count; i++)
            {
                if (tokens[i] < 0 || tokens[i] >= _vocabSize)
                {
                    tokens[i] = 0; // Fallback to unknown token ID
                }
            }

            return tokens;
        }

        /// <summary>
        /// Encodes one token sequence and pools the token states from position <paramref name="poolStart"/> on, so a
        /// prefix (an instruction, say) conditions the pooled tokens through attention without being pooled itself.
        /// </summary>
        /// <param name="tokenIds">The token ids, at most <see cref="MaxTokens"/> of them.</param>
        /// <param name="poolStart">The first position the pooling covers; earlier positions are excluded.</param>
        /// <param name="poolCount">How many positions from <paramref name="poolStart"/> on are pooled; later positions
        /// (a template's closing <c>[SEP]</c>, say) are excluded too.</param>
        protected Vector<T> EmbedTokenIds(IReadOnlyList<int> tokenIds, int poolStart, int poolCount)
        {
            if (tokenIds is null) throw new ArgumentNullException(nameof(tokenIds));
            int count = tokenIds.Count;
            if (poolStart < 0 || poolStart >= count)
                throw new ArgumentOutOfRangeException(nameof(poolStart), "At least one token must be pooled.");
            if (poolCount < 1 || poolCount > count - poolStart)
                throw new ArgumentOutOfRangeException(nameof(poolCount), poolCount,
                    $"Pool between 1 and {count - poolStart} positions from position {poolStart}.");

            var inputTensor = new Tensor<int>(tokenIds.ToArray(), new[] { 1, count }).Cast<T>();
            var output = Predict(inputTensor);
            if (poolStart == 0 && poolCount == count)
                return PoolOutput(output);

            int dim = output.Shape[output.Shape.Length - 1];
            // Excluding the prefix needs one state per token. A graph that pools its own output (a global pooling layer
            // at the end) has already mixed the prefix states into its single vector, which cannot be undone here.
            if (output.Length != (long)count * dim)
                throw new NotSupportedException(
                    $"{GetType().Name} cannot pool positions {poolStart}..{poolStart + poolCount - 1} alone: its model returns an output of shape " +
                    $"[{string.Join(", ", output._shape)}] for {count} tokens, not one {dim}-wide state per token. A model " +
                    "that pools inside its own layers already includes the prefix (the instruction) in the pool; give it " +
                    "per-token outputs, or embed without an instruction.");
            var states = Engine.Reshape(output, new[] { count, dim });
            return PoolOutput(Engine.TensorNarrow(states, 0, poolStart, poolCount).Contiguous());
        }

        /// <inheritdoc/>
        public virtual Task<Vector<T>> EmbedAsync(string text)
        {
            return Task.FromResult(Embed(text));
        }

        /// <summary>
        /// Encodes a collection of strings into a matrix of embeddings.
        /// </summary>
        /// <param name="texts">The texts to encode.</param>
        /// <returns>A matrix where each row is an embedding for the corresponding input string.</returns>
        public Matrix<T> EmbedBatch(IEnumerable<string> texts)
        {
            var textList = texts.ToList();
            if (textList.Count == 0) return new Matrix<T>(0, _embeddingDimension);

            var matrix = new Matrix<T>(textList.Count, _embeddingDimension);
            for (int i = 0; i < textList.Count; i++)
            {
                var embedding = Embed(textList[i]);
                // Bulk row copy instead of element-by-element loop
                matrix.SetRow(i, embedding);
            }
            return matrix;
        }

        /// <inheritdoc/>
        public virtual Task<Matrix<T>> EmbedBatchAsync(IEnumerable<string> texts)
        {
            return Task.FromResult(EmbedBatch(texts));
        }

        /// <summary>
        /// Applies the configured pooling strategy to convert token-level outputs into a sentence representation.
        /// </summary>
        /// <param name="output">The 3D tensor of token representations [batch, seq, dim].</param>
        /// <returns>A single pooled vector for each sentence.</returns>
        protected virtual Vector<T> PoolOutput(Tensor<T> output)
        {
            if (output.Shape.Length != 2 && output.Shape.Length != 3)
                throw new ArgumentException($"PoolOutput expects Rank 2 [Seq, Dim] or Rank 3 [Batch, Seq, Dim] tensor, but got Rank {output.Shape.Length}.");

            int seqLen = output.Shape.Length == 3 ? output.Shape[1] : output.Shape[0];
            int dim = output.Shape.Length == 3 ? output.Shape[2] : output.Shape[1];

            // Normalize to 2D [seqLen, dim] for Engine operations (take batch index 0 for rank 3)
            Tensor<T> seq2D;
            if (output.Shape.Length == 3)
            {
                // Extract first batch: copy [seqLen * dim] elements from offset 0
                var data = new T[seqLen * dim];
                output.Data.Span.Slice(0, seqLen * dim).CopyTo(data);
                seq2D = new Tensor<T>(data, [seqLen, dim]);
            }
            else
            {
                seq2D = output;
            }

            Vector<T> result;

            if (_poolingStrategy == EmbeddingPoolingStrategy.ClsToken)
            {
                // Extract first row [dim] using Engine-friendly bulk copy
                var clsData = new T[dim];
                seq2D.Data.Span.Slice(0, dim).CopyTo(clsData);
                result = new Vector<T>(clsData);
            }
            else if (_poolingStrategy == EmbeddingPoolingStrategy.Mean)
            {
                // Engine-accelerated mean reduction along sequence axis (axis 0)
                var meanTensor = Engine.ReduceMean(seq2D, [0], keepDims: false);
                result = meanTensor.Reshape(dim).ToVector();
            }
            else if (_poolingStrategy == EmbeddingPoolingStrategy.Max)
            {
                // Engine-accelerated max reduction along sequence axis (axis 0)
                var maxTensor = Engine.ReduceMax(seq2D, [0], keepDims: false, out _);
                result = maxTensor.Reshape(dim).ToVector();
            }
            else
            {
                result = new Vector<T>(dim);
            }

            return result.SafeNormalize();
        }

        /// <summary>
        /// Pools every sequence in a token-level output while preserving the batch axis.
        /// </summary>
        /// <param name="output">A <c>[Seq, Dim]</c> or <c>[Batch, Seq, Dim]</c> tensor.</param>
        /// <returns>A normalized <c>[1, Dim]</c> or <c>[Batch, Dim]</c> tensor.</returns>
        protected Tensor<T> PoolBatchOutput(Tensor<T> output)
        {
            if (output.Shape.Length == 2)
            {
                var pooled = PoolOutput(output);
                return Tensor<T>.FromVector(pooled, [1, pooled.Length]);
            }

            if (output.Shape.Length != 3)
                throw new ArgumentException($"PoolBatchOutput expects Rank 2 [Seq, Dim] or Rank 3 [Batch, Seq, Dim] tensor, but got Rank {output.Shape.Length}.");

            int batchSize = output.Shape[0];
            int sequenceLength = output.Shape[1];
            int dimension = output.Shape[2];
            int sequenceSize = sequenceLength * dimension;
            var pooledData = new T[batchSize * dimension];

            for (int batch = 0; batch < batchSize; batch++)
            {
                var sequenceData = new T[sequenceSize];
                output.Data.Span.Slice(batch * sequenceSize, sequenceSize).CopyTo(sequenceData);
                var pooled = PoolOutput(new Tensor<T>(sequenceData, [sequenceLength, dimension]));
                pooled.AsSpan().CopyTo(pooledData.AsSpan(batch * dimension, dimension));
            }

            return new Tensor<T>(pooledData, [batchSize, dimension]);
        }

        /// <inheritdoc/>
        protected override Tensor<T> PredictCore(Tensor<T> input)
        {

            return Accelerate(input, () =>
            {
                Tensor<T> current = input;
                foreach (var layer in Layers)
                {
                    current = layer.Forward(current);
                }
                return current;
            });
        }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.

        /// <summary>
        /// Returns metadata about the transformer network configuration.
        /// </summary>
        public override ModelMetadata<T> GetModelMetadata()
        {
            return new ModelMetadata<T>
            {
                Name = "TransformerEmbeddingNetwork",
                Description = "Customizable Transformer-based embedding foundation",
                Complexity = ParameterCount,
                AdditionalInfo = new Dictionary<string, object>
                {
                    { "EmbeddingDimension", _embeddingDimension },
                    { "NumLayers", _numLayers },
                    { "NumHeads", _numHeads },
                    { "EmbeddingPoolingStrategy", _poolingStrategy.ToString() }
                }
            };
        }

        /// <inheritdoc/>


        /// <inheritdoc/>


        #endregion

    }
}
