using AiDotNet.Optimizers;
using AiDotNet.LearningRateSchedulers;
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
    /// FastText neural network implementation, an extension of Word2Vec that considers subword information.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
    /// <remarks>
    /// <para>
    /// FastText is a library for learning of word representations and sentence classification. It improves 
    /// upon the original Word2Vec by representing each word as a bag of character n-grams. This approach 
    /// allows the model to compute word representations for words that did not appear in the training data 
    /// (out-of-vocabulary words).
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Most models see words like "playing" and "played" as completely different things. 
    /// FastText is smarter: it breaks words into pieces (like "play", "ing", and "ed"). Because it knows what 
    /// "play" means, it can guess the meaning of a new word like "player" even if it has never seen it before. 
    /// It's like a person who can understand a complex new word by looking at its root and its suffix.
    /// </para>
    /// <para>
    /// With default layers, <c>Predict</c> returns probabilities, one per class adding up to 1. It returns raw scores (any
    /// real number) only when a loss that reads raw scores is passed to the constructor, such as
    /// <see cref="AiDotNet.LossFunctions.CrossEntropyWithLogitsLoss{T}"/>. Your own layers decide for themselves, and a
    /// network loaded from a file answers with the layers in that file.
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
    /// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 50 });
    /// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
    /// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
    /// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(new FastText&lt;float&gt;(architecture))
    ///     .Build(trainX, trainY);
    /// var embedding = result.Predict(input);
    /// </code>
    /// </example>
    [ModelDomain(ModelDomain.Language)]
    [ModelCategory(ModelCategory.NeuralNetwork)]
    [ModelCategory(ModelCategory.EmbeddingModel)]
    [ModelTask(ModelTask.Embedding)]
    [ModelTask(ModelTask.Classification)]
    [ModelComplexity(ModelComplexity.Low)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Enriching Word Vectors with Subword Information", "https://arxiv.org/abs/1607.04606", Year = 2017, Authors = "Piotr Bojanowski, Edouard Grave, Armand Joulin, Tomas Mikolov")]
    [PaperOptimizer(OptimizerKind.Sgd, LearningRate = 0.05,
                    Source = "Bojanowski et al. 2017, Sec. 4.2 (Optimization) and Sec. 4.3: SGD with a linearly decaying step size, initial rate 0.05 for the proposed model (skipgram uses 0.025). Verified against the paper.")]
    public partial class FastText<T> : TextEmbeddingModelLayoutBase<T>, IEmbeddingModel<T>
    {
        private readonly FastTextOptions _options;

        #region Fields

        /// <summary>
        /// The size of the full-word vocabulary.
        /// </summary>
        private int _vocabSize;

        /// <summary>
        /// The number of "buckets" used to store subword (n-gram) information.
        /// </summary>
        private int _bucketSize;

        /// <summary>
        /// The dimensionality of the embedding vectors.
        /// </summary>
        private int _embeddingDimension;


        /// <summary>
        /// The tokenizer used to process text input.
        /// </summary>
        private readonly ITokenizer? _tokenizer;

        /// <summary>
        /// The maximum number of tokens to process per input string.
        /// </summary>
        private int _maxTokens;

        /// <summary>
        /// The loss function used during training.
        /// </summary>
        private ILossFunction<T> _lossFunction;

        /// <summary>
        /// The optimizer used to update the model's parameters.
        /// </summary>
        private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

        #endregion

        #region Properties

        /// <inheritdoc/>
        public int EmbeddingDimension => _embeddingDimension;

        /// <inheritdoc/>
        public int MaxTokens => _maxTokens;

        #endregion

        #region Constructors

        /// <summary>
        /// Initializes a new instance with default architecture settings.
        /// </summary>
    public FastText()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 768,
            outputSize: 10000)) // Must match default vocabSize=10000
    {
    }

        /// <summary>
        /// Initializes a new instance of the FastText model.
        /// </summary>
        /// <param name="architecture">The configuration defining the model metadata.</param>
        /// <param name="tokenizer">Optional tokenizer for text processing.</param>
        /// <param name="optimizer">Optional optimizer for training.</param>
        /// <param name="vocabSize">The size of the vocabulary (default: 10000).</param>
        /// <param name="bucketSize">The number of subword buckets (default: 2,000,000, the value used by the paper).</param>
        /// <param name="embeddingDimension">The dimension of the word vectors (default: 100).</param>
        /// <param name="maxTokens">The maximum tokens per sentence (default: 512).</param>
        /// <param name="lossFunction">Optional loss function. Defaults to Binary Cross Entropy.</param>
        /// <param name="maxGradNorm">Maximum gradient norm for stability (default: 1.0).</param>
    public FastText(
        NeuralNetworkArchitecture<T> architecture,
        FastTextOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
            : base(architecture, lossFunction ?? new CategoricalCrossEntropyLoss<T>(), options?.MaxGradNorm ?? 1.0)
        {
        _options = options ?? new FastTextOptions();
        _options.Validate();
            Options = _options;
            _tokenizer = tokenizer;
            _vocabSize = _options.VocabSize;
            _bucketSize = _options.BucketSize;
            _embeddingDimension = _options.EmbeddingDimension;
            _maxTokens = _options.MaxSequenceLength;
            // FastText's head is a vocab-wide SoftmaxActivation; its training objective is
            // the multinomial cross-entropy over classes (Joulin et al. 2016 "Bag of Tricks"
            // minimizes softmax NLL). The previous BinaryCrossEntropyLoss treats each of the
            // 10000 softmax outputs as an INDEPENDENT binary target, so its gradient fights
            // the softmax's sum-to-one constraint (it pushes every class toward ~0.5, which a
            // distribution can never satisfy) — the loss barely moves and, with more steps,
            // the conflicting updates degrade it (the LossStrictlyDecreases / MoreData
            // failures). CategoricalCrossEntropyLoss is the correct softmax-classifier pairing
            // (codebase convention: SoftmaxActivation + CategoricalCrossEntropyLoss).
            _lossFunction = lossFunction ?? new CategoricalCrossEntropyLoss<T>();
            _optimizer = optimizer
                ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
                ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

            InitializeLayersCore(false);
        }

        #endregion

        #region Initialization

        /// <summary>
        /// Configures the layers needed for FastText, including word and subword embedding tables.
        /// </summary>
        /// <remarks>
        /// <para>
        /// This method initializes:
        /// 1. A standard Word Embedding table (Layer 0).
        /// 2. A large N-gram Embedding table (Layer 1) using the hashing trick.
        /// 3. A projection head used for training.
        /// </para>
        /// <para>
        /// <b>For Beginners:</b> This method builds the internal storage for the model. It creates 
        /// two main "dictionaries"—one for whole words and a much larger one for word fragments. 
        /// These are used together to understand sentences.
        /// </para>
        /// </remarks>
        protected override void InitializeLayers()
        {
            InitializeLayersCore(true);
        }

        private void InitializeLayersCore(bool useVirtualValidation)
        {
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
                var layers = LayerHelper<T>.CreateDefaultFastTextLayers(
                    Architecture,
                    _vocabSize,
                    _bucketSize,
                    _embeddingDimension).ToList();

                // A loss that applies the softmax itself reads raw scores, so the network then predicts raw scores.
                if (NeuralNetworkHelper<T>.GetHeadActivation(
                        NeuralNetworkTaskType.MultiClassClassification, _lossFunction, new SoftmaxActivation<T>()) is IdentityActivation<T>)
                {
                    layers.RemoveAt(layers.Count - 1);
                }

                Layers.AddRange(layers);
            }
        }


        #endregion

        #region Methods

        /// <summary>
        /// Performs a forward pass to retrieve representations.
        /// </summary>
        public Tensor<T> Forward(Tensor<T> input)
        {

            Tensor<T> output = input;
            foreach (var layer in Layers)
            {
                output = layer.Forward(output);
            }

            return output;
        }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
        /// <summary>
        /// Routes inference through <see cref="NeuralNetworkBase{T}.PredictCompiled"/> for
        /// compiled-plan replay; <see cref="Forward"/> remains the eager fallback.
        /// </summary>
        protected override Tensor<T> PredictEager(Tensor<T> input) => Forward(input);

        /// <summary>
        /// Turns text into a robust embedding vector using both word and subword information.
        /// </summary>
        /// <remarks>
        /// <b>For Beginners:</b> This is the final step where the model summarizes your text. 
        /// It looks at the meaning of every word and the meaning of every word fragment (like roots 
        /// and suffixes), averages them all together, and gives you one final "meaning coordinate" 
        /// for the entire sentence.
        /// </remarks>
        public Vector<T> Embed(string text)
        {
            if (string.IsNullOrWhiteSpace(text))
                return new Vector<T>(_embeddingDimension);

            var tokenizer = _tokenizer ?? Tokenization.LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.OPT);
            var tokenResult = tokenizer.Encode(text);
            var tokenIds = tokenResult.TokenIds.Take(_maxTokens).ToList();
            var tokens = tokenResult.Tokens.Take(_maxTokens).ToList();

            if (tokenIds.Count == 0)
                return new Vector<T>(_embeddingDimension);

            var inputVec = new Vector<T>(tokenIds.Select(id => NumOps.FromDouble(id)).ToArray());
            var inputTensor = Tensor<T>.FromVector(inputVec, [tokenIds.Count]);

            // Words and subwords are both looked up from the SAME table -- Layers[0], the chain's
            // (vocabSize + bucketSize) x dim input matrix -- and averaged into one hidden vector.
            // Both are indexed from the original tokens, never one from the other's output.
            if (Layers[0] is not FastTextEmbeddingLayer<T> featureBag)
                throw new InvalidOperationException(
                    "FastText's native input layer must be FastTextEmbeddingLayer.");

            var wordEmbeds = featureBag.LookupFeatures(inputTensor);

            // Every component (word row, then its n-gram rows) is averaged into one hidden vector.
            var components = new List<Tensor<T>>();
            int totalComponents = 0;

            for (int s = 0; s < tokenIds.Count; s++)
            {
                // Add word embedding
                components.Add(Engine.TensorSlice(wordEmbeds, [s, 0], [1, _embeddingDimension]));
                totalComponents++;

                // Add n-gram embeddings
                // MaxNgramLength = 0 turns subwords off (FastTextOptions.Validate): the word embedding alone.
                var ngrams = _options.MaxNgramLength == 0
                    ? new List<string>()
                    : GetCharacterNGrams(tokens[s], _options.MinNgramLength, _options.MaxNgramLength);
                if (ngrams.Count > 0)
                {
                    // Subword ids live ABOVE the word ids in the one shared table, matching
                    // fastText's (nwords + bucket) x dim input matrix: words occupy
                    // [0, _vocabSize), hashed n-grams [_vocabSize, _vocabSize + _bucketSize).
                    var ngramIndices = ngrams
                        // fastText's own FNV-1a, stable across processes: string.GetHashCode() is randomized per
                        // process, so a reloaded model read different buckets, and Math.Abs(int.MinValue) overflowed
                        // to a negative id (#2361).
                        .Select(ng => _vocabSize + AiDotNet.Helpers.StableHash.Index(ng, _bucketSize))
                        .ToArray();
                    var ngramInputTensor = new Tensor<int>(ngramIndices, [ngrams.Count]).Cast<T>();
                    var ngramEmbeds = featureBag.LookupFeatures(ngramInputTensor);

                    components.Add(Engine.TensorSlice(ngramEmbeds, [0, 0], [ngrams.Count, _embeddingDimension]));
                    totalComponents += ngrams.Count;
                }
            }

            var meanVector = new Vector<T>(_embeddingDimension);
            if (_embeddingDimension > 0)
            {
                var sumVector = Engine.ReduceSum(Engine.TensorConcatenate(components.ToArray(), 0), new[] { 0 }, keepDims: false);
                Engine.TensorDivideScalar(sumVector, NumOps.FromDouble(totalComponents)).CopyTo(meanVector.AsWritableSpan());
            }

            // Normalization ensures that "length" doesn't distort similarity comparisons
            return meanVector.SafeNormalize();
        }

        /// <inheritdoc/>
        public Task<Vector<T>> EmbedAsync(string text)
        {
            return Task.FromResult(Embed(text));
        }

        private List<string> GetCharacterNGrams(string word, int minN, int maxN)
        {
            var ngrams = new List<string>();
            string decoratedWord = "<" + word + ">";

            for (int n = minN; n <= maxN; n++)
            {
                for (int i = 0; i <= decoratedWord.Length - n; i++)
                {
                    ngrams.Add(decoratedWord.Substring(i, n));
                }
            }

            return ngrams;
        }

        /// <summary>
        /// Encodes a batch of texts for high-throughput processing.
        /// </summary>
        /// <param name="texts">The texts to encode.</param>
        /// <returns>A matrix where each row is the embedding for one input text.</returns>
        public Matrix<T> EmbedBatch(IEnumerable<string> texts)
        {
            var textList = texts.ToList();
            var result = new Matrix<T>(textList.Count, _embeddingDimension);

            var destination = result.AsWritableSpan();
            for (int i = 0; i < textList.Count; i++)
            {
                var embedding = Embed(textList[i]);
                embedding.AsSpan().Slice(0, _embeddingDimension).CopyTo(destination.Slice(i * _embeddingDimension, _embeddingDimension));
            }

            return result;
        }

        /// <inheritdoc/>
        public Task<Matrix<T>> EmbedBatchAsync(IEnumerable<string> texts)
        {
            return Task.FromResult(EmbedBatch(texts));
        }

        /// <summary>
        /// Retrieves detailed metadata about the FastText model configuration.
        /// </summary>
        public override ModelMetadata<T> GetModelMetadata()
        {
            return new ModelMetadata<T>
            {
                Name = "FastText",
                Description = "FastText embedding model with subword support",
                Complexity = ParameterCount,
                AdditionalInfo = new Dictionary<string, object>
                {
                    { "EmbeddingDimension", _embeddingDimension },
                    { "VocabSize", _vocabSize },
                    { "BucketSize", _bucketSize },
                    { "MinNgramLength", _options.MinNgramLength },
                    { "MaxNgramLength", _options.MaxNgramLength },
                    { "MaxTokens", _maxTokens }
                }
            };
        }

        /// <inheritdoc/>


        /// <inheritdoc/>


        #endregion
    }
}
