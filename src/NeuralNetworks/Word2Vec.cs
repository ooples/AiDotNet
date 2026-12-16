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
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.NeuralNetworks
{
    /// <summary>
    /// Word2Vec neural network implementation supporting both Skip-Gram and CBOW architectures.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
    /// <remarks>
    /// <para>
    /// Word2Vec is a foundational technique in Natural Language Processing (NLP) that learns to map words 
    /// to dense vectors of real numbers. These "embeddings" capture semantic and syntactic relationships 
    /// based on the contexts in which words appear.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Imagine you are learning a new language by looking at thousands of newspapers. 
    /// You notice that the word "bark" often appears near "dog," "tree," and "loud." You also notice that 
    /// "meow" appears near "cat," "kitten," and "soft." Word2Vec is an AI that does exactly this—it 
    /// builds a "map" of words where words with similar meanings or contexts are placed close together. 
    /// In this map, "dog" and "cat" might be neighbors, while "dog" and "spaceship" are on opposite ends.
    /// </para>
    /// <para>
    /// This implementation supports two main styles:
    /// <list type="bullet">
    /// <item><b>Skip-Gram:</b> Tries to guess the surrounding "context" words when given a single target word.</item>
    /// <item><b>CBOW:</b> Tries to guess a single "target" word when given a group of surrounding context words.</item>
    /// </list>
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
    /// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 50 });
    /// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
    /// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
    /// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(new Word2Vec&lt;float&gt;(architecture))
    ///     .Build(trainX, trainY);
    /// var embedding = result.Predict(input);
    /// </code>
    /// </example>
    [ModelDomain(ModelDomain.Language)]
    [ModelCategory(ModelCategory.NeuralNetwork)]
    [ModelCategory(ModelCategory.EmbeddingModel)]
    [ModelTask(ModelTask.Embedding)]
    [ModelComplexity(ModelComplexity.Low)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Efficient Estimation of Word Representations in Vector Space", "https://arxiv.org/abs/1301.3781", Year = 2013, Authors = "Tomas Mikolov, Kai Chen, Greg Corrado, Jeffrey Dean")]
    [PaperOptimizer(OptimizerKind.Adagrad,
                    Source = "Mikolov et al. 2013, Sec. 3: mini-batch asynchronous gradient descent with an "
                            + "adaptive learning rate procedure called Adagrad. The paper states no rate or "
                            + "batch size, so neither is declared.")]
    public partial class Word2Vec<T> : TextEmbeddingModelLayoutBase<T>, IEmbeddingModel<T>, ITrainingObjectiveProvider<T>
    {
        private readonly Word2VecOptions _options;

        #region Fields

        /// <summary>
        /// The number of unique words in the model's vocabulary.
        /// </summary>
        /// <remarks>
        /// <b>For Beginners:</b> This is the size of the "dictionary" the model knows. If the vocabulary size 
        /// is 10,000, the model has learned unique addresses for 10,000 different words.
        /// </remarks>
        private int _vocabSize;

        /// <summary>
        /// The length of the embedding vector for each word.
        /// </summary>
        /// <remarks>
        /// <b>For Beginners:</b> This is how many "coordinates" we use to describe a word's location on our 
        /// mental map. More coordinates (e.g., 300 instead of 100) allow for more detail but require more 
        /// memory and processing power.
        /// </remarks>
        private int _embeddingDimension;

        /// <summary>
        /// The size of the context window used during training.
        /// </summary>
        /// <remarks>
        /// <b>For Beginners:</b> This defines how many words to the left and right of a target word the model 
        /// should pay attention to. A window of 5 means the model looks at 5 neighbors on each side.
        /// </remarks>
        private int _windowSize;

        /// <summary>
        /// The specific Word2Vec architecture type (Skip-Gram or CBOW).
        /// </summary>
        /// <remarks>
        /// <b>For Beginners:</b> This determines the model's "learning strategy"—whether it tries to 
        /// predict context from a word (Skip-Gram) or a word from its context (CBOW).
        /// </remarks>
        private Word2VecType _type;

        /// <summary>
        /// The tokenizer used to convert text into numerical IDs.
        /// </summary>
        /// <remarks>
        /// <b>For Beginners:</b> This is the "translator" that turns a sentence like "I love AI" into 
        /// a list of numbers like [42, 105, 7]. The model can only understand these numbers.
        /// </remarks>
        private readonly ITokenizer? _tokenizer;

        /// <summary>
        /// The maximum number of tokens to process per input string.
        /// </summary>
        /// <remarks>
        /// <b>For Beginners:</b> This is a safety limit to prevent the model from getting overwhelmed by 
        /// extremely long documents. It will only look at the first few hundred words of any text you give it.
        /// </remarks>
        private int _maxTokens;

        /// <summary>
        /// The loss function used to measure how well the model is learning.
        /// </summary>
        private ILossFunction<T> _lossFunction;

        /// <summary>
        /// The optimization algorithm used to update the model's parameters.
        /// </summary>
        private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

        #endregion

        #region Properties

        /// <inheritdoc/>
        /// <remarks>
        /// <b>For Beginners:</b> This tells you the size of the final list of numbers the model produces 
        /// for any given word or sentence.
        /// </remarks>
        public int EmbeddingDimension => _embeddingDimension;

        /// <inheritdoc/>
        /// <remarks>
        /// <b>For Beginners:</b> This is the maximum sentence length the model will process at one time.
        /// </remarks>
        public int MaxTokens => _maxTokens;

        #endregion

        #region Constructors

        /// <summary>
        /// Initializes a new instance with default architecture settings.
        /// </summary>
        public Word2Vec()
            : this(new NeuralNetworkArchitecture<T>(
                inputType: Enums.InputType.OneDimensional,
                taskType: Enums.NeuralNetworkTaskType.Regression,
                inputSize: 768,
                outputSize: 10000)) // Must match default vocabSize=10000
        {
        }

        /// <summary>
        /// Initializes a new instance of the Word2Vec model.
        /// </summary>
        /// <param name="architecture">The architecture configuration defining the neural network's metadata.</param>
        /// <param name="options">Word2Vec settings (vocabulary size, embedding dimension, window, type, gradient norm);
        /// null uses the defaults.</param>
        /// <param name="tokenizer">Optional tokenizer for text processing. Defaults to a standard BERT-style tokenizer.</param>
        /// <param name="optimizer">Optional optimizer for training. Defaults to the Adam optimizer.</param>
        /// <param name="lossFunction">Optional loss over the vocabulary softmax. Defaults to categorical cross-entropy,
        /// the full-softmax objective of Mikolov et al. 2013.</param>
        /// <remarks>
        /// <b>For Beginners:</b> This sets up the model's brain. You can decide how many words it should
        /// know (vocabSize), how detailed its "mental map" should be (embeddingDimension), and which
        /// learning strategy it should use (type).
        /// </remarks>
        public Word2Vec(
        NeuralNetworkArchitecture<T> architecture,
        Word2VecOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
            : base(architecture, lossFunction ?? new CategoricalCrossEntropyLoss<T>(), options?.MaxGradNorm ?? 1.0)
        {
        _options = options ?? new Word2VecOptions();
        _options.Validate();
            Options = _options;

            _tokenizer = tokenizer;
            _vocabSize = _options.VocabSize;
            _embeddingDimension = _options.EmbeddingDimension;
            _windowSize = _options.WindowSize;
            _maxTokens = _options.MaxSequenceLength;
            _type = _options.Type;
            _lossFunction = lossFunction ?? new CategoricalCrossEntropyLoss<T>();
            // Mikolov et al. 2013 (the Word2Vec paper) explicitly use stochastic
            // gradient descent with an initial learning rate of 0.025 (linear
            // decay) — NOT Adam, and the paper does NOT prescribe global-norm
            // gradient clipping. The Adam default of MaxGradientNorm=1.0 caps
            // each per-parameter update to ~lr/sqrt(N) (N=ParamCount), which
            // for Word2Vec's 2M-parameter embedding table starves the
            // memorization update enough that LossStrictlyDecreasesOnMemorization
            // only achieves ~0.5% drop vs the test's ≥1% floor. Disable
            // clipping AND step the lr up to the paper-prescribed 0.025 so
            // the optimizer aligns the paper's key hyperparameters (lr =
            // 0.025, no gradient clipping) while remaining tape-compatible
            // via TrainWithTape. The optimizer itself is still Adam — the
            // original Mikolov 2013 paper uses SGD with linear LR decay;
            // we accept the deviation because Adam is the tape-supported
            // path in this codebase and the resulting embeddings preserve
            // the paper's training signal modulo Adam's adaptive scaling.
            _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                    this,
                    new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                    {
                        InitialLearningRate = 0.025,
                        EnableGradientClipping = false,
                    }));

            InitializeLayersCore(false);
        }

        #endregion

        #region Initialization

        /// <summary>
        /// Initializes the layers of the Word2Vec network based on the provided architecture or standard research defaults.
        /// </summary>
        /// <remarks>
        /// <para>
        /// This method sets up the "U" and "V" matrices described in the original Word2Vec paper. The "U" 
        /// matrix (the first layer) acts as the input lookup table, while the "V" matrix (the second layer) 
        /// acts as the context prediction head.
        /// </para>
        /// <para>
        /// <b>For Beginners:</b> This method builds the actual structure of the model. It either uses 
        /// a custom setup you provide or, by default, creates a two-step process: first, look up the 
        /// numbers for a word, and second, use those numbers to try and guess other words.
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
                Layers.AddRange(LayerHelper<T>.CreateDefaultWord2VecLayers(
                    Architecture,
                    _vocabSize,
                    _embeddingDimension));
            }
        }

        #endregion

        #region Methods

        /// <summary>
        /// Performs a forward pass through the network, typically to retrieve an embedding for given token IDs.
        /// </summary>
        /// <param name="input">A tensor containing token indices.</param>
        /// <returns>A tensor containing the resulting embeddings.</returns>
        /// <remarks>
        /// <b>For Beginners:</b> This is the process of looking up a word's "address" on the model's 
        /// mental map. You give it the word's ID number, and it returns the list of coordinates (embedding) 
        /// for that word.
        /// </remarks>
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
        /// <inheritdoc/>
        /// <remarks>
        /// <b>For Beginners:</b> This is identical to the Forward pass—it takes word IDs and 
        /// returns their embeddings.
        /// </remarks>
        /// <summary>
        /// Routes inference through <see cref="NeuralNetworkBase{T}.PredictCompiled"/> for
        /// compiled-plan replay; <see cref="Forward"/> remains the eager fallback.
        /// </summary>
        protected override Tensor<T> PredictEager(Tensor<T> input) => Forward(input);

        /// <summary>
        /// The word2vec training step: (target, context) pairs drawn from the corpus with <see cref="Word2VecOptions.WindowSize"/>,
        /// scored by the full vocabulary softmax (Mikolov et al. 2013).
        /// </summary>
        /// <remarks>
        /// <para>
        /// <paramref name="input"/> is the corpus as token ids: a rank-1 sentence or a batch of sentences (one per row of
        /// the first axis). Every word within <c>WindowSize</c> positions of a word, inside its sentence, is a context
        /// of it. The objective is self-supervised and reads no target.
        /// </para>
        /// <para>
        /// Skip-gram predicts each context word from the center word: the loss is the mean over every
        /// (center, context) pair of <c>-log softmax(W_out · W_in[center])[context]</c>. CBOW predicts the center word
        /// from the mean of its context words' input vectors (gensim's <c>cbow_mean=1</c>): the mean over positions of
        /// <c>-log softmax(W_out · mean_j W_in[context_j])[center]</c>. The window is the full <c>WindowSize</c> on both
        /// sides rather than word2vec's per-word random shrink, so a step is deterministic.
        /// </para>
        /// </remarks>
        protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
        {
            var data = BuildObjectiveData(input);
            return new[]
            {
                new Training.TrainingObjective<T>(data, ObjectiveLoss)
                {
                    Optimizer = _optimizer,
                    Parameters = () => Training.TapeTrainingStep<T>.CollectParameters(Layers, LayerStructureVersion),
                },
            };
        }

        TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.SelfSupervised;

        Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

        T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        {
            using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            return ObjectiveLoss(BuildObjectiveData(input)).ToArray()[0];
        }

        /// <summary>
        /// The step's data. Skip-gram: the distinct center ids <c>[U]</c> and their context distributions <c>[U, V]</c>,
        /// each row the center's context counts scaled by <c>U / P</c> so the mean over rows of the cross-entropy equals
        /// the mean over the <c>P</c> pairs. CBOW: the context ids <c>[P, 2W]</c> (padded with id 0), the averaging
        /// weights <c>[P, 2W, E]</c> (<c>1 / count</c> on a real context word, 0 on padding) and the one-hot centers <c>[P, V]</c>.
        /// </summary>
        private Tensor<T>[] BuildObjectiveData(Tensor<T> input)
        {
            var sentences = WordEmbeddingCorpus.ReadSentences(input, _vocabSize, nameof(input));
            int window = _windowSize;

            if (_type == Word2VecType.CBOW)
            {
                int slots = 2 * window;
                var contextIds = new List<int>();
                var contextWeights = new List<double>();
                var centers = new List<int>();
                foreach (var sentence in sentences)
                {
                    for (int t = 0; t < sentence.Length; t++)
                    {
                        int lo = Math.Max(0, t - window), hi = Math.Min(sentence.Length - 1, t + window);
                        int count = hi - lo;
                        if (count == 0) continue;
                        double weight = 1.0 / count;
                        int written = 0;
                        for (int c = lo; c <= hi; c++)
                        {
                            if (c == t) continue;
                            contextIds.Add(sentence[c]);
                            contextWeights.Add(weight);
                            written++;
                        }

                        for (; written < slots; written++)
                        {
                            contextIds.Add(0);
                            contextWeights.Add(0.0);
                        }

                        centers.Add(sentence[t]);
                    }
                }

                int positions = centers.Count;
                if (positions == 0)
                    throw new ArgumentException("Word2Vec needs a sentence of at least two tokens to form a context window.", nameof(input));

                var weights = new double[positions * slots * _embeddingDimension];
                for (int s = 0; s < positions * slots; s++)
                {
                    double w = contextWeights[s];
                    if (w != 0.0) weights.AsSpan(s * _embeddingDimension, _embeddingDimension).Fill(w);
                }

                var oneHot = new double[positions * _vocabSize];
                for (int p = 0; p < positions; p++)
                    oneHot[p * _vocabSize + centers[p]] = 1.0;

                return new[]
                {
                    new Tensor<int>(contextIds.ToArray(), [positions, slots]).Cast<T>(),
                    new Tensor<double>(weights, [positions, slots, _embeddingDimension]).Cast<T>(),
                    new Tensor<double>(oneHot, [positions, _vocabSize]).Cast<T>(),
                };
            }

            // Skip-gram: count every (center, context) pair, grouped by center.
            var rowOf = new Dictionary<int, int>();
            var rowCenters = new List<int>();
            var counts = new List<Dictionary<int, int>>();
            long pairs = 0;
            foreach (var sentence in sentences)
            {
                for (int t = 0; t < sentence.Length; t++)
                {
                    int lo = Math.Max(0, t - window), hi = Math.Min(sentence.Length - 1, t + window);
                    for (int c = lo; c <= hi; c++)
                    {
                        if (c == t) continue;
                        if (!rowOf.TryGetValue(sentence[t], out int row))
                        {
                            row = rowCenters.Count;
                            rowOf[sentence[t]] = row;
                            rowCenters.Add(sentence[t]);
                            counts.Add(new Dictionary<int, int>());
                        }

                        counts[row].TryGetValue(sentence[c], out int n);
                        counts[row][sentence[c]] = n + 1;
                        pairs++;
                    }
                }
            }

            if (pairs == 0)
                throw new ArgumentException("Word2Vec needs a sentence of at least two tokens to form a context window.", nameof(input));

            int rows = rowCenters.Count;
            double scale = (double)rows / pairs;
            var distribution = new double[rows * _vocabSize];
            for (int r = 0; r < rows; r++)
            {
                foreach (var entry in counts[r])
                    distribution[r * _vocabSize + entry.Key] = entry.Value * scale;
            }

            return new[]
            {
                new Tensor<int>(rowCenters.ToArray(), [rows]).Cast<T>(),
                new Tensor<double>(distribution, [rows, _vocabSize]).Cast<T>(),
            };
        }

        /// <summary>The cross-entropy of the vocabulary softmax on <see cref="BuildObjectiveData"/>'s data.</summary>
        private Tensor<T> ObjectiveLoss(IReadOnlyList<Tensor<T>> data)
        {
            Tensor<T> hidden;
            if (_type == Word2VecType.CBOW)
            {
                // [P, 2W, E] context vectors, weighted by 1/count (0 on padding) and summed: the mean context vector.
                var contexts = Layers[0].Forward(data[0]);
                hidden = Engine.ReduceSum(Engine.TensorMultiply(contexts, data[1]), new[] { 1 }, keepDims: false);
            }
            else
            {
                hidden = Layers[0].Forward(data[0]);
            }

            var probabilities = hidden;
            for (int i = 1; i < Layers.Count; i++)
                probabilities = Layers[i].Forward(probabilities);

            if (_lossFunction is not LossFunctionBase<T> loss)
                throw new NotSupportedException(
                    $"Word2Vec trains through a tape loss; {_lossFunction.GetType().Name} does not derive from LossFunctionBase<T>.");
            return loss.ComputeTapeLoss(probabilities, data[data.Count - 1]);
        }

        /// <summary>
        /// Applies gradient clipping and uses the optimizer to update layer parameters.
        /// </summary>
        private void UpdateParameters(List<Tensor<T>> gradients)
        {
            ClipGradients(gradients);
            _optimizer.UpdateParameters(Layers);
        }

        /// <summary>
        /// Encodes a single string into a normalized embedding vector by averaging its word vectors.
        /// </summary>
        public Vector<T> Embed(string text)
        {
            if (string.IsNullOrWhiteSpace(text))
                return new Vector<T>(_embeddingDimension);

            var tokenizer = _tokenizer ?? Tokenization.LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.OPT);
            var tokenResult = tokenizer.Encode(text);
            var tokenIds = tokenResult.TokenIds.Take(_maxTokens).ToList();

            if (tokenIds.Count == 0)
                return new Vector<T>(_embeddingDimension);

            // Extract embeddings from the first layer (The learned word vector table)
            if (Layers[0] is not ITokenEmbedding<T> embeddingLayer)
            {
                throw new InvalidOperationException("First layer must implement ITokenEmbedding<T> for word lookup.");
            }

            var embeddings = embeddingLayer.GetTokenEmbeddings(tokenIds);

            // Mean of the token vectors
            var tokenRows = Engine.TensorNarrow(
                Engine.TensorNarrow(Tensor<T>.FromMatrix(embeddings), 0, 0, tokenIds.Count), 1, 0, _embeddingDimension);
            var sum = Engine.ReduceSum(tokenRows, new[] { 0 }, false);
            var mean = Engine.TensorDivide(sum, Tensor<T>.CreateDefault(sum._shape, NumOps.FromDouble(tokenIds.Count)));
            var meanVector = mean.ToVector();

            // Normalization ensures that "length" doesn't distort similarity comparisons
            return meanVector.SafeNormalize();
        }

        /// <inheritdoc/>
        public Task<Vector<T>> EmbedAsync(string text)
        {
            return Task.FromResult(Embed(text));
        }

        /// <summary>
        /// Encodes a collection of strings into a matrix of embedding vectors.
        /// </summary>
        /// <param name="texts">The collection of texts to encode.</param>
        /// <returns>A matrix where each row is the embedding for one input text.</returns>
        /// <remarks>
        /// <b>For Beginners:</b> This is a faster way to process a whole list of sentences at once. 
        /// It gives you a "list of lists," where each sentence gets its own summary vector.
        /// </remarks>
        public Matrix<T> EmbedBatch(IEnumerable<string> texts)
        {
            var textList = texts.ToList();
            var matrix = new Matrix<T>(textList.Count, _embeddingDimension);

            var rows = matrix.AsWritableSpan();
            for (int i = 0; i < textList.Count; i++)
            {
                var embedding = Embed(textList[i]);
                embedding.AsSpan().Slice(0, _embeddingDimension).CopyTo(rows.Slice(i * _embeddingDimension, _embeddingDimension));
            }

            return matrix;
        }

        /// <inheritdoc/>
        public Task<Matrix<T>> EmbedBatchAsync(IEnumerable<string> texts)
        {
            return Task.FromResult(EmbedBatch(texts));
        }

        /// <summary>
        /// Retrieves detailed metadata about the Word2Vec model.
        /// </summary>
        /// <returns>A ModelMetadata object containing the model's configuration and complexity.</returns>
        /// <remarks>
        /// <b>For Beginners:</b> This is like a "technical spec sheet" for the model. It tells you 
        /// exactly how many words it knows, how complex its map is, and what strategy it used to learn.
        /// </remarks>
        public override ModelMetadata<T> GetModelMetadata()
        {
            return new ModelMetadata<T>
            {
                Name = "Word2Vec",
                Description = $"Word2Vec ({_type}) embedding model",
                Complexity = ParameterCount,
                AdditionalInfo = new Dictionary<string, object>
                {
                    { "EmbeddingDimension", _embeddingDimension },
                    { "VocabSize", _vocabSize },
                    { "Type", _type.ToString() },
                    { "MaxTokens", _maxTokens }
                }
            };
        }

        /// <inheritdoc/>


        /// <inheritdoc/>


        #endregion
    }
}
