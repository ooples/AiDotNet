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
using AiDotNet.Optimizers;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks
{
    /// <summary>
    /// GloVe (Global Vectors for Word Representation) neural network implementation.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
    /// <remarks>
    /// <para>
    /// GloVe is an unsupervised learning algorithm for obtaining vector representations for words. 
    /// Training is performed on aggregated global word-word co-occurrence statistics from a corpus, 
    /// and the resulting representations showcase interesting linear substructures of the word vector space.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> If Word2Vec is like a student learning from reading newspapers one page at a time, 
    /// GloVe is like a researcher who looks at the entire library all at once. It builds a giant table 
    /// showing how often every word in the dictionary appears near every other word. It then uses 
    /// clever math to find the best "address" for each word so that the distance between addresses 
    /// matches those counts perfectly.
    /// </para>
    /// <para>
    /// The GloVe model is famous for its ability to solve word analogies, like: 
    /// "King - Man + Woman = Queen."
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
    /// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 50 });
    /// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
    /// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
    /// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(new GloVe&lt;float&gt;(architecture))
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
    [ResearchPaper("GloVe: Global Vectors for Word Representation", "https://nlp.stanford.edu/pubs/glove.pdf", Year = 2014, Authors = "Jeffrey Pennington, Richard Socher, Christopher D. Manning")]
    public partial class GloVe<T> : TextEmbeddingModelLayoutBase<T>, IEmbeddingModel<T>, ITrainingObjectiveProvider<T>
    {
        private readonly GloVeOptions _options;

        #region Fields

        /// <summary>
        /// The number of unique words the model is capable of representing.
        /// </summary>
        /// <remarks>
        /// <b>For Beginners:</b> This is the size of the model's vocabulary. If this is 10,000, 
        /// the model has learned a unique coordinate for 10,000 different words.
        /// </remarks>
        private int _vocabSize;

        /// <summary>
        /// The number of dimensions in the learned word vector space.
        /// </summary>
        /// <remarks>
        /// <b>For Beginners:</b> This is the number of coordinates used to describe each word. 
        /// More dimensions (like 300) allow the model to capture more subtle nuances in meaning 
        /// but make the model larger and slower.
        /// </remarks>
        private int _embeddingDimension;

        /// <summary>
        /// The tokenizer used to map text strings to numerical IDs.
        /// </summary>
        private readonly ITokenizer? _tokenizer;

        /// <summary>
        /// Cached fallback tokenizer to avoid per-call creation.
        /// </summary>
        private ITokenizer? _fallbackTokenizer;

        /// <summary>
        /// The maximum number of tokens to process per input.
        /// </summary>
        /// <remarks>
        /// <b>For Beginners:</b> This is the sentence length limit. It keeps the model efficient 
        /// by only looking at the first part of very long texts.
        /// </remarks>
        private int _maxTokens;

        /// <summary>
        /// The loss function used to evaluate training progress.
        /// </summary>
        /// <remarks>
        /// <b>For Beginners:</b> This is the scorekeeper. It tells the model how close its guessed 
        /// word distances are to the actual counts from the library.
        /// </remarks>
        private ILossFunction<T> _lossFunction;

        /// <summary>
        /// The optimization algorithm used to refine the word vectors.
        /// </summary>
        /// <remarks>
        /// <b>For Beginners:</b> This is the coach that tells the model exactly how to move its 
        /// word coordinates to improve its score.
        /// </remarks>
        private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

        #endregion

        #region Properties

        /// <inheritdoc/>
        /// <remarks>
        /// <b>For Beginners:</b> This returns the number of coordinates used for each word's "address."
        /// </remarks>
        public int EmbeddingDimension => _embeddingDimension;

        /// <inheritdoc/>
        /// <remarks>
        /// <b>For Beginners:</b> This is the sentence length limit for the model.
        /// </remarks>
        public int MaxTokens => _maxTokens;

        #endregion

        #region Constructors

        /// <summary>
        /// Initializes a new instance of the GloVe embedding model.
        /// </summary>
        /// <summary>
        /// Initializes a new instance with default architecture settings.
        /// </summary>
        /// <remarks>
        /// Defaults follow Pennington, Socher, Manning (2014), "GloVe: Global
        /// Vectors for Word Representation":
        /// <list type="bullet">
        ///   <item>Embedding dimension d = 100 (paper Table 2 reports d ∈ {50, 100, 200, 300};
        ///         d = 100 is one of the four standard reported sizes).</item>
        ///   <item>Output size = embedding dimension (the paper's final word vector,
        ///         per Section 4.3 footnote 5: "We sum W and W̃").</item>
        ///   <item>Vocabulary 10,000 — within the paper's "Symmetric vs asymmetric
        ///         context" experiments (which used vocabularies of various sizes).
        ///         Production callers should pass <c>vocabSize</c> = 400K to match the
        ///         largest paper experiment on Common Crawl 42B.</item>
        /// </list>
        /// <para>
        /// <b>Breaking change vs. earlier in this branch:</b> the parameterless
        /// constructor previously defaulted <c>inputSize</c>/<c>outputSize</c> to
        /// <c>768</c> (the BERT-base hidden width, which is unrelated to GloVe).
        /// It now defaults to <c>100</c> to match the paper. Callers that
        /// relied on the old 768-dim default must opt in explicitly:
        /// <c>new GloVe&lt;T&gt;(new NeuralNetworkArchitecture&lt;T&gt;(... inputSize: 768, outputSize: 768))</c>.
        /// Use <see cref="CreateBertCompatible"/> for that exact configuration.
        /// </para>
        /// </remarks>
        public GloVe()
            : this(new NeuralNetworkArchitecture<T>(
                inputType: Enums.InputType.OneDimensional,
                taskType: Enums.NeuralNetworkTaskType.Regression,
                inputSize: 100,
                outputSize: 100))
        {
        }

        /// <summary>
        /// Creates a GloVe instance with the legacy 768-dim default that this
        /// project's parameterless constructor used before the paper-faithful
        /// <c>d = 100</c> switch. Provided as an explicit opt-in so consumers
        /// that depended on the previous 768-dim default can keep building it
        /// in one line without having to spell out a full
        /// <see cref="NeuralNetworkArchitecture{T}"/>.
        /// </summary>
        /// <remarks>
        /// 768 is the BERT-base hidden width. It is not a GloVe-paper choice;
        /// it was an accidental project default. New code targeting the GloVe
        /// paper should use the parameterless constructor (d = 100) or pass
        /// d ∈ {50, 100, 200, 300} explicitly.
        /// </remarks>
        public static GloVe<T> CreateBertCompatible() =>
            new GloVe<T>(new NeuralNetworkArchitecture<T>(
                inputType: Enums.InputType.OneDimensional,
                taskType: Enums.NeuralNetworkTaskType.Regression,
                inputSize: 768,
                outputSize: 768));

        /// <summary>
        /// Initializes a new instance of the GloVe model.
        /// </summary>
        /// <param name="architecture">The configuration defining the model's metadata.</param>
        /// <param name="tokenizer">Optional tokenizer for text processing.</param>
        /// <param name="optimizer">Optional optimizer for training.</param>
        /// <param name="vocabSize">The size of the vocabulary (default: 10000).</param>
        /// <param name="embeddingDimension">The dimension of the word vectors (default: 100).</param>
        /// <param name="maxTokens">The maximum tokens per input (default: 512).</param>
        /// <param name="lossFunction">Optional loss function. Defaults to Mean Squared Error.</param>
        /// <param name="maxGradNorm">Maximum gradient norm for stability (default: 1.0).</param>
        /// <remarks>
        /// <b>For Beginners:</b> This constructor builds the framework for the model. You can
        /// decide how many words it should know and how detailed its "dictionary" should be.
        /// </remarks>
        public GloVe(
        NeuralNetworkArchitecture<T> architecture,
        GloVeOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
            : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), options?.MaxGradNorm ?? 1.0)
        {
        _options = options ?? new GloVeOptions();
        _options.Validate();
            Options = _options;
            _tokenizer = tokenizer;
            _vocabSize = _options.VocabSize;
            _embeddingDimension = _options.EmbeddingDimension;
            _maxTokens = _options.MaxSequenceLength;
            if (lossFunction is not null && lossFunction is not MeanSquaredErrorLoss<T>)
                throw new ArgumentException(UnsupportedLossMessage(lossFunction), nameof(lossFunction));
            _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
            // Paper-faithful default: Pennington et al. 2014, Section 4.4
            // ("Model Analysis: Vector Length and Context Size") — "we use
            // AdaGrad (Duchi et al. 2011) ... initial learning rate of 0.05".
            // Callers can override via the optimizer parameter to use Adam,
            // SGD, or any other gradient-based optimizer.
            _optimizer = optimizer ?? new AdagradOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdagradOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 0.05 });

            InitializeLayersCore(false);
        }

        #endregion

        #region Initialization

        /// <summary>
        /// Sets up the neural network layers required for the GloVe architecture.
        /// </summary>
        /// <remarks>
        /// <para>
        /// GloVe utilizes four primary learnable components: two embedding matrices (W and W_tilde) 
        /// and two bias vectors (b and b_tilde). This method initializes them as standard layers 
        /// to leverage the library's built-in GPU and AutoDiff support.
        /// </para>
        /// <para>
        /// <b>For Beginners:</b> This method creates the internal "books" the model uses to store its 
        /// knowledge. It creates two main lists of coordinates and two lists of "popularity scores" 
        /// for words, then combines them to find the most balanced representation.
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
                Layers.AddRange(LayerHelper<T>.CreateDefaultGloVeLayers(
                    Architecture,
                    _vocabSize,
                    _embeddingDimension));
            }
        }

        #endregion

        #region Methods

        /// <summary>
        /// Performs a forward pass to retrieve embeddings for given token IDs.
        /// </summary>
        /// <param name="input">A tensor containing token indices (rank-1 [seqLen]
        ///     or higher-rank with the sequence dim last).</param>
        /// <returns>A tensor of summed word + context embeddings shaped
        ///     <c>[..., embeddingDimension]</c>.</returns>
        /// <remarks>
        /// <para>
        /// Paper-faithful inference per Pennington et al. 2014, "GloVe: Global
        /// Vectors for Word Representation", Section 4.3 footnote 5: <i>"Since
        /// X is symmetric, W and W̃ are equivalent, differing only as a result
        /// of their random initializations; the two sets of vectors should
        /// perform equivalently. ... we use the sum W + W̃ as our word
        /// vectors."</i>
        /// </para>
        /// <para>
        /// Layers[0] = W (word matrix) and Layers[1] = W̃ (context matrix);
        /// Layers[2] = b and Layers[3] = b̃ are the paper's bias vectors that
        /// participate in the training objective (Eq. 8) but are <b>not</b>
        /// added at inference per the paper. They are stored so a future
        /// pair-objective trainer can use them; the inference path here only
        /// emits W + W̃, which is what every downstream NLP task consumes.
        /// </para>
        /// <para>
        /// <b>For Beginners:</b> GloVe stores two sets of word coordinates
        /// (W and W̃) and adds them together to form the final word vector
        /// — the paper found summing the two gives slightly better embeddings
        /// than picking one. That sum is what this method returns.
        /// </para>
        /// </remarks>
        public Tensor<T> Forward(Tensor<T> input)
        {

            // Paper Eq. (final), Section 4.3 footnote 5: w_i^(final) = W[i] + W̃[i]
            // The biases b and b̃ participate in the training objective (Eq. 8)
            // but are NOT added at inference time — that's the paper's recipe.
            // Engine.TensorAdd is tape-tracked so gradients flow back to both
            // embedding matrices during Train via the autodiff tape.
            var w = Layers[0].Forward(input);
            var wTilde = Layers[1].Forward(input);
            return Engine.TensorAdd(w, wTilde);
        }

        /// <inheritdoc />
        /// <remarks>
        /// Computes Pennington et al. (2014) Eq. 8 pair scores <c>w_iᵀ w̃_j + b_i + b̃_j</c> for each nonzero
        /// co-occurrence pair <c>(i, j)</c> in <paramref name="input"/> (shape <c>[N, 1]</c>, ordered by ascending
        /// <c>(i, j)</c>). Falls back to <see cref="Forward"/> when <paramref name="input"/> has fewer than two tokens
        /// (no context pairs exist).
        /// </remarks>
        public override Tensor<T> ForwardForTraining(Tensor<T> input)
        {
        int rows = input.Rank <= 1 ? 1 : input.Shape[0];
        if (rows == 0 || input.Length / rows < 2)
            {
                return Forward(input);
            }

            var data = BuildCooccurrenceData(input);
            var scores = ComputePairScores(data[0], data[1]);
            return Engine.Reshape(scores, new[] { scores.Length, 1 });
        }

        /// <summary>
        /// The GloVe training step: the weighted least-squares regression of Pennington et al. 2014, Eq. 8, over the
        /// co-occurrence counts of the corpus in <paramref name="input"/>.
        /// </summary>
        /// <remarks>
        /// <para>
        /// <paramref name="input"/> is the corpus as token ids: a rank-1 sentence or a batch of sentences (one per row of
        /// the first axis). The co-occurrence matrix is built as the Stanford <c>cooccur</c> tool builds it with a
        /// symmetric window: each pair of words <c>d ≤ WindowSize</c> positions apart in a sentence adds <c>1/d</c> to
        /// both <c>X_ij</c> and <c>X_ji</c>. The loss sums over the nonzero entries
        /// <c>J = Σ f(X_ij) (w_iᵀ w̃_j + b_i + b̃_j − log X_ij)²</c> with <c>f(x) = min(1, (x / XMax)^Alpha)</c>.
        /// The objective is self-supervised and reads no target.
        /// </para>
        /// </remarks>
        protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
        {
            var data = BuildCooccurrenceData(input);
            return new[]
            {
                new Training.TrainingObjective<T>(data, ObjectiveLoss)
                {
                    Optimizer = _optimizer,
                    Parameters = () => Training.TapeTrainingStep<T>.CollectParameters(Layers, LayerStructureVersion),
                },
            };
        }

        /// <summary>
        /// GloVe's objective is fixed: Eq. 8, a weighted least-squares regression on log co-occurrence counts. Only the
        /// squared-error loss describes it; any other loss would be accepted and then ignored by the training step.
        /// </summary>
        protected override void ValidateLossFunctionOverride(ILossFunction<T> lossFunction)
        {
            if (lossFunction is not MeanSquaredErrorLoss<T>)
                throw new ArgumentException(UnsupportedLossMessage(lossFunction), nameof(lossFunction));
        }

        private static string UnsupportedLossMessage(ILossFunction<T> lossFunction)
            => $"GloVe trains on its weighted least-squares objective (Pennington et al. 2014, Eq. 8); "
               + $"{lossFunction.GetType().Name} cannot replace it. Use MeanSquaredErrorLoss or no loss.";

        TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.SelfSupervised;

        Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

        T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        {
            using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            return ObjectiveLoss(BuildCooccurrenceData(input)).ToArray()[0];
        }

        /// <summary>
        /// The nonzero co-occurrence entries as four aligned <c>[N]</c> tensors: the word ids <c>i</c>, the context
        /// ids <c>j</c>, <c>log X_ij</c> and the weights <c>f(X_ij)</c>, in ascending <c>(i, j)</c> order.
        /// </summary>
        private Tensor<T>[] BuildCooccurrenceData(Tensor<T> input)
        {
            var counts = CountCooccurrences(WordEmbeddingCorpus.ReadSentences(input, _vocabSize, nameof(input)));

            // Eq. 8 regresses on the corpus counts X_ij. When the optimizer (or the facade's training loop) hands this
            // step a batch of the corpus's sentences, the batch's own counts are partial: two copies of a sentence
            // split across batches would each count X_ij = 1 where the corpus has 2. The pairs this batch contains
            // are therefore fitted with their corpus-wide counts, so the objective does not change with the batch size.
            if (NeuralNetworkBase<T>.TrainingSetInput is Tensor<T> corpus && !ReferenceEquals(corpus, input))
            {
                var global = CorpusCounts(corpus);
                var batchPairs = new List<long>(counts.Keys);
                foreach (long key in batchPairs)
                {
                    if (global.TryGetValue(key, out double corpusCount)) counts[key] = corpusCount;
                }
            }
            else if (NeuralNetworkBase<T>.EvaluationCorpusScale is double evalScale && evalScale > 0.0 && evalScale != 1.0)
            {
                // Held-out validation/test splits are typically smaller than the training split (e.g., 15% vs 70%),
                // which shifts raw log X_ij downward by log(N_train / N_eval) relative to the counts trained on.
                // Rescaling the held-out counts by the split-size ratio puts log X_ij on the training corpus's scale
                // while using only the held-out split's own co-occurrence pairs and relative frequencies.
                var evalPairs = new List<long>(counts.Keys);
                foreach (long key in evalPairs)
                {
                    counts[key] *= evalScale;
                }
            }


            return CooccurrenceTensors(counts, nameof(input));
        }

        // The corpus-wide counts of the training set the current fit batches, computed once per corpus.
        [AiDotNet.Attributes.Scratch]
        private WeakReference<Tensor<T>>? _countedCorpus;

        [AiDotNet.Attributes.Scratch]
        private SortedDictionary<long, double>? _corpusCounts;

        private SortedDictionary<long, double> CorpusCounts(Tensor<T> corpus)
        {
            if (_corpusCounts is not null && _countedCorpus is not null
                && _countedCorpus.TryGetTarget(out var counted) && ReferenceEquals(counted, corpus))
            {
                return _corpusCounts;
            }

            var counts = CountCooccurrences(WordEmbeddingCorpus.ReadSentences(corpus, _vocabSize, "corpus"));
            _countedCorpus = new WeakReference<Tensor<T>>(corpus);
            _corpusCounts = counts;
            return counts;
        }

        /// <summary>
        /// The co-occurrence counts of <paramref name="sentences"/>, keyed by <c>i * vocab + j</c>: each pair of words
        /// <c>d ≤ WindowSize</c> positions apart adds <c>1/d</c> to both <c>X_ij</c> and <c>X_ji</c>.
        /// </summary>
        private SortedDictionary<long, double> CountCooccurrences(int[][] sentences)
        {
            int window = _options.WindowSize;
            var counts = new SortedDictionary<long, double>();
            foreach (var sentence in sentences)
            {
                for (int j = 0; j < sentence.Length; j++)
                {
                    for (int d = 1; d <= window && j - d >= 0; d++)
                    {
                        double increment = 1.0 / d;
                        long forward = (long)sentence[j] * _vocabSize + sentence[j - d];
                        long backward = (long)sentence[j - d] * _vocabSize + sentence[j];
                        counts.TryGetValue(forward, out double xf);
                        counts[forward] = xf + increment;
                        counts.TryGetValue(backward, out double xb);
                        counts[backward] = xb + increment;
                    }
                }
            }

            return counts;
        }

        /// <summary>The nonzero entries of <paramref name="counts"/> as Eq. 8's aligned tensors.</summary>
        private Tensor<T>[] CooccurrenceTensors(SortedDictionary<long, double> counts, string paramName)
        {
            int n = counts.Count;
            if (n == 0)
                throw new ArgumentException("GloVe needs a sentence of at least two tokens to count a co-occurrence.", paramName);

            var words = new int[n];
            var contexts = new int[n];
            var logCounts = new double[n];
            var weights = new double[n];
            int k = 0;
            foreach (var entry in counts)
            {
                words[k] = (int)(entry.Key / _vocabSize);
                contexts[k] = (int)(entry.Key % _vocabSize);
                logCounts[k] = Math.Log(entry.Value);
                weights[k] = entry.Value < _options.XMax ? Math.Pow(entry.Value / _options.XMax, _options.Alpha) : 1.0;
                k++;
            }

            return new[]
            {
                new Tensor<int>(words, [n]).Cast<T>(),
                new Tensor<int>(contexts, [n]).Cast<T>(),
                new Tensor<double>(logCounts, [n]).Cast<T>(),
                new Tensor<double>(weights, [n]).Cast<T>(),
            };
        }

        /// <summary>Eq. 8 pair score: <c>w_iᵀ w̃_j + b_i + b̃_j</c> for aligned word and context token index tensors.</summary>
        private Tensor<T> ComputePairScores(Tensor<T> words, Tensor<T> contexts)
        {
            var w = Layers[0].Forward(words);                                                            // [N, d]  w_i
            var wTilde = Layers[1].Forward(contexts);                                                    // [N, d]  w̃_j
            var b = Engine.ReduceSum(Layers[2].Forward(words), new[] { 1 }, keepDims: false);            // [N]     b_i
            var bTilde = Engine.ReduceSum(Layers[3].Forward(contexts), new[] { 1 }, keepDims: false);    // [N]     b̃_j
            var dot = Engine.ReduceSum(Engine.TensorMultiply(w, wTilde), new[] { 1 }, keepDims: false);
            return Engine.TensorAdd(Engine.TensorAdd(dot, b), bTilde);
        }

        /// <summary>Eq. 8: <c>Σ f(X_ij) (w_iᵀ w̃_j + b_i + b̃_j − log X_ij)²</c> over <see cref="BuildCooccurrenceData"/>'s entries.</summary>
        private Tensor<T> ObjectiveLoss(IReadOnlyList<Tensor<T>> data)
        {
            var residual = Engine.TensorSubtract(ComputePairScores(data[0], data[1]), data[2]);
            var weighted = Engine.TensorMultiply(data[3], Engine.TensorMultiply(residual, residual));
            return Engine.ReduceSum(weighted, new[] { 0 }, keepDims: false);
        }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
        /// <inheritdoc/>
        /// <remarks>
        /// <b>For Beginners:</b> This is identical to the Forward pass—it takes word IDs and 
        /// returns their addresses (embeddings).
        /// </remarks>
        /// <summary>
        /// Routes inference through <see cref="NeuralNetworkBase{T}.PredictCompiled"/> for
        /// compiled-plan replay; <see cref="Forward"/> remains the eager fallback.
        /// </summary>
        protected override Tensor<T> PredictEager(Tensor<T> input) => Forward(input);

        /// <summary>
        /// Turns a sentence into a single, summary coordinate (embedding).
        /// </summary>
        /// <param name="text">The sentence or text to encode.</param>
        /// <returns>A normalized summary vector.</returns>
        /// <remarks>
        /// <b>For Beginners:</b> If you give this a sentence like "I love technology," it finds 
        /// the address for every word, averages them all together, and finds the "geographic center" 
        /// of that sentence's meaning.
        /// </remarks>
        public Vector<T> Embed(string text)
        {
            if (string.IsNullOrWhiteSpace(text))
                return new Vector<T>(_embeddingDimension);

            var tokenizer = _tokenizer ?? (_fallbackTokenizer ??= Tokenization.LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.OPT));
            var tokenResult = tokenizer.Encode(text);
            var tokenIds = tokenResult.TokenIds.Take(_maxTokens).ToList();

            if (tokenIds.Count == 0)
                return new Vector<T>(_embeddingDimension);

            var inputVec = new Vector<T>(tokenIds.Select(id => NumOps.FromDouble(id)).ToArray());
            var inputTensor = Tensor<T>.FromVector(inputVec, [tokenIds.Count]);

            // Forward emits paper-faithful W + W̃ per token; sentence embedding
            // is the mean across the sequence (standard GloVe sentence-vector
            // pooling, equivalent to "average word vector").
            var perToken = Forward(inputTensor); // [seqLen, embeddingDimension]

            var meanVector = new Vector<T>(_embeddingDimension);
            T invSeqLen = NumOps.Divide(NumOps.One, NumOps.FromDouble(tokenIds.Count));
            if (_embeddingDimension > 0)
            {
                // Sum over the sequence of each token's vector scaled by 1 / seqLen.
                Engine.ReduceSum(
                    Engine.TensorMultiplyScalar(
                        Engine.TensorSlice(perToken, [0, 0], [tokenIds.Count, _embeddingDimension]), invSeqLen),
                    new[] { 0 }, keepDims: false).CopyTo(meanVector.AsWritableSpan());
            }

            return meanVector.SafeNormalize();
        }

        /// <inheritdoc/>
        public Task<Vector<T>> EmbedAsync(string text)
        {
            return Task.FromResult(Embed(text));
        }

        /// <summary>
        /// Encodes a whole batch of sentences at once for speed.
        /// </summary>
        /// <param name="texts">The collection of texts to encode.</param>
        /// <returns>A matrix where each row is an embedding vector.</returns>
        /// <remarks>
        /// <b>For Beginners:</b> This is a high-speed way to process many sentences at the same time.
        /// </remarks>
        public Matrix<T> EmbedBatch(IEnumerable<string> texts)
        {
            var textList = texts.ToList();
            var matrix = new Matrix<T>(textList.Count, _embeddingDimension);

            var destination = matrix.AsWritableSpan();
            for (int i = 0; i < textList.Count; i++)
            {
                var embedding = Embed(textList[i]);
                embedding.AsSpan().Slice(0, _embeddingDimension).CopyTo(destination.Slice(i * _embeddingDimension, _embeddingDimension));
            }

            return matrix;
        }

        /// <inheritdoc/>
        public Task<Matrix<T>> EmbedBatchAsync(IEnumerable<string> texts)
        {
            return Task.FromResult(EmbedBatch(texts));
        }

        /// <summary>
        /// Returns technical details and configuration info about the GloVe model.
        /// </summary>
        /// <returns>A metadata object containing vocabulary and dimension details.</returns>
        public override ModelMetadata<T> GetModelMetadata()
        {
            return new ModelMetadata<T>
            {
                Name = "GloVe",
                Description = "GloVe (Global Vectors) embedding model",
                Complexity = ParameterCount,
                AdditionalInfo = new Dictionary<string, object>
                {
                    { "EmbeddingDimension", _embeddingDimension },
                    { "VocabSize", _vocabSize },
                    { "MaxTokens", _maxTokens }
                }
            };
        }





        #endregion
    }
}
