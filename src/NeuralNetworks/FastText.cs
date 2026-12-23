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
using AiDotNet.NeuralNetworks.WordVectors;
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
    /// </remarks>
    /// <example>
    /// <code>
    /// // Each row of ids is one sentence; the targets are not read.
    /// var model = new FastText&lt;float&gt;(new NeuralNetworkArchitecture&lt;float&gt;(
    ///     InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 100),
    ///     new FastTextOptions { VocabSize = vocabulary.Size }, tokenizer);
    /// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(model)
    ///     .ConfigureDataLoader(DataLoaders.FromTensors(sentenceIds, sentenceIds))
    ///     .BuildAsync();
    /// var wordVectors = result.Predict(sentenceIds);
    /// </code>
    /// </example>
    [ModelDomain(ModelDomain.Language)]
    [ModelCategory(ModelCategory.NeuralNetwork)]
    [ModelCategory(ModelCategory.EmbeddingModel)]
    [ModelTask(ModelTask.Embedding)]
    [ModelComplexity(ModelComplexity.Low)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Enriching Word Vectors with Subword Information", "https://arxiv.org/abs/1607.04606", Year = 2017, Authors = "Piotr Bojanowski, Edouard Grave, Armand Joulin, Tomas Mikolov")]
    public partial class FastText<T> : TextEmbeddingModelLayoutBase<T>, IEmbeddingModel<T>,
        IDirectFitModel, ITrainingEpochReporter<T>, ITrainingObjectiveProvider<T>
    {
        private readonly FastTextOptions _options;
        private readonly ITokenizer? _tokenizer;

        // The caller's loss; null trains the published objective.
        private ILossFunction<T>? _lossFunction;

        /// <inheritdoc/>
        public int EmbeddingDimension => _options.EmbeddingDimension;

        /// <summary>The most words of a text that are read; the rest is ignored.</summary>
        public int MaxTokens => _options.MaxSequenceLength;

        /// <summary>
        /// Creates the model with its default options.
        /// </summary>
        public FastText()
            : this(new NeuralNetworkArchitecture<T>(
                inputType: Enums.InputType.OneDimensional,
                taskType: Enums.NeuralNetworkTaskType.Regression,
                inputSize: 100,
                outputSize: 100))
        {
        }

        /// <summary>
        /// Creates a FastText model.
        /// </summary>
        /// <param name="architecture">The architecture; its output size is the embedding dimension.</param>
        /// <param name="options">The settings; null uses the defaults.</param>
        /// <param name="tokenizer">Splits text into words and numbers them. Needed for text, and for token
        /// ids too unless subwords are off: the n-grams come from the spelling of each word.</param>
        /// <param name="optimizer">The optimizer, which brings its own learning rate and batch size; null uses the official program's gradient descent.</param>
        /// <param name="lossFunction">Compares the predicted probabilities and their 0 or 1 labels; null uses the published loss. With a loss
        /// but no optimizer, Adam trains the model.</param>
        public FastText(
            NeuralNetworkArchitecture<T> architecture,
            FastTextOptions? options = null,
            ITokenizer? tokenizer = null,
            IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
            ILossFunction<T>? lossFunction = null)
            : base(architecture, WordVectorGradientTraining.RequireTapeLoss(lossFunction ?? new BinaryCrossEntropyLoss<T>()), options?.MaxGradNorm ?? 1.0)
        {
            _lossFunction = lossFunction;
            if (optimizer is not null) SetBaseTrainOptimizer(optimizer);
            _options = options ?? new FastTextOptions();
            _options.Validate();
            Options = _options;
            _tokenizer = tokenizer;
            AddLayers();
        }

        /// <summary>Creates the tables, or takes those of the architecture.</summary>
        protected override void InitializeLayers() => AddLayers();

        private void AddLayers()
        {
            if (Architecture.Layers is { Count: > 0 } custom)
            {
                Layers.AddRange(custom);
                return;
            }

            Layers.AddRange(LayerHelper<T>.CreateDefaultFastTextLayers(Architecture, _options.VocabSize, BucketRows,
                _options.EmbeddingDimension, _options.NegativeSamples > 0, _options.UseHierarchicalSoftmax));
        }

        private int BucketRows => _options.MaxNgramLength == 0 ? 0 : _options.BucketSize;

        /// <summary>
        /// Looks up word vectors: the mean of the word's own vector and those of its character n-grams.
        /// </summary>
        /// <param name="input">Token ids of any shape.</param>
        /// <returns>The word vector of each id, in a new last axis.</returns>
        public Tensor<T> Forward(Tensor<T> input)
        {
            int[][] sentences = WordEmbeddingCorpus.ReadSentences(input, _options.VocabSize, nameof(input));
            int dimension = _options.EmbeddingDimension;
            var known = new Dictionary<int, double[]>();
            var values = new double[checked(input.Length * dimension)];
            int offset = 0;
            foreach (int id in sentences.SelectMany(sentence => sentence))
            {
                if (!known.TryGetValue(id, out var vector))
                    known[id] = vector = Mean(new[] { id }.Concat(BucketRowsOf(Spelling(id))).ToArray());
                vector.CopyTo(values, offset);
                offset += dimension;
            }

            return new Tensor<T>(ConversionsHelper.FromDoubles<T>(values), input._shape.Concat(new[] { dimension }).ToArray());
        }

        private string Spelling(int id)
            => _options.MaxNgramLength == 0
                ? string.Empty
                : WordVectorNetwork.RequireTokenizer(_tokenizer).Vocabulary.GetToken(id)
                  ?? throw new ArgumentException($"The tokenizer has no word with id {id}, so its n-grams are unknown.");

        private int[] BucketRowsOf(string word)
            => _options.MaxNgramLength == 0
                ? []
                : WordSubwords.Buckets(word, _options.MinNgramLength, _options.MaxNgramLength, _options.BucketSize)
                    .Select(bucket => _options.VocabSize + bucket).ToArray();

        private double[] Mean(int[] rows)
        {
            int dimension = _options.EmbeddingDimension;
            var vectors = WordVectorNetwork.Gather(InputTable(), rows);
            var mean = new double[dimension];
            for (int i = 0; i < vectors.Length; i++) mean[i % dimension] += vectors[i] / rows.Length;
            return mean;
        }

        // The n-grams of each id are worked out from its spelling, which a compiled plan would freeze.
        /// <inheritdoc/>
        protected override Tensor<T> PredictCore(Tensor<T> input) => Forward(input);

        /// <inheritdoc/>
        protected override Tensor<T> PredictEager(Tensor<T> input) => Forward(input);

        /// <inheritdoc/>
        public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

        /// <summary>
        /// Trains on the corpus in <paramref name="input"/>, one sentence of token ids per row, for
        /// <see cref="FastTextOptions.Epochs"/> passes. The target is not read.
        /// </summary>
        protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> target)
        {
            var corpus = WordVectorNetwork.Read(input, _options.VocabSize, _options.PadTokenId);
            var (features, inputRows) = Features(corpus.Words);
            int seed = _options.Seed ?? Architecture.RandomSeed ?? RandomHelper.CreateSecureRandom().Next();
            var report = WordVectorNetwork.Report(_epochCallback, _options.Epochs);
            if (TrainsByGradient)
            {
                var random = RandomHelper.CreateSeededRandom(seed);
                LastLoss = NumOps.FromDouble(WordVectorGradientTraining.Train(this, _options.Epochs,
                    size => Batches(Settings(seed), corpus, features, inputRows, random, size), BatchLoss, report));
                return true;
            }

            var trainer = new WordVectorTrainer(Settings(seed), corpus.Counts, features,
                WordVectorNetwork.Gather(InputTable(), inputRows), GatherOutput(corpus), GatherNodes(corpus));
            LastLoss = NumOps.FromDouble(trainer.Train(corpus.Sentences, onEpoch: report));

            WordVectorNetwork.Scatter(InputTable(), inputRows, trainer.Input);
            if (_options.NegativeSamples > 0)
                WordVectorNetwork.Scatter(OutputTable(), corpus.Words, trainer.Output);
            if (_options.UseHierarchicalSoftmax)
                WordVectorNetwork.Scatter(NodeTable(), NodeRows(corpus), trainer.NodeOutput);
            return true;
        }

        T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        {
            var corpus = WordVectorNetwork.Read(input, _options.VocabSize, _options.PadTokenId);
            var (features, inputRows) = Features(corpus.Words);
            if (_lossFunction is not null)
            {
                return NumOps.FromDouble(WordVectorGradientTraining.Evaluate(
                    Batches(Settings(0) with { SubsamplingThreshold = 0 }, corpus, features, inputRows, RandomHelper.CreateSeededRandom(0), 256),
                    BatchLoss));
            }

            return NumOps.FromDouble(WordVectorTrainer.Evaluate(Settings(0), corpus.Counts, features,
                WordVectorNetwork.Gather(InputTable(), inputRows), GatherOutput(corpus), GatherNodes(corpus), corpus.Sentences));
        }

        private IEnumerable<Tensor<T>[]> Batches(WordVectorSettings settings, WordVectorNetwork.Corpus corpus, int[][]? features,
            int[] inputRows, Random random, int size)
        {
            int width = features?.Max(rows => rows.Length) ?? 1;
            if (_options.Type == Word2VecType.CBOW) width *= 2 * _options.WindowSize;
            return WordVectorGradientTraining.Batches<T>(
                WordVectorGradientTraining.Draw(settings, corpus.Counts, features, corpus.Sentences, random),
                size, width, inputRows, corpus.Words);
        }

        // A batch of tree nodes carries a fifth tensor.
        private Tensor<T> BatchLoss(IReadOnlyList<Tensor<T>> data)
            => WordVectorGradientTraining.Loss(InputTable(), data.Count > 4 ? NodeTable() : OutputTable(), LossFunction, data);

        private EmbeddingLayer<T> InputTable()
            => WordVectorNetwork.Table(Layers, 0, _options.VocabSize + BucketRows, _options.EmbeddingDimension);

        private EmbeddingLayer<T> OutputTable()
            => WordVectorNetwork.Table(Layers, 1, _options.VocabSize, _options.EmbeddingDimension);

        private EmbeddingLayer<T> NodeTable() => WordVectorNetwork.Table(Layers, _options.NegativeSamples > 0 ? 2 : 1,
            Math.Max(1, _options.VocabSize - 1), _options.EmbeddingDimension);

        private double[] GatherOutput(WordVectorNetwork.Corpus corpus)
            => _options.NegativeSamples > 0 ? WordVectorNetwork.Gather(OutputTable(), corpus.Words) : [];

        // The Huffman tree is built from the corpus's own counts, so its inner nodes take the first rows.
        private static int[] NodeRows(WordVectorNetwork.Corpus corpus) => Enumerable.Range(0, corpus.Words.Length - 1).ToArray();

        private double[] GatherNodes(WordVectorNetwork.Corpus corpus)
            => _options.UseHierarchicalSoftmax ? WordVectorNetwork.Gather(NodeTable(), NodeRows(corpus)) : [];

        private WordVectorSettings Settings(int seed) => new()
        {
            Objective = _options.Type == Word2VecType.CBOW ? WordVectorObjective.ContinuousBagOfWords : WordVectorObjective.SkipGram,
            Dimension = _options.EmbeddingDimension,
            Window = _options.WindowSize,
            DynamicWindow = _options.UseDynamicWindow,
            NegativeSamples = _options.NegativeSamples,
            HierarchicalSoftmax = _options.UseHierarchicalSoftmax,
            SubsamplingThreshold = _options.SubsamplingThreshold,
            Epochs = _options.Epochs,
            LearningRate = _options.LearningRate,
            NoisePower = 0.5,
            FastTextConvention = true,
            InitialRange = 1.0,
            Seed = seed,
            TrackLoss = true,
        };

        /// <summary>The table rows the words use, and for each word the positions of its own among them.</summary>
        private (int[][]? Features, int[] InputRows) Features(int[] words)
        {
            var rows = new List<int>(words);
            var position = new Dictionary<int, int>();
            var features = new int[words.Length][];
            for (int w = 0; w < words.Length; w++)
            {
                var own = new List<int> { w };
                foreach (int row in BucketRowsOf(Spelling(words[w])))
                {
                    if (!position.TryGetValue(row, out int index))
                    {
                        position[row] = index = rows.Count;
                        rows.Add(row);
                    }

                    own.Add(index);
                }

                features[w] = own.ToArray();
            }

            return (features, rows.ToArray());
        }

        /// <inheritdoc/>
        private protected override void OnLossFunctionConfigured(ILossFunction<T> lossFunction) => _lossFunction = lossFunction;

        private bool TrainsByGradient => _lossFunction is not null || WordVectorGradientTraining.HasOptimizer(this);

        /// <inheritdoc/>
        /// <remarks>One call to <c>Train</c> runs every epoch over the corpus it is given.</remarks>
        public bool FitsInTrain => true;

        [Scratch]
        private Func<TrainingProgress<T>, bool>? _epochCallback;

        Func<TrainingProgress<T>, bool>? ITrainingEpochReporter<T>.TrainingEpochCallback
        {
            get => _epochCallback;
            set => _epochCallback = value;
        }

        TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.SelfSupervised;

        Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

        /// <summary>
        /// Encodes a text as the mean of its words' vectors, each first scaled to length 1, as the official program's
        /// sentence vectors.
        /// </summary>
        /// <remarks>
        /// A word outside the vocabulary gets the mean of its n-gram vectors.
        /// <para><b>For Beginners:</b> Even a word the model never saw gets a sensible vector, because its pieces (such as
        /// "play" and "ing") were seen inside other words.</para>
        /// </remarks>
        public Vector<T> Embed(string text)
        {
            var sum = new double[_options.EmbeddingDimension];
            int count = 0;
            foreach (string word in WordVectorNetwork.Words(_tokenizer, text, _options.MaxSequenceLength))
            {
                var vocabulary = WordVectorNetwork.RequireTokenizer(_tokenizer).Vocabulary;
                var rows = BucketRowsOf(word);
                if (vocabulary.ContainsToken(word))
                    rows = new[] { vocabulary.GetTokenId(word) }.Concat(rows).ToArray();
                if (rows.Length == 0)
                    continue;
                var vector = Mean(rows);
                if (!WordVectorNetwork.Normalize(vector))
                    continue;
                for (int i = 0; i < sum.Length; i++) sum[i] += vector[i];
                count++;
            }

            for (int i = 0; count > 0 && i < sum.Length; i++) sum[i] /= count;
            return new Vector<T>(ConversionsHelper.FromDoubles<T>(sum));
        }

        /// <inheritdoc/>
        public Task<Vector<T>> EmbedAsync(string text) => Task.FromResult(Embed(text));

        /// <summary>
        /// Encodes several texts.
        /// </summary>
        /// <param name="texts">The texts to encode.</param>
        /// <returns>A matrix where each row is the embedding for one input text.</returns>
        public Matrix<T> EmbedBatch(IEnumerable<string> texts)
            => WordVectorNetwork.EmbedBatch<T>(texts, _options.EmbeddingDimension, Embed);

        /// <inheritdoc/>
        public Task<Matrix<T>> EmbedBatchAsync(IEnumerable<string> texts) => Task.FromResult(EmbedBatch(texts));

        /// <summary>
        /// Describes the model.
        /// </summary>
        public override ModelMetadata<T> GetModelMetadata() => new()
        {
            Name = "FastText",
            Description = "FastText embedding model with subword support",
            Complexity = ParameterCount,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "EmbeddingDimension", _options.EmbeddingDimension },
                { "VocabSize", _options.VocabSize },
                { "BucketSize", _options.BucketSize },
                { "MinNgramLength", _options.MinNgramLength },
                { "MaxNgramLength", _options.MaxNgramLength },
                { "Type", _options.Type.ToString() },
                { "MaxTokens", _options.MaxSequenceLength }
            }
        };
    }
}
