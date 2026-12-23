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
    /// // Each row of ids is one sentence; the targets are not read.
    /// var model = new GloVe&lt;float&gt;(new NeuralNetworkArchitecture&lt;float&gt;(
    ///     InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 100),
    ///     new GloVeOptions { VocabSize = vocabulary.Size }, tokenizer);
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
    [ResearchPaper("GloVe: Global Vectors for Word Representation", "https://nlp.stanford.edu/pubs/glove.pdf", Year = 2014, Authors = "Jeffrey Pennington, Richard Socher, Christopher D. Manning")]
    public partial class GloVe<T> : TextEmbeddingModelLayoutBase<T>, IEmbeddingModel<T>,
        IDirectFitModel, ITrainingEpochReporter<T>, ITrainingObjectiveProvider<T>
    {
        private readonly GloVeOptions _options;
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
        public GloVe()
            : this(new NeuralNetworkArchitecture<T>(
                inputType: Enums.InputType.OneDimensional,
                taskType: Enums.NeuralNetworkTaskType.Regression,
                inputSize: 100,
                outputSize: 100))
        {
        }

        /// <summary>
        /// Creates a GloVe model.
        /// </summary>
        /// <param name="architecture">The architecture; its output size is the embedding dimension.</param>
        /// <param name="options">The settings; null uses the defaults.</param>
        /// <param name="tokenizer">Splits text into words and numbers them. Needed for text; token ids work without it.</param>
        /// <param name="optimizer">The optimizer, which brings its own learning rate and batch size; null uses the official program's AdaGrad.</param>
        /// <param name="lossFunction">Compares the predicted and the counted log co-occurrences, both times the square root of the weight f; null uses the published loss. With a loss
        /// but no optimizer, Adam trains the model.</param>
        public GloVe(
            NeuralNetworkArchitecture<T> architecture,
            GloVeOptions? options = null,
            ITokenizer? tokenizer = null,
            IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
            ILossFunction<T>? lossFunction = null)
            : base(architecture, WordVectorGradientTraining.RequireTapeLoss(lossFunction ?? new MeanSquaredErrorLoss<T>()), options?.MaxGradNorm ?? 1.0)
        {
            _lossFunction = lossFunction;
            if (optimizer is not null) SetBaseTrainOptimizer(optimizer);
            _options = options ?? new GloVeOptions();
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

            Layers.AddRange(LayerHelper<T>.CreateDefaultGloVeLayers(Architecture, _options.VocabSize,
                _options.EmbeddingDimension));
        }

        /// <summary>
        /// Looks up word vectors: the sum of a word's two vectors, <c>W[i] + W̃[i]</c> (Pennington et al. 2014, Sec. 4.2).
        /// </summary>
        /// <param name="input">Token ids of any shape.</param>
        /// <returns>The word vector of each id, in a new last axis.</returns>
        public Tensor<T> Forward(Tensor<T> input)
            => Engine.TensorAdd(
                Table(0, _options.EmbeddingDimension).Forward(input), Table(1, _options.EmbeddingDimension).Forward(input));

        /// <inheritdoc/>
        protected override Tensor<T> PredictEager(Tensor<T> input) => Forward(input);

        /// <inheritdoc/>
        public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

        private EmbeddingLayer<T> Table(int index, int width)
            => WordVectorNetwork.Table(Layers, index, _options.VocabSize, width);

        /// <summary>
        /// Counts how often words occur together in the corpus in <paramref name="input"/> (one sentence of token ids per
        /// row) and fits Eq. 8 of Pennington et al. 2014 to the counts for <see cref="GloVeOptions.Epochs"/> passes. The
        /// target is not read.
        /// </summary>
        protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> target)
        {
            var corpus = WordVectorNetwork.Read(input, _options.VocabSize, _options.PadTokenId);
            int seed = _options.Seed ?? Architecture.RandomSeed ?? RandomHelper.CreateSecureRandom().Next();
            var report = WordVectorNetwork.Report(_epochCallback, _options.Epochs);
            if (TrainsByGradient)
            {
                var pairs = Counts(corpus).ToArray();
                var random = RandomHelper.CreateSeededRandom(seed);
                LastLoss = NumOps.FromDouble(WordVectorGradientTraining.Train(this, _options.Epochs,
                    size => Batches(pairs.OrderBy(_ => random.Next()).ToArray(), corpus.Words, size), BatchLoss, report));
                return true;
            }

            var trainer = Trainer(corpus.Words, seed);
            LastLoss = NumOps.FromDouble(trainer.Train(Counts(corpus), report));

            // The trainer keeps each vector and its bias side by side; the tables keep them apart.
            int words = corpus.Words.Length, dimension = _options.EmbeddingDimension;
            for (int side = 0; side < 2; side++)
            {
                var vectors = new double[words * dimension];
                var biases = new double[words];
                for (int word = 0; word < words; word++)
                {
                    var row = trainer.Weights.AsSpan((side * words + word) * (dimension + 1), dimension + 1);
                    row.Slice(0, dimension).CopyTo(vectors.AsSpan(word * dimension, dimension));
                    biases[word] = row[dimension];
                }

                WordVectorNetwork.Scatter(Table(side, dimension), corpus.Words, vectors);
                WordVectorNetwork.Scatter(Table(2 + side, 1), corpus.Words, biases);
            }

            return true;
        }

        T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        {
            var corpus = WordVectorNetwork.Read(input, _options.VocabSize, _options.PadTokenId);
            if (_lossFunction is not null)
                return NumOps.FromDouble(WordVectorGradientTraining.Evaluate(Batches(Counts(corpus).ToArray(), corpus.Words, 256), BatchLoss));
            return NumOps.FromDouble(Trainer(corpus.Words, seed: 0).Evaluate(Counts(corpus)));
        }

        // Word ids, context ids, the square root of the weight f and the log count times that root.
        private IEnumerable<Tensor<T>[]> Batches(KeyValuePair<long, double>[] pairs, int[] words, int size)
        {
            for (int start = 0; start < pairs.Length; start += size)
            {
                int count = Math.Min(size, pairs.Length - start);
                var parts = new[] { new double[count], new double[count], new double[count], new double[count] };
                for (int i = 0; i < count; i++)
                {
                    var pair = pairs[start + i];
                    double root = Math.Sqrt(GloVeTrainer.Weight(pair.Value, _options.XMax, _options.Alpha));
                    parts[0][i] = words[pair.Key / words.Length];
                    parts[1][i] = words[pair.Key % words.Length];
                    parts[2][i] = root;
                    parts[3][i] = root * Math.Log(pair.Value);
                }

                yield return parts.Select((values, part) =>
                    new Tensor<T>(ConversionsHelper.FromDoubles<T>(values), part < 2 ? new[] { count } : new[] { count, 1 })).ToArray();
            }
        }

        // The square root on both sides makes the default squared error the f-weighted one of Eq. 8.
        private Tensor<T> BatchLoss(IReadOnlyList<Tensor<T>> data)
        {
            int dimension = _options.EmbeddingDimension;
            var products = Engine.TensorMultiply(Table(0, dimension).Forward(data[0]), Table(1, dimension).Forward(data[1]));
            var scores = Engine.TensorAdd(Engine.ReduceSum(products, new[] { 1 }, true),
                Engine.TensorAdd(Table(2, 1).Forward(data[0]), Table(3, 1).Forward(data[1])));
            return WordVectorGradientTraining.TapeLoss(LossFunction, Engine.TensorMultiply(scores, data[2]), data[3]);
        }

        private SortedDictionary<long, double> Counts(WordVectorNetwork.Corpus corpus)
            => GloVeTrainer.Count(corpus.Sentences, corpus.Words.Length, _options.WindowSize, _options.Symmetric);

        private GloVeTrainer Trainer(int[] words, int seed)
        {
            int dimension = _options.EmbeddingDimension;
            var weights = new double[checked(2 * words.Length * (dimension + 1))];
            for (int side = 0; side < 2; side++)
            {
                var vectors = WordVectorNetwork.Gather(Table(side, dimension), words);
                var biases = WordVectorNetwork.Gather(Table(2 + side, 1), words);
                for (int word = 0; word < words.Length; word++)
                {
                    var row = weights.AsSpan((side * words.Length + word) * (dimension + 1), dimension + 1);
                    vectors.AsSpan(word * dimension, dimension).CopyTo(row);
                    row[dimension] = biases[word];
                }
            }

            return new GloVeTrainer(new GloVeSettings
            {
                Dimension = dimension,
                Window = _options.WindowSize,
                Symmetric = _options.Symmetric,
                Epochs = _options.Epochs,
                LearningRate = _options.LearningRate,
                XMax = _options.XMax,
                Alpha = _options.Alpha,
                GradientClip = _options.GradientClipValue,
                Seed = seed,
            }, words.Length, weights);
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
        /// Encodes a text as the normalized mean of the vectors of its known words.
        /// </summary>
        public Vector<T> Embed(string text)
            => WordVectorNetwork.EmbedKnownWords<T>(_tokenizer, text, _options.MaxSequenceLength, _options.EmbeddingDimension, Predict);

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
            Name = "GloVe",
            Description = "GloVe (Global Vectors) embedding model",
            Complexity = ParameterCount,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "EmbeddingDimension", _options.EmbeddingDimension },
                { "VocabSize", _options.VocabSize },
                { "MaxTokens", _options.MaxSequenceLength }
            }
        };
    }
}
