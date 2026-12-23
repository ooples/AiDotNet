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
using AiDotNet.NeuralNetworks.WordVectors;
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
    /// // Each row of ids is one sentence; the targets are not read.
    /// var model = new Word2Vec&lt;float&gt;(new NeuralNetworkArchitecture&lt;float&gt;(
    ///     InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 100),
    ///     new Word2VecOptions { VocabSize = vocabulary.Size }, tokenizer);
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
    [ResearchPaper("Efficient Estimation of Word Representations in Vector Space", "https://arxiv.org/abs/1301.3781", Year = 2013, Authors = "Tomas Mikolov, Kai Chen, Greg Corrado, Jeffrey Dean")]
    public partial class Word2Vec<T> : TextEmbeddingModelLayoutBase<T>, IEmbeddingModel<T>,
        IDirectFitModel, ITrainingEpochReporter<T>, ITrainingObjectiveProvider<T>
    {
        private readonly Word2VecOptions _options;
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
        public Word2Vec()
            : this(new NeuralNetworkArchitecture<T>(
                inputType: Enums.InputType.OneDimensional,
                taskType: Enums.NeuralNetworkTaskType.Regression,
                inputSize: 100,
                outputSize: 100))
        {
        }

        /// <summary>
        /// Creates a Word2Vec model.
        /// </summary>
        /// <param name="architecture">The architecture; its output size is the embedding dimension.</param>
        /// <param name="options">The settings; null uses the defaults.</param>
        /// <param name="tokenizer">Splits text into words and numbers them. Needed for text; token ids work without it.</param>
        /// <param name="optimizer">The optimizer, which brings its own learning rate and batch size; null uses the official program's gradient descent.</param>
        /// <param name="lossFunction">Compares the predicted probabilities and their 0 or 1 labels; null uses the published loss. With a loss
        /// but no optimizer, Adam trains the model.</param>
        public Word2Vec(
            NeuralNetworkArchitecture<T> architecture,
            Word2VecOptions? options = null,
            ITokenizer? tokenizer = null,
            IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
            ILossFunction<T>? lossFunction = null)
            : base(architecture, WordVectorGradientTraining.RequireTapeLoss(lossFunction ?? new BinaryCrossEntropyLoss<T>()), options?.MaxGradNorm ?? 1.0)
        {
            _lossFunction = lossFunction;
            if (optimizer is not null) SetBaseTrainOptimizer(optimizer);
            _options = options ?? new Word2VecOptions();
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

            Layers.AddRange(LayerHelper<T>.CreateDefaultWord2VecLayers(Architecture, _options.VocabSize,
                _options.EmbeddingDimension, _options.NegativeSamples > 0, _options.UseHierarchicalSoftmax));
        }

        /// <summary>
        /// Looks up word vectors.
        /// </summary>
        /// <param name="input">Token ids of any shape.</param>
        /// <returns>The word vector of each id, in a new last axis.</returns>
        public Tensor<T> Forward(Tensor<T> input) => InputTable().Forward(input);

        /// <inheritdoc/>
        protected override Tensor<T> PredictEager(Tensor<T> input) => Forward(input);

        /// <inheritdoc/>
        public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

        /// <summary>
        /// Trains on the corpus in <paramref name="input"/>, one sentence of token ids per row, for
        /// <see cref="Word2VecOptions.Epochs"/> passes. The target is not read.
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
            => WordVectorNetwork.Table(Layers, 0, _options.VocabSize, _options.EmbeddingDimension);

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
            LearningRate = _options.LearningRate ?? (_options.Type == Word2VecType.CBOW ? 0.05 : 0.025),
            Seed = seed,
            TrackLoss = true,
        };

        private static (int[][]? Features, int[] InputRows) Features(int[] words) => (null, words);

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
            Name = "Word2Vec",
            Description = $"Word2Vec ({_options.Type}) embedding model",
            Complexity = ParameterCount,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "EmbeddingDimension", _options.EmbeddingDimension },
                { "VocabSize", _options.VocabSize },
                { "Type", _options.Type.ToString() },
                { "MaxTokens", _options.MaxSequenceLength }
            }
        };
    }
}
