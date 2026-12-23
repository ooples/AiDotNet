using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Training;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// A BERT encoder that turns a text into one vector, trained as Sentence-BERT is (Reimers and Gurevych 2019).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// The encoder is BERT's: token, position and segment embeddings, then post-norm transformer blocks. Padding is hidden
/// from attention and from the pooling. <c>Predict</c> takes token ids <c>[batch, length]</c> and returns embeddings
/// <c>[batch, width]</c>; groups of texts <c>[batch, texts, length]</c> give <c>[batch, texts, width]</c>.
/// </para>
/// <para>
/// Training on groups uses the objective chosen in <see cref="TransformerEmbeddingOptions.TrainingObjective"/>. Training on
/// single texts moves their embeddings towards the target embeddings with the model's loss function.
/// </para>
/// <para>
/// Layers given in the architecture replace the encoder; the model's own heads follow them.
/// </para>
/// <para>
/// <b>For Beginners:</b> This network reads a sentence and answers with a list of numbers that stands for its meaning.
/// Sentences that mean similar things get similar numbers, so they can be searched, grouped and compared.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 512, outputSize: 768);
/// var model = new TransformerEmbeddingNetwork&lt;float&gt;(architecture,
///     new TransformerEmbeddingOptions { TrainingObjective = EmbeddingTrainingObjective.CosineRegression });
/// Tensor&lt;float&gt; pairs = model.TokenizeGroups(new[]
/// {
///     new[] { "A man plays a guitar.", "Someone plays music." },
///     new[] { "A dog runs.", "The stock market fell." },
/// });
/// var scores = new Tensor&lt;float&gt;(new[] { 0.8f, 0.0f }, new[] { 2, 1 });
/// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(model)
///     .ConfigureDataLoader(DataLoaders.FromTensors(pairs, scores))
///     .BuildAsync();
/// </code>
/// </example>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.EmbeddingModel)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", "https://arxiv.org/abs/1908.10084", Year = 2019, Authors = "Nils Reimers, Iryna Gurevych")]
public partial class TransformerEmbeddingNetwork<T> : TextEmbeddingModelLayoutBase<T>, IEmbeddingModel<T>, ITrainingObjectiveProvider<T>
{
    private const int EmbedBatchSize = 32;

    private readonly TransformerEmbeddingOptions _options;
    private readonly ITokenizer? _tokenizer;
    private ITokenizer? _defaultTokenizer;

    /// <summary>
    /// Creates the network with its default options.
    /// </summary>
    public TransformerEmbeddingNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 768,
            outputSize: 768))
    {
    }

    /// <summary>
    /// Creates the network.
    /// </summary>
    /// <param name="architecture">The architecture; layers it holds replace the encoder.</param>
    /// <param name="options">The model's options; null uses the defaults.</param>
    /// <param name="tokenizer">Turns text into token ids; null uses BERT's uncased vocabulary, or that of
    /// <see cref="TransformerEmbeddingOptions.PretrainedModelPath"/>.</param>
    /// <param name="optimizer">The optimizer; null uses Adam with the model's published learning rate.</param>
    /// <param name="lossFunction">Compares embeddings with target embeddings when training on single texts; null uses the
    /// mean squared error.</param>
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
        BuildLayers();
        SetBaseTrainOptimizer(optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = PublishedLearningRate(_options) }));
        if (_options.PretrainedModelPath is { Length: > 0 } path)
            LoadPretrained(path);
    }

    /// <inheritdoc/>
    public int EmbeddingDimension => EmbeddingWidth(_options);

    /// <inheritdoc/>
    public int MaxTokens => _options.MaxSequenceLength;

    /// <inheritdoc/>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc/>
    /// <remarks>An architecture may state the encoder width or the maximum token count (#2147).</remarks>
    protected override IReadOnlyCollection<int>? ArchitectureInputSizesFromOptions
        => new[] { _options.EmbeddingDimension, _options.MaxSequenceLength };

    // The hooks below run in this class's constructor, before a derived class has set its fields, so they read the options
    // they are given.

    /// <summary>The width of the vectors the model returns.</summary>
    private protected virtual int EmbeddingWidth(TransformerEmbeddingOptions options) => options.EmbeddingDimension;

    /// <summary>The learning rate of the default optimizer.</summary>
    private protected virtual double PublishedLearningRate(TransformerEmbeddingOptions options) => 2e-5;

    /// <summary>The layers that turn token ids into token states.</summary>
    private protected virtual IEnumerable<ILayer<T>> CreateEncoder(TransformerEmbeddingOptions options)
        => LayerHelper<T>.CreateTransformerEmbeddingLayers(options.VocabSize, options.EmbeddingDimension,
            options.MaxPositionEmbeddings, options.NumLayers, options.NumHeads, options.FeedForwardDim,
            options.TypeVocabSize, options.DropoutRate);

    /// <summary>The layers after the encoder. Each has its sizes resolved already.</summary>
    private protected virtual IReadOnlyList<LayerBase<T>> CreateHeads(TransformerEmbeddingOptions options)
        => options.TrainingObjective == EmbeddingTrainingObjective.Classification
            ? new[] { Dense(3 * options.EmbeddingDimension, options.NumClasses, new IdentityActivation<T>(), BiasMode.Never) }
            : Array.Empty<LayerBase<T>>();

    /// <summary>How many layers <see cref="CreateHeads"/> makes.</summary>
    private protected virtual int HeadCount => _options.TrainingObjective == EmbeddingTrainingObjective.Classification ? 1 : 0;

    /// <summary>A dense layer whose input width is known.</summary>
    private protected static DenseLayer<T> Dense(int inputs, int outputs, IActivationFunction<T> activation, BiasMode bias = BiasMode.Auto)
    {
        var layer = new DenseLayer<T>(outputs, activation, biasMode: bias);
        layer.ResolveFromShape(new[] { 1, inputs });
        return layer;
    }

    private protected ILayer<T> Head(int index) => Layers[Layers.Count - HeadCount + index];

    private protected IEnumerable<ILayer<T>> EncoderLayers() => Layers.Take(Layers.Count - HeadCount);

    /// <inheritdoc/>
    protected override void InitializeLayers() => BuildLayers();

    private void BuildLayers()
    {
        ClearLayers();
        if (Architecture.Layers is { Count: > 0 } custom)
        {
            Layers.AddRange(custom);
            ValidateCustomLayersInternal(Layers);
        }
        else
        {
            Layers.AddRange(CreateEncoder(_options));
        }

        Layers.AddRange(CreateHeads(_options));
    }

    /// <inheritdoc/>
    /// <remarks>The heads don't follow the encoder as a chain, and have their sizes from the start.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
        if (Architecture.Layers is { Count: > 0 })
        {
            if (HeadCount == 0) base.ResolveLazyLayerShapes();
            return;
        }

        var ids = new[] { 1, _options.MaxSequenceLength };
        var states = new[] { 1, _options.MaxSequenceLength, _options.EmbeddingDimension };
        foreach (var layer in EncoderLayers())
        {
            if (layer is LayerBase<T> { IsShapeResolved: false } lazy)
                lazy.ResolveShapesOnly(layer is BertEmbeddingLayer<T> or EmbeddingLayer<T> ? ids : states);
        }
    }

    /// <inheritdoc/>
    /// <remarks>The heads don't follow the encoder as a chain, so the activations are those a forward pass records.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    // ---------------------------------------------------------------- text to ids

    /// <summary>The tokenizer: the caller's, the checkpoint's, or the model's published one.</summary>
    private protected ITokenizer Tokenizer
        => _tokenizer ?? (_defaultTokenizer ??= _options.PretrainedModelPath is { Length: > 0 } path
            ? Tokenization.HuggingFace.HuggingFaceTokenizerLoader.LoadFromDirectory(BertCheckpoint.Folder(path))
            : CreateDefaultTokenizer());

    /// <summary>Whether the caller or a checkpoint gives the tokenizer.</summary>
    private protected bool HasOwnTokenizer => _tokenizer is not null || _options.PretrainedModelPath is { Length: > 0 };

    /// <summary>The tokenizer of the published model.</summary>
    private protected virtual ITokenizer CreateDefaultTokenizer() => WordPieceTokenizer.BertBaseUncased();

    /// <summary>
    /// Turns groups of texts into the token ids training takes: <c>[groups, texts per group, length]</c>.
    /// </summary>
    /// <param name="groups">Groups of the same number of texts. The first text of a group is the sentence, anchor or query;
    /// the second is what belongs to it; further ones are hard negatives.</param>
    /// <returns>The ids, filled up with <see cref="TransformerEmbeddingOptions.PadTokenId"/> to the longest text.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> A model reads numbers, not letters. This turns your sentences into those numbers, in the
    /// arrangement the training methods expect.</para>
    /// </remarks>
    public Tensor<T> TokenizeGroups(IReadOnlyList<IReadOnlyList<string>> groups)
    {
        if (groups is null) throw new ArgumentNullException(nameof(groups));
        if (groups.Count == 0) throw new ArgumentException("There must be at least one group.", nameof(groups));
        int size = groups[0]?.Count ?? 0;
        if (size == 0 || groups.Any(group => group is null || group.Count != size))
            throw new ArgumentException("Every group must have the same number of texts, at least one.", nameof(groups));
        var rows = groups.SelectMany(group => group.Select((text, index) => EncodeText(text, isQuery: index == 0))).ToList();
        var flat = PadRows(rows);
        return Engine.Reshape(flat, new[] { groups.Count, size, flat.Shape[1] });
    }

    /// <summary>The ids of one text, special tokens included, at most <see cref="MaxTokens"/> of them.</summary>
    /// <param name="text">The text.</param>
    /// <param name="isQuery">Whether the text searches (true) or is searched (false); models that treat both alike ignore it.</param>
    private protected virtual List<int> EncodeText(string text, bool isQuery) => EncodeWithin(text, MaxTokens);

    /// <summary>The ids of a text cut so that they fit, closing special tokens kept.</summary>
    private protected List<int> EncodeWithin(string text, int maxLength)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        var ids = Tokenizer.Encode(text, new EncodingOptions { AddSpecialTokens = true, Truncation = true, MaxLength = maxLength })
            .TokenIds.ToList();
        if (ids.Count > maxLength)
            throw new InvalidOperationException(
                $"The tokenizer returned {ids.Count} tokens for a text truncated to {maxLength}; it must honour EncodingOptions.MaxLength.");
        CheckIds(ids);
        return ids;
    }

    /// <summary>The ids of a text without special tokens, not cut.</summary>
    private protected List<int> EncodeContent(string text)
    {
        var ids = Tokenizer.Encode(text, new EncodingOptions { AddSpecialTokens = false }).TokenIds.ToList();
        CheckIds(ids);
        return ids;
    }

    private protected void CheckIds(List<int> ids)
    {
        foreach (int id in ids)
        {
            if (id < 0 || id >= _options.VocabSize)
                throw new InvalidOperationException(
                    $"The tokenizer returned the id {id}, but the model has VocabSize {_options.VocabSize}. Pass the tokenizer " +
                    "the model was made for, or set VocabSize to the tokenizer's vocabulary size.");
        }
    }

    private protected Tensor<T> PadRows(IReadOnlyList<List<int>> rows)
    {
        int length = rows.Max(row => row.Count);
        if (length == 0)
            throw new ArgumentException("The tokenizer returned no tokens for the text.");
        int pad = _options.PadTokenId ?? 0;
        if (_options.PadTokenId is null && rows.Any(row => row.Count != length))
            throw new InvalidOperationException("Texts of different lengths need a PadTokenId.");
        var data = new double[rows.Count * length];
        for (int row = 0; row < rows.Count; row++)
        {
            var ids = rows[row];
            for (int column = 0; column < length; column++)
                data[row * length + column] = column < ids.Count ? ids[column] : pad;
        }

        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(data), new[] { rows.Count, length });
    }

    // ---------------------------------------------------------------- embedding

    /// <summary>
    /// Embeds a text.
    /// </summary>
    /// <param name="text">The text.</param>
    /// <returns>The embedding.</returns>
    public virtual Vector<T> Embed(string text)
        => EmbedRows(new[] { EncodeText(text, isQuery: false) }).GetRow(0);

    /// <inheritdoc/>
    public virtual Task<Vector<T>> EmbedAsync(string text) => Task.FromResult(Embed(text));

    /// <summary>
    /// Embeds several texts, a batch at a time.
    /// </summary>
    /// <param name="texts">The texts.</param>
    /// <returns>One row per text.</returns>
    public Matrix<T> EmbedBatch(IEnumerable<string> texts)
    {
        if (texts is null) throw new ArgumentNullException(nameof(texts));
        return EmbedRows(texts.Select(text => EncodeText(text, isQuery: false)).ToList());
    }

    /// <inheritdoc/>
    public virtual Task<Matrix<T>> EmbedBatchAsync(IEnumerable<string> texts) => Task.FromResult(EmbedBatch(texts));

    /// <summary>Embeds rows of ids in batches, one vector per row.</summary>
    private protected Matrix<T> EmbedRows(IReadOnlyList<List<int>> rows)
    {
        var result = new Matrix<T>(rows.Count, EmbeddingDimension);
        for (int start = 0; start < rows.Count; start += EmbedBatchSize)
        {
            var batch = rows.Skip(start).Take(EmbedBatchSize).ToList();
            // Without a padding id, only texts of one length share a batch.
            if (_options.PadTokenId is null && batch.Any(row => row.Count != batch[0].Count))
            {
                for (int i = 0; i < batch.Count; i++)
                    SetRows(result, start + i, SentenceVectors(Predict(PadRows(new[] { batch[i] }))));
                continue;
            }

            SetRows(result, start, SentenceVectors(Predict(PadRows(batch))));
        }

        return result;
    }

    private static void SetRows(Matrix<T> result, int start, Tensor<T> vectors)
    {
        var rows = vectors.ToMatrix();
        for (int i = 0; i < rows.Rows; i++)
            result.SetRow(start + i, rows.GetRow(i));
    }

    /// <summary>One vector per text from what <c>Predict</c> returns.</summary>
    private protected virtual Tensor<T> SentenceVectors(Tensor<T> prediction) => prediction;

    // ---------------------------------------------------------------- forward

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => Accelerate(input, () => Forward(input));

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);

    private Tensor<T> Forward(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank < 1 || input.Rank > 3 || input.Shape[input.Rank - 1] == 0)
            throw new ArgumentException(
                $"{GetType().Name} takes token ids [length], [batch, length] or [batch, texts, length]; got " +
                $"[{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        int length = input.Shape[input.Rank - 1];
        var vectors = Represent(Engine.Reshape(input, new[] { input.Length / length, length }));
        var tail = vectors.Shape.ToArray().Skip(1);
        return Engine.Reshape(vectors, input.Shape.ToArray().Take(input.Rank - 1).Concat(tail).ToArray());
    }

    /// <summary>What the model returns for rows of ids <c>[rows, length]</c>: <c>[rows, width]</c>.</summary>
    private protected virtual Tensor<T> Represent(Tensor<T> ids)
    {
        var pooled = Pool(ids);
        return _options.NormalizeEmbeddings ? Normalize(pooled) : pooled;
    }

    /// <summary>One vector per row of ids, before any normalization.</summary>
    private protected Tensor<T> Pool(Tensor<T> ids)
    {
        var states = Encode(ids);
        // Layers of the caller's own may pool already.
        return states.Rank == 2 ? states : Pool(states, PoolingMask(ids));
    }

    /// <summary>The token states <c>[rows, length, width]</c> of rows of ids.</summary>
    private protected virtual Tensor<T> Encode(Tensor<T> ids)
    {
        var mask = AttentionMask(ids);
        var current = ids;
        foreach (var layer in EncoderLayers())
        {
            current = mask is not null && layer is TransformerEncoderBlock<T> block
                ? block.Forward(current, mask)
                : layer.Forward(current);
        }

        return current;
    }

    /// <summary>1 for tokens other tokens may attend to and 0 for the rest; null when all may be.</summary>
    private protected virtual Tensor<T>? AttentionMask(Tensor<T> ids) => PaddingMask(ids);

    /// <summary>1 for tokens the pooling reads and 0 for the rest; null when it reads all.</summary>
    private protected virtual Tensor<T>? PoolingMask(Tensor<T> ids) => PaddingMask(ids);

    /// <summary>1 for text and 0 for padding, computed on the graph so that a recorded step follows each batch.</summary>
    private protected Tensor<T>? PaddingMask(Tensor<T> ids)
        => _options.PadTokenId is { } pad ? KeepFirst(Engine.TensorNotEquals(ids, NumOps.FromDouble(pad))) : null;

    /// <summary>Marks the first token of every row as text, so that a row of padding alone still has one.</summary>
    private protected Tensor<T> KeepFirst(Tensor<T> mask)
    {
        var first = new Tensor<T>(new[] { 1, mask.Shape[1] });
        first[0, 0] = NumOps.One;
        return Engine.TensorMax(mask, Engine.TensorBroadcastTo(first, mask.Shape.ToArray()));
    }

    private Tensor<T> Pool(Tensor<T> states, Tensor<T>? mask)
    {
        int rows = states.Shape[0], length = states.Shape[1], width = states.Shape[2];
        mask ??= Tensor<T>.CreateDefault(new[] { rows, length }, NumOps.One);
        switch (_options.EmbeddingPoolingStrategy)
        {
            case EmbeddingPoolingStrategy.ClsToken:
                return Engine.Reshape(Engine.TensorNarrow(states, 1, 0, 1), new[] { rows, width });
            case EmbeddingPoolingStrategy.Mean:
                return WeightedMean(states, mask);
            case EmbeddingPoolingStrategy.WeightedMean:
                return WeightedMean(states, Engine.TensorMultiply(mask, Positions(rows, length)));
            case EmbeddingPoolingStrategy.LastToken:
                var reached = Engine.TensorMultiply(mask, Positions(rows, length));
                var last = Engine.TensorBroadcastTo(Engine.ReduceMax(reached, new[] { 1 }, true), new[] { rows, length });
                return WeightedMean(states, Engine.TensorEquals(reached, last));
            case EmbeddingPoolingStrategy.Max:
                var kept = Engine.TensorBroadcastTo(Engine.Reshape(mask, new[] { rows, length, 1 }), states.Shape.ToArray());
                var floor = Tensor<T>.CreateDefault(states.Shape.ToArray(), NumOps.FromDouble(-1e9));
                return Engine.ReduceMax(Engine.TensorWhere(kept, states, floor), new[] { 1 }, false);
            default:
                throw new NotSupportedException($"{_options.EmbeddingPoolingStrategy} is not a pooling strategy.");
        }
    }

    /// <summary>1, 2, 3, ... in every row.</summary>
    private Tensor<T> Positions(int rows, int length)
        => Engine.TensorBroadcastTo(Engine.Reshape(Engine.TensorArange<T>(1, length + 1), new[] { 1, length }), new[] { rows, length });

    private Tensor<T> WeightedMean(Tensor<T> states, Tensor<T> weights)
    {
        int rows = states.Shape[0], length = states.Shape[1];
        var spread = Engine.TensorBroadcastTo(Engine.Reshape(weights, new[] { rows, length, 1 }), states.Shape.ToArray());
        var sum = Engine.ReduceSum(Engine.TensorMultiply(states, spread), new[] { 1 }, false);
        var total = Engine.TensorBroadcastTo(Engine.ReduceSum(weights, new[] { 1 }, true), sum.Shape.ToArray());
        return Engine.TensorDivide(sum, total);
    }

    /// <summary>Scales the vectors along the last axis to length 1.</summary>
    private protected Tensor<T> Normalize(Tensor<T> vectors)
    {
        var squared = Engine.ReduceSum(Engine.TensorMultiply(vectors, vectors), new[] { vectors.Rank - 1 }, true);
        var norm = Engine.TensorSqrt(Engine.TensorAddScalar(squared, NumOps.FromDouble(1e-24)));
        return Engine.TensorDivide(vectors, Engine.TensorBroadcastTo(norm, vectors.Shape.ToArray()));
    }

    // ---------------------------------------------------------------- training

    /// <summary>
    /// Groups of texts train the model's own objective; single texts train towards target embeddings.
    /// </summary>
    protected override IReadOnlyList<TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        var parameters = TrainedParameters();
        if (!TrainsOwnObjective(input))
        {
            if (parameters is null) return null;
            var loss = LossFunction;
            return new[]
            {
                new TrainingObjective<T>(new[] { input, target }, data => loss.ComputeTapeLoss(Forward(data[0]), data[1])) { Parameters = parameters },
            };
        }

        CheckGroups(input, target);
        return new[]
        {
            new TrainingObjective<T>(ObjectiveData(input, target), GroupLoss) { AfterStep = OnObjectiveStep, Parameters = parameters },
        };
    }

    /// <summary>The tensors training changes; null for all of them.</summary>
    private protected virtual Func<IReadOnlyList<Tensor<T>>>? TrainedParameters() => null;

    /// <summary>Whether the model's own objective trains on this input.</summary>
    private protected virtual bool TrainsOwnObjective(Tensor<T> input) => input.Rank == 3;

    /// <summary>What the loss reads: the ids, the target, and whatever a model adds.</summary>
    private protected virtual IReadOnlyList<Tensor<T>> ObjectiveData(Tensor<T> input, Tensor<T> target) => new[] { input, target };

    private protected virtual void OnObjectiveStep()
    {
    }

    /// <summary>Refuses groups the objective cannot learn from.</summary>
    private protected virtual void CheckGroups(Tensor<T> input, Tensor<T> target)
    {
        int batch = input.Shape[0], size = input.Shape[1];
        switch (_options.TrainingObjective)
        {
            case EmbeddingTrainingObjective.InBatchContrastive:
                if (size < 2)
                    throw new ArgumentException("Contrastive training needs at least two texts per group: a text and its match.", nameof(input));
                RequireOthers(batch * (size - 1) >= 2,
                    "Contrastive training needs something to tell the match from: a batch of at least 2 groups, or a hard " +
                    "negative in each group.");
                break;
            case EmbeddingTrainingObjective.Triplet:
                if (size != 3)
                    throw new ArgumentException($"The triplet objective needs an anchor, a positive and a negative; got groups of {size}.", nameof(input));
                break;
            default:
                if (size != 2)
                    throw new ArgumentException($"The {_options.TrainingObjective} objective needs pairs of texts; got groups of {size}.", nameof(input));
                if (target.Length != batch)
                    throw new ArgumentException(
                        $"The {_options.TrainingObjective} objective needs one target value per pair: expected {batch}, got {target.Length}.", nameof(target));
                break;
        }
    }

    private bool _hasContrasted;

    /// <summary>
    /// Refuses a batch without anything to tell a match from, which would teach nothing. The small batch left over at the end of
    /// an epoch may pass: its loss is 0.
    /// </summary>
    private protected void RequireOthers(bool present, string message)
    {
        if (!present && !_hasContrasted) throw new ArgumentException(message);
        _hasContrasted = true;
    }

    /// <summary>The loss of a batch of groups.</summary>
    private protected virtual Tensor<T> GroupLoss(IReadOnlyList<Tensor<T>> data)
    {
        var ids = data[0];
        int batch = ids.Shape[0], size = ids.Shape[1], length = ids.Shape[2];
        var pooled = Pool(Engine.Reshape(ids, new[] { batch * size, length }));
        var groups = Engine.Reshape(pooled, new[] { batch, size, pooled.Shape[1] });
        switch (_options.TrainingObjective)
        {
            case EmbeddingTrainingObjective.Classification:
            {
                var u = Member(groups, 0);
                var v = Member(groups, 1);
                var features = Engine.TensorConcatenate(new[] { u, v, Engine.TensorAbs(Engine.TensorSubtract(u, v)) }, 1);
                return CrossEntropy(Head(0).Forward(features), Engine.Reshape(data[1], new[] { batch }));
            }

            case EmbeddingTrainingObjective.CosineRegression:
            {
                var u = Normalize(Member(groups, 0));
                var v = Normalize(Member(groups, 1));
                var cosine = Engine.ReduceSum(Engine.TensorMultiply(u, v), new[] { 1 }, false);
                var error = Engine.TensorSubtract(cosine, Engine.Reshape(data[1], new[] { batch }));
                return Engine.ReduceMean(Engine.TensorMultiply(error, error), new[] { 0 }, false);
            }

            case EmbeddingTrainingObjective.Triplet:
            {
                var gap = Engine.TensorSubtract(Distance(Member(groups, 0), Member(groups, 1)), Distance(Member(groups, 0), Member(groups, 2)));
                return Engine.ReduceMean(Engine.ReLU(Engine.TensorAddScalar(gap, NumOps.FromDouble(_options.TripletMargin))), new[] { 0 }, false);
            }

            default:
                return ContrastiveLoss(groups);
        }
    }

    /// <summary>The contrastive loss of pooled groups <c>[batch, texts, width]</c>.</summary>
    private protected virtual Tensor<T> ContrastiveLoss(Tensor<T> groups) => InBatchLoss(Normalize(groups), 0);

    /// <summary>
    /// Cross-entropy of every first text over all other texts of the batch, its own second text being the right one.
    /// </summary>
    /// <param name="groups">The vectors to multiply, <c>[batch, texts, width]</c>.</param>
    /// <param name="hardNegativeWeight">Added to the logits of a text's own hard negatives.</param>
    private protected Tensor<T> InBatchLoss(Tensor<T> groups, double hardNegativeWeight)
    {
        int batch = groups.Shape[0], others = groups.Shape[1] - 1, width = groups.Shape[2];
        // Matches first, then each column of hard negatives, so the right answer of row i is column i.
        var candidates = Engine.Reshape(Engine.TensorPermute(Engine.TensorNarrow(groups, 1, 1, others), new[] { 1, 0, 2 }).Contiguous(),
            new[] { others * batch, width });
        var logits = Scale(Engine.TensorMatMul(Member(groups, 0), Engine.TensorTranspose(candidates)));
        if (hardNegativeWeight != 0 && others > 1)
        {
            int columns = others * batch;
            var weights = new double[batch * columns];
            for (int column = 1; column < others; column++)
            {
                for (int row = 0; row < batch; row++)
                    weights[row * columns + column * batch + row] = hardNegativeWeight;
            }

            logits = Engine.TensorAdd(logits, new Tensor<T>(ConversionsHelper.FromDoubles<T>(weights), new[] { batch, columns }));
        }

        return CrossEntropy(logits, Engine.TensorArange<T>(0, batch));
    }

    /// <summary>Divides similarities by the temperature.</summary>
    private protected Tensor<T> Scale(Tensor<T> similarities)
        => Engine.TensorMultiplyScalar(similarities, NumOps.FromDouble(1.0 / _options.Temperature));

    /// <summary>Mean cross-entropy of logits <c>[rows, classes]</c> for class indices <c>[rows]</c>.</summary>
    private protected static Tensor<T> CrossEntropy(Tensor<T> logits, Tensor<T> labels)
        => new CrossEntropyWithLogitsLoss<T>().ComputeTapeLoss(logits, labels);

    /// <summary>The texts at one place of every group: <c>[batch, ...]</c>.</summary>
    private protected Tensor<T> Member(Tensor<T> groups, int index)
    {
        var shape = groups.Shape.ToArray();
        return Engine.Reshape(Engine.TensorNarrow(groups, 1, index, 1).Contiguous(), new[] { shape[0] }.Concat(shape.Skip(2)).ToArray());
    }

    private Tensor<T> Distance(Tensor<T> a, Tensor<T> b)
    {
        // torch.nn.functional.pairwise_distance adds 1e-6 to the difference, which keeps the gradient finite at 0.
        var difference = Engine.TensorAddScalar(Engine.TensorSubtract(a, b), NumOps.FromDouble(1e-6));
        return Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorMultiply(difference, difference), new[] { 1 }, false));
    }

    /// <inheritdoc/>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind
        => _options.TrainingObjective == EmbeddingTrainingObjective.InBatchContrastive
            ? TrainingObjectiveKind.ContrastiveAlignment
            : TrainingObjectiveKind.Supervised;

    /// <inheritdoc/>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc/>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            if (TrainsOwnObjective(input))
                return GroupLoss(ObjectiveData(input, target)).Data.Span[0];

            return LossFunction.ComputeTapeLoss(Forward(input), target).Data.Span[0];
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    // ---------------------------------------------------------------- checkpoint

    private void LoadPretrained(string path)
    {
        using var source = TorchCheckpointFile.OpenDirectory(BertCheckpoint.Folder(path));
        LoadWeights(source, _options);
        LoadHeads(source, _options);
    }

    /// <summary>Loads a checkpoint's encoder.</summary>
    private protected virtual void LoadWeights(TorchTensorSource source, TransformerEmbeddingOptions options)
    {
        var encoder = EncoderLayers().ToList();
        var embedding = encoder.OfType<BertEmbeddingLayer<T>>().FirstOrDefault()
            ?? throw new InvalidOperationException($"{GetType().Name} can load a BERT checkpoint only into its own BERT encoder.");
        BertCheckpoint.LoadEncoder(Engine, embedding, encoder.OfType<TransformerEncoderBlock<T>>().ToList(), source, BertCheckpoint.Prefix(source));
    }

    /// <summary>Loads the heads a checkpoint holds; those it lacks keep their random start.</summary>
    private protected virtual void LoadHeads(TorchTensorSource source, TransformerEmbeddingOptions options)
    {
    }

    /// <summary>
    /// Returns metadata about the model.
    /// </summary>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        Name = "TransformerEmbeddingNetwork",
        Description = "BERT encoder for sentence embeddings (Sentence-BERT)",
        Complexity = ParameterCount,
        AdditionalInfo = new Dictionary<string, object>
        {
            { "EmbeddingDimension", EmbeddingDimension },
            { "NumLayers", _options.NumLayers },
            { "NumHeads", _options.NumHeads },
            { "EmbeddingPoolingStrategy", _options.EmbeddingPoolingStrategy.ToString() },
            { "TrainingObjective", _options.TrainingObjective.ToString() },
        },
    };
}
