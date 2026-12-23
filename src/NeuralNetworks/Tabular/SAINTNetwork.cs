using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// SAINT: a network for tables with attention between the columns of a row and between the rows of a batch.
/// </summary>
/// <remarks>
/// <para>
/// Reference: Somepalli et al. 2021, "SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive
/// Pre-Training", and the authors' code at github.com/somepago/saint. <see cref="SAINTOptions{T}.Attention"/> picks between the
/// paper's three variants.
/// </para>
/// <para>
/// With attention between rows a prediction depends on the rows passed in together, so predict on batches of about the size
/// you train with. With <see cref="TabularAttention.Columns"/> every row is predicted on its own.
/// </para>
/// <para>
/// <b>For Beginners:</b> SAINT can look up similar rows while it predicts, which helps when values are missing or noisy. If you
/// have many rows without an answer and few with one, call <see cref="Pretrain"/> on all of them first.
/// </para>
/// <para>
/// The architecture's task decides the output and the loss: probabilities for binary, multi-class and multi-label
/// classification, plain numbers for regression.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // A table with columns age, city (50 cities), job (12 jobs) and income, and a yes/no answer.
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     InputType.OneDimensional, NeuralNetworkTaskType.BinaryClassification, inputSize: 4, outputSize: 1);
/// var options = new SAINTOptions&lt;float&gt;
/// {
///     CategoricalColumns = new[] { 1, 2 },
///     CategoricalCardinalities = new[] { 50, 12 }
/// };
/// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new SAINTNetwork&lt;float&gt;(architecture, options))
///     .ConfigureDataLoader(DataLoaders.FromTensors(trainX, trainY))
///     .BuildAsync();
/// var probabilities = result.Predict(testX);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive Pre-Training",
    "https://arxiv.org/abs/2106.01342",
    Year = 2021,
    Authors = "Somepalli, G., Goldblum, M., Schwarzschild, A., Bruss, C. B., & Goldstein, T.")]
[PaperOptimizer(OptimizerKind.AdamW, Beta1 = 0.9, Beta2 = 0.999, WeightDecay = 0.01,
                LearningRate = 0.0001, ReferenceBatchSize = 256,
                Source = "Somepalli et al. 2021, Training: AdamW with beta1 0.9, beta2 0.999, decay 0.01 and a learning rate of 0.0001 with batches of size 256.")]
public partial class SAINTNetwork<T> : TabularNeuralNetworkBase<T>, IPretrainsOnRows<T>
{
    private SAINTOptions<T> _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    /// <summary>
    /// Gets the SAINT-specific options.
    /// </summary>
    public new SAINTOptions<T> Options => _options;

    /// <summary>
    /// Gets the length of the vector that stands for a cell.
    /// </summary>
    public int EmbeddingDimension => _options.EmbeddingDimension;

    /// <summary>
    /// Gets the number of attention heads.
    /// </summary>
    public int NumHeads => _options.NumHeads;

    /// <summary>
    /// Gets the number of stages.
    /// </summary>
    public int NumLayers => _options.EffectiveNumLayers;

    /// <summary>
    /// Initializes a regression network for ten numeric columns and ten outputs.
    /// </summary>
    public SAINTNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            outputSize: 10))
    {
    }

    /// <summary>
    /// Initializes the network for a table.
    /// </summary>
    /// <param name="architecture">The number of columns and outputs, and the task, which picks the output and the loss.</param>
    /// <param name="options">The settings, or null for the defaults.</param>
    /// <param name="optimizer">The optimizer, or null for the paper's AdamW.</param>
    /// <param name="lossFunction">The loss, or null for the task's default.</param>
    public SAINTNetwork(NeuralNetworkArchitecture<T> architecture,
        SAINTOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ??= NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new SAINTOptions<T>()).MaxGradNorm)
    {
        options.Validate(architecture.CalculatedInputSize);
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction;
        InitializeLayers();
        _optimizer = PaperOptimizerFactory.VerifyHandBuilt(this, optimizer ?? CreateAdamW());
    }

    private AdamWOptimizer<T, Tensor<T>, Tensor<T>> CreateAdamW()
        => new(this, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            WeightDecay = _options.WeightDecay,
            UseAdaptiveLearningRate = false,
            UseAdaptiveBetas = false,
            EnableGradientClipping = false,
        });

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultSAINTLayers(Architecture, _options));
        }
    }

    private protected override bool HasOutdatedLayers => Layers.Count > 0 && Layers[0] is FeatureTokenizerLayer<T>;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Accelerate(input, () =>
        {
            Tensor<T> currentOutput = input;
            foreach (var layer in Layers)
            {
                currentOutput = layer.Forward(currentOutput);
            }

            return currentOutput;
        });
    }

    private SAINTEncoderLayer<T> Encoder(string purpose)
        => Layers.Count > 0 && Layers[0] is SAINTEncoderLayer<T> encoder
            ? encoder
            : throw new InvalidOperationException($"{purpose} needs the network's own layers, not custom ones.");

    /// <summary>
    /// Trains everything below the head on rows without answers. Train the network on the rows with answers afterwards, by
    /// itself or through the model builder.
    /// </summary>
    /// <param name="rows">The table, <c>[rows, columns]</c>.</param>
    /// <returns>The average loss of each epoch.</returns>
    /// <remarks>
    /// <para>
    /// Somepalli et al. 2021, section 4. In a spoiled view of each batch some cells come from other rows, and the vectors of two
    /// rows are mixed. The network learns to tell which spoiled row belongs to which original (contrastive loss), and to
    /// recover the original cells (denoising loss). Cells without a value are not recovered. The extra networks this needs are
    /// discarded at the end.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Answers are often expensive and rows are cheap. Here the network first learns from the rows alone
    /// how their columns belong together, and then needs fewer answers. The returned losses should go down; if they don't, use
    /// more epochs or a higher learning rate.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">The network has custom layers, or the weights of all losses are 0.</exception>
    public IReadOnlyList<double> Pretrain(Tensor<T> rows) => Pretrain(rows, _options.PretrainingEpochs, _options.PretrainingBatchSize);

    /// <inheritdoc/>
    IReadOnlyList<double> IPretrainsOnRows<T>.Pretrain(Tensor<T> rows, int? epochs, int? batchSize)
        => Pretrain(rows, epochs ?? _options.PretrainingEpochs, batchSize ?? _options.PretrainingBatchSize);

    /// <inheritdoc/>
    int IPretrainsOnRows<T>.PretrainingBatchSize => _options.PretrainingBatchSize;

    /// <inheritdoc/>
    Tensor<T> IPretrainsOnRows<T>.Encode(Tensor<T> rows) => EncodeRows(rows);

    private IReadOnlyList<double> Pretrain(Tensor<T> rows, int epochs, int batchSize)
    {
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        var task = new SAINTPretrainingTask<T>(Engine, Encoder("Pre-training"), _options, ModelRandom);
        return PretrainOn(rows, epochs, CreateAdamW(), table => task.Batches(table, batchSize), task.Loss, task.Parameters);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Attention depends on the rows it looks at, so this always throws. Use <see cref="GetAttentionFeatureImportance"/>.
    /// </remarks>
    public override Dictionary<string, T> GetFeatureImportance()
        => throw new NotSupportedException(
            "SAINT measures the importance of columns on data. Call GetAttentionFeatureImportance(rows) instead.");

    /// <summary>
    /// Gets how much the [CLS] token, from which the network predicts, attends to each column, averaged over the given rows, all
    /// heads and all blocks between columns.
    /// </summary>
    /// <param name="rows">The table to measure on, <c>[rows, columns]</c>.</param>
    /// <returns>
    /// One value per column, named <c>feature_</c> and the column's index in the table. With the share of [CLS] itself they sum
    /// to 1.
    /// </returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A column with a high value is one the network looks at a lot. That is a hint, not proof of what
    /// decides its answer.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">The network has custom layers or only attends between rows.</exception>
    public Dictionary<string, T> GetAttentionFeatureImportance(Tensor<T> rows)
    {
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        var encoder = Encoder("Attention importance");
        if (_options.Attention == TabularAttention.Rows)
            throw new InvalidOperationException("Attention between rows only (TabularAttention.Rows) says nothing about single columns.");
        bool training = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGrad = new NoGradScope<T>();
            var attentions = new List<Tensor<T>>();
            encoder.Refine(encoder.Embed(rows), attentions);
            int columns = encoder.TokenColumns.Length;
            var total = attentions
                .Select(attention => Engine.ReduceMean(
                    Engine.TensorSlice(attention, new[] { 0, 0, 1 }, new[] { attention.Shape[0], 1, columns }), new[] { 0, 1 }, keepDims: false))
                .Aggregate(Engine.TensorAdd);
            var mean = Engine.TensorDivideScalar(total, NumOps.FromDouble(attentions.Count)).ToVector().ToArray();
            return encoder.TokenColumns.Select((column, i) => (column, value: mean[i])).OrderBy(entry => entry.column)
                .ToDictionary(entry => $"feature_{entry.column}", entry => entry.value);
        }
        finally
        {
            SetTrainingMode(training);
        }
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "Architecture", "SAINT" },
                { "NumFeatures", Architecture.CalculatedInputSize },
                { "OutputDim", Architecture.OutputSize },
                { "Attention", _options.Attention.ToString() },
                { "EmbeddingDimension", _options.EmbeddingDimension },
                { "NumHeads", _options.NumHeads },
                { "NumLayers", NumLayers },
                { "CategoricalColumns", _options.CategoricalCardinalities?.Length ?? 0 },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
