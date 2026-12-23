using AiDotNet.Optimizers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// TabTransformer: a network for tables that refines the categorical columns of a row with each other in a transformer and
/// predicts from the result and the numeric columns.
/// </summary>
/// <remarks>
/// <para>
/// Reference: Huang et al. 2020, "TabTransformer: Tabular Data Modeling Using Contextual Embeddings". The authors published
/// no code, so the network follows the paper; <see cref="TabTransformerOptions{T}"/> also covers the variant of the
/// <c>tab-transformer-pytorch</c> package.
/// </para>
/// <para>
/// <b>For Beginners:</b> Use it for tables with several categorical columns that belong together, such as city, job and
/// product. If you have many rows without an answer and few with one, call <see cref="Pretrain"/> on all of them first.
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
/// var options = new TabTransformerOptions&lt;float&gt;
/// {
///     CategoricalColumns = new[] { 1, 2 },
///     CategoricalCardinalities = new[] { 50, 12 }
/// };
/// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new TabTransformerNetwork&lt;float&gt;(architecture, options))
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
[ResearchPaper("TabTransformer: Tabular Data Modeling Using Contextual Embeddings",
    "https://arxiv.org/abs/2012.06678",
    Year = 2020,
    Authors = "Xin Huang, Ashish Khetan, Milan Cvitkovic, Zohar Karnin")]
[PaperOptimizer(OptimizerKind.AdamW, Provenance = RecipeProvenance.PerDataset,
                Source = "Huang et al. 2020, Experiments: AdamW with a constant learning rate throughout each training job. No rate is declared because the paper tunes it per dataset by hyperparameter search rather than stating one.")]
public partial class TabTransformerNetwork<T> : TabularNeuralNetworkBase<T>
{
    private TabTransformerOptions<T> _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    /// <summary>
    /// Gets the TabTransformer-specific options.
    /// </summary>
    public new TabTransformerOptions<T> Options => _options;

    /// <summary>
    /// Gets the length of the vector that stands for a category.
    /// </summary>
    public int EmbeddingDimension => _options.EmbeddingDimension;

    /// <summary>
    /// Gets the number of attention heads.
    /// </summary>
    public int NumHeads => _options.NumHeads;

    /// <summary>
    /// Gets the number of transformer blocks.
    /// </summary>
    public int NumLayers => _options.NumLayers;

    /// <summary>
    /// Initializes a regression network for ten numeric columns and ten outputs.
    /// </summary>
    public TabTransformerNetwork()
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
    /// <param name="options">The settings, or null for the paper's defaults.</param>
    /// <param name="optimizer">The optimizer, or null for the paper's AdamW.</param>
    /// <param name="lossFunction">The loss, or null for the task's default.</param>
    public TabTransformerNetwork(NeuralNetworkArchitecture<T> architecture,
        TabTransformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ??= NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new TabTransformerOptions<T>()).MaxGradNorm)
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultTabTransformerLayers(Architecture, _options));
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

    private TabTransformerEncoderLayer<T> CategoricalEncoder(string purpose)
    {
        if (Layers.Count == 0 || Layers[0] is not TabTransformerEncoderLayer<T> encoder)
            throw new InvalidOperationException($"{purpose} needs the network's own layers, not custom ones.");
        if (encoder.CategoricalColumns.Length == 0)
            throw new InvalidOperationException($"{purpose} needs categorical columns. Set CategoricalCardinalities.");
        return encoder;
    }

    /// <summary>
    /// Trains the vectors of the categories and the transformer on rows without answers. Train the network on the rows with
    /// answers afterwards, by itself or through the model builder.
    /// </summary>
    /// <param name="rows">The table, <c>[rows, columns]</c>. The numeric columns are not used.</param>
    /// <returns>The average loss of each epoch.</returns>
    /// <remarks>
    /// <para>
    /// Huang et al. 2020, section 2. <see cref="TabTransformerOptions{T}.PretrainingMethod"/> picks the method. In each row
    /// that share of the categorical cells is chosen anew in every epoch, with a classifier of its own for each column. The
    /// classifiers are discarded at the end.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Answers are often expensive and rows are cheap. Here the network first learns from the rows
    /// alone which categories go together, and then needs fewer answers. The returned losses should go down; if they don't,
    /// use more epochs or a higher learning rate.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// The network has custom layers or no categorical columns, or the chosen method doesn't fit the columns.
    /// </exception>
    public IReadOnlyList<double> Pretrain(Tensor<T> rows)
    {
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        var encoder = CategoricalEncoder("Pre-training");
        if (rows.Rank != 2 || rows.Shape[0] == 0)
            throw new ArgumentException("Pre-training needs a table of [rows, columns] with at least one row.", nameof(rows));
        var task = new TabularPretrainingTask<T>(Engine, encoder, _options, ModelRandom);
        var optimizer = CreateAdamW();
        var losses = new double[_options.PretrainingEpochs];
        bool training = IsTrainingMode;
        SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < losses.Length; epoch++)
            {
                int seen = 0;
                foreach (var batch in task.Batches(rows))
                {
                    var loss = TrainDeclaredObjective(new Training.TrainingObjective<T>(batch, task.Loss)
                    {
                        Optimizer = optimizer,
                        Parameters = () => task.Parameters,
                    });
                    int count = batch[0].Shape[0];
                    losses[epoch] += NumOps.ToDouble(loss) * count;
                    seen += count;
                }
                losses[epoch] /= seen;
            }
        }
        finally
        {
            SetTrainingMode(training);
            InvalidateWeightCachesAfterSuccessfulWeightUpdate();
        }
        return losses;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Attention depends on the rows it looks at, so this always throws. Use <see cref="GetAttentionFeatureImportance"/>.
    /// </remarks>
    public override Dictionary<string, T> GetFeatureImportance()
        => throw new NotSupportedException(
            "TabTransformer measures the importance of columns on data. Call GetAttentionFeatureImportance(rows) instead.");

    /// <summary>
    /// Gets how much attention each categorical column receives, averaged over the given rows, all blocks, heads and columns.
    /// </summary>
    /// <param name="rows">The table to measure on, <c>[rows, columns]</c>.</param>
    /// <returns>
    /// One value per categorical column, named <c>feature_</c> and the column's index in the table. They sum to 1. Numeric
    /// columns are left out, because they don't pass through the attention.
    /// </returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A column with a high value influences the vectors of the other categorical columns a lot. That is
    /// a hint at what the network looks at, not proof of what decides its answer.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">The network has custom layers or no categorical columns.</exception>
    public Dictionary<string, T> GetAttentionFeatureImportance(Tensor<T> rows)
    {
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        var encoder = CategoricalEncoder("Attention importance");
        bool training = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGrad = new NoGradScope<T>();
            var attentions = new List<Tensor<T>>();
            encoder.Contextualize(rows, attentions);
            var total = attentions.Select(attention => Engine.ReduceMean(attention, new[] { 0, 1 }, keepDims: false))
                .Aggregate(Engine.TensorAdd);
            var mean = Engine.TensorDivideScalar(total, NumOps.FromDouble(attentions.Count)).ToVector().ToArray();
            return encoder.CategoricalColumns.Select((column, i) => (column, value: mean[i])).OrderBy(entry => entry.column)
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
                { "Architecture", "TabTransformer" },
                { "NumFeatures", Architecture.CalculatedInputSize },
                { "OutputDim", Architecture.OutputSize },
                { "EmbeddingDimension", _options.EmbeddingDimension },
                { "NumHeads", _options.NumHeads },
                { "NumLayers", _options.NumLayers },
                { "CategoricalColumns", _options.CategoricalCardinalities?.Length ?? 0 },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
