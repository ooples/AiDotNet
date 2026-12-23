using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// TabNet: a network for tables that works in steps, each of which looks at a few columns of the row, and that can say which
/// columns it used.
/// </summary>
/// <remarks>
/// <para>
/// Reference: Arik and Pfister 2021, "TabNet: Attentive Interpretable Tabular Learning". The layers are those of the authors'
/// code; pre-training, which that code doesn't have, follows the pytorch-tabnet package.
/// </para>
/// <para>
/// <b>For Beginners:</b> After training, call <see cref="Explain"/> to see which columns mattered for a row, or
/// <see cref="GetAttentionFeatureImportance"/> for a whole table. If you have many rows without an answer and few with one, call
/// <see cref="Pretrain"/> on all of them first.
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
/// var network = new TabNetNetwork&lt;float&gt;(architecture, new TabNetOptions&lt;float&gt;
/// {
///     CategoricalColumns = new[] { 1, 2 },
///     CategoricalCardinalities = new[] { 50, 12 }
/// });
/// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(network)
///     .ConfigureDataLoader(DataLoaders.FromTensors(trainX, trainY))
///     .BuildAsync();
/// var probabilities = result.Predict(testX);
/// var shares = network.Explain(testX).Importance;
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TabNet: Attentive Interpretable Tabular Learning",
    "https://arxiv.org/abs/1908.07442",
    Year = 2021,
    Authors = "Arik, S. O. & Pfister, T.")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.02, DecayRate = 0.95, StepSize = 500, ReferenceBatchSize = 16384,
                Schedule = LearningRateSchedulerType.Exponential,
                Source = "Arik and Pfister 2021, Appendix, Forest Cover Type: Adam with a learning rate of 0.02, decayed by 0.95 "
                        + "every 500 iterations with an exponential decay, and batches of 16384.")]
public partial class TabNetNetwork<T> : TabularNeuralNetworkBase<T>, IPretrainsOnRows<T>
{
    private TabNetOptions<T> _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    /// <summary>
    /// Gets the TabNet-specific options.
    /// </summary>
    public new TabNetOptions<T> Options => _options;

    /// <summary>
    /// Gets the number of decision steps.
    /// </summary>
    public int NumDecisionSteps => _options.NumDecisionSteps;

    /// <summary>
    /// Gets the width of what a step passes on to choose the next step's columns.
    /// </summary>
    public int FeatureDimension => _options.FeatureDimension;

    /// <summary>
    /// Initializes a regression network for ten numeric columns and ten outputs.
    /// </summary>
    public TabNetNetwork()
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
    /// <param name="optimizer">The optimizer, or null for the paper's Adam.</param>
    /// <param name="lossFunction">The loss, or null for the task's default.</param>
    public TabNetNetwork(NeuralNetworkArchitecture<T> architecture,
        TabNetOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ??= NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new TabNetOptions<T>()).MaxGradNorm)
    {
        options.Validate(architecture.CalculatedInputSize);
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction;
        InitializeLayers();
        _optimizer = PaperOptimizerFactory.VerifyHandBuilt(this, optimizer ?? CreateAdam());
    }

    private AdamOptimizer<T, Tensor<T>, Tensor<T>> CreateAdam()
        => new(this, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            LearningRateScheduler = _options.CreateSchedule(),
            SchedulerStepMode = SchedulerStepMode.StepPerBatch,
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultTabNetLayers(Architecture, _options));
        }
    }

    private protected override bool HasOutdatedLayers => Layers.Count > 0 && Layers[0] is TabNetEncoderLayer<T>;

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

    private TabNetAttentiveEncoderLayer<T> Encoder(string purpose)
        => Layers.Count > 0 && Layers[0] is TabNetAttentiveEncoderLayer<T> encoder
            ? encoder
            : throw new InvalidOperationException($"{purpose} needs the network's own layers, not custom ones.");

    /// <inheritdoc/>
    /// <remarks>
    /// The loss is the task's loss plus <see cref="TabNetOptions{T}.SparsityCoefficient"/> times the entropy of the masks, averaged
    /// over rows and steps.
    /// </remarks>
    protected override Tensor<T>? ConsumeAuxiliaryTapeLoss() => WeightedSparsityLoss(Layers, _options.SparsityCoefficient, Engine);

    /// <summary>
    /// <paramref name="coefficient"/> times the mask entropy of the TabNet encoders in <paramref name="layers"/>, or null when none
    /// ran a training pass or the coefficient is 0. Takes every encoder's term, so none stays behind.
    /// </summary>
    internal static Tensor<T>? WeightedSparsityLoss(IEnumerable<ILayer<T>> layers, double coefficient, IEngine engine)
    {
        Tensor<T>? total = null;
        foreach (var encoder in layers.OfType<TabNetAttentiveEncoderLayer<T>>())
        {
            var term = encoder.TakeSparsityLoss();
            if (term is null || !(coefficient > 0)) continue;
            var weighted = engine.TensorMultiplyScalar(term, MathHelper.GetNumericOperations<T>().FromDouble(coefficient));
            total = total is null ? weighted : engine.TensorAdd(total, weighted);
        }
        return total;
    }

    /// <summary>
    /// Trains the steps on rows without answers: some cells are hidden, and the network learns to recover them from the others.
    /// </summary>
    /// <param name="rows">The table, <c>[rows, columns]</c>.</param>
    /// <returns>The average loss of each epoch.</returns>
    /// <remarks>
    /// <para>
    /// The output layer keeps its weights; a decoder that only pre-training needs is thrown away. The settings are the options
    /// that start with <c>Pretraining</c>, and the learning rate starts again at the beginning.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Call this before you train with answers. It helps most when only a small part of your rows have one.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">The network has custom layers.</exception>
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
        var task = new TabNetPretrainingTask<T>(Engine, Encoder("Pre-training"), _options, ModelRandom);
        return PretrainOn(rows, epochs, CreateAdam(), table => task.Batches(table, batchSize), task.Loss, task.Parameters);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The masks depend on the rows, so this always throws. Use <see cref="GetAttentionFeatureImportance"/> or <see cref="Explain"/>.
    /// </remarks>
    public override Dictionary<string, T> GetFeatureImportance()
        => throw new NotSupportedException(
            "TabNet measures the importance of columns on data. Call GetAttentionFeatureImportance(rows) or Explain(rows) instead.");

    /// <summary>
    /// Gets how much the network uses each column for the given rows: the importance of <see cref="Explain"/>, summed over the rows.
    /// </summary>
    /// <param name="rows">The table to measure on, <c>[rows, columns]</c>.</param>
    /// <returns>
    /// One value per column, named <c>feature_</c> and the column's index in the table. They sum to 1, or are all 0 when no step
    /// decided anything.
    /// </returns>
    /// <exception cref="InvalidOperationException">The network has custom layers.</exception>
    public Dictionary<string, T> GetAttentionFeatureImportance(Tensor<T> rows)
    {
        var total = Engine.ReduceSum(Explain(rows).Importance, new[] { 0 }, keepDims: false).ToVector().Select(NumOps.ToDouble).ToArray();
        double sum = total.Sum();
        var shares = ConversionsHelper.FromDoubles<T>(total.Select(value => sum > 0 ? value / sum : 0.0).ToArray());
        return Enumerable.Range(0, shares.Length).ToDictionary(column => $"feature_{column}", column => shares[column]);
    }

    /// <summary>
    /// Gets how much the network used each column for each row (Arik and Pfister 2021, section 3, "Interpretability").
    /// </summary>
    /// <param name="rows">The rows to explain, <c>[rows, columns]</c>.</param>
    /// <returns>The importance of the columns for each row, and the mask of each step.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A step that adds nothing to the answer counts nothing, however much it looked at a column.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">The network has custom layers.</exception>
    public TabNetExplanation<T> Explain(Tensor<T> rows)
    {
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        var encoder = Encoder("An explanation");
        bool training = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGrad = new NoGradScope<T>();
            var (importance, masks) = encoder.Explain(rows);
            return new TabNetExplanation<T>(importance, masks);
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
                { "Architecture", "TabNet" },
                { "NumFeatures", Architecture.CalculatedInputSize },
                { "OutputDim", Architecture.OutputSize },
                { "NumDecisionSteps", _options.NumDecisionSteps },
                { "FeatureDimension", _options.FeatureDimension },
                { "OutputDimension", _options.OutputDimension },
                { "RelaxationFactor", _options.RelaxationFactor },
                { "SparsityCoefficient", _options.SparsityCoefficient },
                { "CategoricalColumns", _options.CategoricalCardinalities?.Length ?? 0 },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
