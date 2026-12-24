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
/// NODE (Neural Oblivious Decision Ensembles): an ensemble of decision trees for tables that is trained like a neural network.
/// </summary>
/// <remarks>
/// <para>
/// Reference: Popov, Morozov and Babenko 2019, "Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data". The
/// trees, their start and the default optimizer are those of the authors' code.
/// </para>
/// <para>
/// The split points start at values of the first training batch. The authors advise at least 1000 rows for that; with smaller
/// batches, call <see cref="InitializeFrom"/> on a larger part of the table before training.
/// </para>
/// <para>
/// <b>For Beginners:</b> Tree ensembles are strong on tables. This network learns its trees with the same method as other
/// networks, so several layers of trees can work together. Give it columns of a similar scale; the authors turn every column
/// into a normal distribution first (<c>QuantileTransformer</c>), and scale a regression target to mean 0 and deviation 1.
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
/// var network = new NODENetwork&lt;float&gt;(architecture, new NODEOptions&lt;float&gt;
/// {
///     CategoricalColumns = new[] { 1, 2 },
///     CategoricalCardinalities = new[] { 50, 12 }
/// });
/// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(network)
///     .ConfigureDataLoader(DataLoaders.FromTensors(trainX, trainY))
///     .BuildAsync();
/// var probabilities = result.Predict(testX);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data",
    "https://arxiv.org/abs/1909.06312",
    Year = 2020,
    Authors = "Popov, S., Morozov, S., & Babenko, A.")]
[PaperOptimizer(OptimizerKind.QHAdam, LearningRate = 1e-3, Beta1 = 0.95, Beta2 = 0.998, ReferenceBatchSize = 1024,
                Source = "Popov et al. 2019, Sec. 3.4 (quasi-hyperbolic Adam) and the authors' notebooks: nus 0.7 and 1, betas "
                        + "0.95 and 0.998, qhoptim's learning rate 0.001, batches of 1024.")]
public partial class NODENetwork<T> : TabularNeuralNetworkBase<T>
{
    private NODEOptions<T> _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    // The weights after every CheckpointInterval-th training step, the newest last. They are not saved with the network.
    [Scratch]
    private readonly List<Vector<T>> _checkpoints = new();
    [Scratch]
    private int _stepsSinceCheckpoint;

    /// <summary>
    /// Gets the NODE-specific options.
    /// </summary>
    public new NODEOptions<T> Options => _options;

    /// <summary>
    /// Gets the number of trees of each layer.
    /// </summary>
    public int NumTrees => _options.NumTrees;

    /// <summary>
    /// Gets the number of splits of a tree.
    /// </summary>
    public int TreeDepth => _options.TreeDepth;

    /// <summary>
    /// Initializes a regression network for ten numeric columns and ten outputs.
    /// </summary>
    public NODENetwork()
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
    /// <param name="optimizer">The optimizer, or null for the paper's quasi-hyperbolic Adam.</param>
    /// <param name="lossFunction">The loss, or null for the task's default.</param>
    public NODENetwork(NeuralNetworkArchitecture<T> architecture,
        NODEOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ??= NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), options ??= new NODEOptions<T>())
    {
        options.Validate(architecture.CalculatedInputSize);
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction;
        InitializeLayers();
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new QHAdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new QHAdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    Beta1 = _options.Beta1,
                    Beta2 = _options.Beta2,
                    Nu1 = _options.Nu1,
                    Nu2 = _options.Nu2,
                    UseAdaptiveLearningRate = false,
                    EnableGradientClipping = false,
                }));
    }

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
            Layers.AddRange(LayerHelper<T>.CreateDefaultNODELayers(Architecture, _options));
        }
    }

    private protected override bool HasOutdatedLayers => Layers.Count > 0 && Layers[0] is NodeEnsembleLayer<T>;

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

    /// <summary>
    /// Starts the split points at values these rows have, and makes the splits as soft as the rows are spread.
    /// </summary>
    /// <param name="rows">Rows of the training table, <c>[rows, columns]</c>. The authors advise at least 1000.</param>
    /// <remarks>
    /// Training does this by itself on its first batch, unless this method ran before. Calling it on a trained network discards
    /// the split points it learned.
    /// </remarks>
    public void InitializeFrom(Tensor<T> rows)
    {
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        if (rows.Rank != 2 || rows.Shape[0] == 0)
            throw new ArgumentException("The split points need a table of [rows, columns] with at least one row.", nameof(rows));
        var trees = Trees("Starting from data");
        bool training = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGrad = new NoGradScope<T>();
            trees.InitializeFrom(Layers[0] is TabularFeatureEncoderLayer<T> encoder ? encoder.Forward(rows) : rows, ModelRandom);
        }
        finally
        {
            SetTrainingMode(training);
        }
        InvalidateWeightCachesAfterSuccessfulWeightUpdate();
    }

    /// <inheritdoc/>
    private protected override bool PreparesWholeBatch => true;

    /// <inheritdoc/>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        if (Layers.OfType<ObliviousTreeBlockLayer<T>>().FirstOrDefault() is { StartedFromData: false })
            InitializeFrom(input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input);
        KeepCheckpoint();
        _stepsSinceCheckpoint++;
    }

    private void KeepCheckpoint()
    {
        if (_options.CheckpointInterval == 0 || _stepsSinceCheckpoint < _options.CheckpointInterval) return;
        _stepsSinceCheckpoint = 0;
        _checkpoints.Add(GetParameters().Clone());
        while (_checkpoints.Count > _options.AveragedCheckpoints) _checkpoints.RemoveAt(0);
    }

    /// <summary>
    /// Replaces the weights by their average over the last checkpoints, which usually predicts better than the last weights
    /// alone. The authors evaluate this average.
    /// </summary>
    /// <returns>The number of checkpoints averaged, at most <see cref="NODEOptions{T}.AveragedCheckpoints"/>.</returns>
    /// <exception cref="InvalidOperationException">
    /// Training has not reached the first checkpoint, or checkpoints are off.
    /// </exception>
    /// <remarks>
    /// The network keeps a checkpoint every <see cref="NODEOptions{T}.CheckpointInterval"/> training steps, in memory only: a
    /// loaded or copied network has none. Training that continues afterwards starts from the average.
    /// </remarks>
    public int AverageCheckpoints()
    {
        KeepCheckpoint();
        int count = _checkpoints.Count;
        if (count == 0)
            throw new InvalidOperationException(_options.CheckpointInterval == 0
                ? "The network keeps no checkpoints because CheckpointInterval is 0."
                : $"The first checkpoint comes after {_options.CheckpointInterval} training steps. Train longer or lower CheckpointInterval.");
        var total = _checkpoints.Select(weights => Tensor<T>.FromVector(weights)).Aggregate(Engine.TensorAdd);
        SetParameters(Engine.TensorDivideScalar(total, NumOps.FromDouble(count)).ToVector());
        InvalidateWeightCachesAfterSuccessfulWeightUpdate();
        return count;
    }

    private ObliviousTreeBlockLayer<T> Trees(string purpose)
        => Layers.OfType<ObliviousTreeBlockLayer<T>>().FirstOrDefault()
            ?? throw new InvalidOperationException($"{purpose} needs the network's own layers, not custom ones.");

    /// <summary>
    /// Gets how much the splits of all trees look at each column. The shares add up to 1.
    /// </summary>
    /// <returns>The share of each column, named <c>feature_0</c>, <c>feature_1</c> and so on.</returns>
    /// <remarks>
    /// This is read from the trees, not measured on data: a column can be looked at often and still change little. With several
    /// layers, what the later ones take from the earlier trees is left out.
    /// </remarks>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var use = Trees("The importance of columns").FeatureUse().Select(NumOps.ToDouble).ToArray();
        double sum = use.Sum();
        var columns = Layers[0] is TabularFeatureEncoderLayer<T> encoder ? encoder.FeatureColumns : Enumerable.Range(0, use.Length).ToArray();
        return columns.Zip(use, (column, value) => (column, value))
            .GroupBy(entry => entry.column, entry => entry.value)
            .OrderBy(group => group.Key)
            .ToDictionary(group => $"feature_{group.Key}", group => NumOps.FromDouble(group.Sum() / sum));
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "Architecture", "NODE" },
                { "NumFeatures", Architecture.CalculatedInputSize },
                { "OutputDim", Architecture.OutputSize },
                { "NumLayers", _options.NumLayers },
                { "NumTrees", _options.NumTrees },
                { "TreeDepth", _options.TreeDepth },
                { "ChoiceFunction", _options.ChoiceFunction.ToString() },
                { "CategoricalColumns", _options.CategoricalCardinalities?.Length ?? 0 },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
