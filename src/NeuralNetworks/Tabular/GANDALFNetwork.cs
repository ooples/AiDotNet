using AiDotNet.Optimizers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// GANDALF (Gated Adaptive Network for Deep Automated Learning of Features): a small, fast network for tables that learns in
/// several stages which features to use and how to combine them.
/// </summary>
/// <remarks>
/// <para>
/// Reference: Joseph and Raj 2022, "GANDALF: Gated Adaptive Network for Deep Automated Learning of Features". Layers, defaults,
/// initial weights and optimizer follow the authors' <c>pytorch_tabular</c> package.
/// </para>
/// <para>
/// <b>For Beginners:</b> Each stage picks the features it finds useful and mixes them into what the earlier stages built,
/// with gates that decide how much to keep and how much to replace. The picks can be read afterwards:
/// <see cref="GetFeatureImportance"/> shows how much each column was used.
/// </para>
/// <para>
/// The architecture's task decides the output and the loss: probabilities for binary, multi-class and multi-label
/// classification, plain numbers for regression.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // A table with columns age, color (3 colors) and income, and a yes/no answer.
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     InputType.OneDimensional, NeuralNetworkTaskType.BinaryClassification, inputSize: 3, outputSize: 1);
/// var options = new GANDALFOptions&lt;float&gt;
/// {
///     CategoricalColumns = new[] { 1 },
///     CategoricalCardinalities = new[] { 3 }
/// };
/// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new GANDALFNetwork&lt;float&gt;(architecture, options))
///     .ConfigureDataLoader(DataLoaders.FromTensors(trainX, trainY))
///     .BuildAsync();
/// var probabilities = result.Predict(testX);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("GANDALF: Gated Adaptive Network for Deep Automated Learning of Features",
    "https://arxiv.org/abs/2207.08548",
    Year = 2022,
    Authors = "Joseph, M. & Raj, H.")]
[PaperOptimizer(OptimizerKind.Adam,
                LearningRate = 1e-3,
                Source = "The defaults of pytorch_tabular, the authors' package: Adam, rate 1e-3, no weight decay, no clipping.")]
public partial class GANDALFNetwork<T> : TabularNeuralNetworkBase<T>
{
    private GANDALFOptions<T> _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    // Saved with the network, so training that continues later keeps the offset it learned.
    private bool _startedFromTargetMean;

    /// <summary>
    /// Gets the GANDALF-specific options.
    /// </summary>
    public new GANDALFOptions<T> Options => _options;

    /// <summary>
    /// Gets the number of stages.
    /// </summary>
    public int NumStages => EarlierStages()?.StageCount ?? _options.NumStages;

    /// <summary>
    /// Initializes a regression network for ten numeric columns and ten outputs.
    /// </summary>
    public GANDALFNetwork()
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
    /// <param name="options">The settings, or null for the authors' defaults.</param>
    /// <param name="optimizer">The optimizer, or null for the authors' Adam.</param>
    /// <param name="lossFunction">The loss, or null for the task's default.</param>
    public GANDALFNetwork(NeuralNetworkArchitecture<T> architecture,
        GANDALFOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ??= NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), options ??= new GANDALFOptions<T>())
    {
        options.Validate(architecture.CalculatedInputSize);
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction;
        InitializeLayers();
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    UseAdaptiveLearningRate = false,
                    UseAdaptiveBetas = false,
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultGANDALFLayers(Architecture, _options));
        }
    }

    // The default network used to be the same stages and one layer for the answer, without the feature encoder and the offset.
    // A file of that time keeps those layers, so it answers as it did and can be trained further.
    private GandalfGFLULayer<T>? EarlierStages()
        => Architecture.Layers is not { Count: > 0 } && Layers.Count == 2 && Layers[1] is DenseLayer<T> ? Layers[0] as GandalfGFLULayer<T> : null;

    /// <inheritdoc/>
    private protected override bool PreparesWholeBatch => true;

    /// <inheritdoc/>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        InitializeTargetMean(input, target);
    }

    /// <inheritdoc/>
    public override void TrainWithGradientAccumulation(Tensor<T> input, Tensor<T> target, int batchSize)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (target is null) throw new ArgumentNullException(nameof(target));

        // A split step bypasses Train and its starting hook. Use all rows before the first
        // chunk. Unbatched input and batches that fit go through the ordinary hook instead.
        if (input.Rank > 1 && target.Rank > 0 && input.Shape[0] == target.Shape[0] && input.Shape[0] > Math.Max(1, batchSize))
            InitializeTargetMean(input, target);
        base.TrainWithGradientAccumulation(input, target, batchSize);
    }

    private void InitializeTargetMean(Tensor<T> input, Tensor<T> target)
    {
        if (_startedFromTargetMean || !_options.StartFromTargetMean || Architecture.TaskType != NeuralNetworkTaskType.Regression)
            return;
        int outputs = Architecture.OutputSize;
        if (outputs <= 0 || target.Length == 0 || target.Length % outputs != 0
            || (input.Rank > 1 && target.Length / outputs != input.Shape[0])) return;

        var offset = Layers.OfType<OutputOffsetLayer<T>>().LastOrDefault();
        if (offset is null) return;
        offset.SetToMean(target);
        _startedFromTargetMean = true;
        InvalidateWeightCachesAfterSuccessfulWeightUpdate();
    }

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
    /// Gets how much the stages use each column: the feature masks summed over the stages. A categorical column counts as the
    /// average over its vector.
    /// </summary>
    /// <returns>One non-negative value per column, named <c>feature_0</c>, <c>feature_1</c> and so on in table order.</returns>
    /// <remarks>
    /// <para>Joseph and Raj 2022, section 3.3. The values depend on the trained weights only, not on data. A network whose
    /// file was saved before it had a feature encoder gives the average over the stages instead of the sum, as it did then.</para>
    /// <para>
    /// <b>For Beginners:</b> A column with a value near 0 is ignored in every stage. Compare the values with each other;
    /// they have no unit.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">The network has custom layers.</exception>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        if (EarlierStages() is { } earlier)
        {
            // Those files have one feature per column.
            var average = Engine.TensorDivideScalar(earlier.FeatureImportance(), NumOps.FromDouble(earlier.StageCount)).ToVector().ToArray();
            return Enumerable.Range(0, average.Length).ToDictionary(column => $"feature_{column}", column => average[column]);
        }

        if (Layers.Count < 2 || Layers[0] is not TabularFeatureEncoderLayer<T> encoder || Layers[1] is not GandalfGFLULayer<T> stages)
            throw new InvalidOperationException("The importance of columns can't be read from custom layers.");
        var usage = stages.FeatureImportance().Cast<double>().ToVector().ToArray();
        var columns = encoder.FeatureColumns
            .Select((column, feature) => (column, value: usage[feature]))
            .GroupBy(entry => entry.column, entry => entry.value)
            .OrderBy(group => group.Key)
            .ToArray();
        var means = columns.Select(group => group.Average()).ToArray();
        var importance = Tensor<double>.FromVector(new Vector<double>(means)).Cast<T>().ToVector().ToArray();
        return columns.Select((group, index) => (group.Key, Value: importance[index]))
            .ToDictionary(entry => $"feature_{entry.Key}", entry => entry.Value);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "Architecture", "GANDALF" },
                { "NumFeatures", Architecture.CalculatedInputSize },
                { "OutputDim", Architecture.OutputSize },
                { "NumStages", NumStages },
                { "CategoricalColumns", _options.CategoricalCardinalities?.Length ?? 0 },
                { "UseInputBatchNorm", _options.UseInputBatchNorm && EarlierStages() is null },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
