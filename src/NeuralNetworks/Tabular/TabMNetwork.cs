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
/// TabM: an ensemble of small networks for tables that share most of their weights, so that many cost little more than one.
/// </summary>
/// <remarks>
/// <para>
/// Reference: Gorishniy, Kotelnikov and Babenko 2024, "TabM: Advancing Tabular Deep Learning With Parameter-Efficient
/// Ensembling". The network, its start and the default optimizer are those of the authors' <c>tabm</c> package.
/// </para>
/// <para>
/// In training, every member learns from its own error: the loss is the average of the members' losses, not the loss of their
/// average. A prediction is the average of the members' answers; for classification, of their probabilities.
/// </para>
/// <para>
/// <b>For Beginners:</b> Asking several experts and averaging their answers is usually better than asking one. TabM trains 32
/// networks at the same time that way. Give the columns a similar scale first; the authors turn every numeric column into a
/// normal distribution (<c>QuantileTransformer</c>), and scale a regression target to mean 0 and deviation 1.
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
/// var network = new TabMNetwork&lt;float&gt;(architecture, new TabMOptions&lt;float&gt;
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
[ResearchPaper("TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling",
    "https://arxiv.org/abs/2410.24210",
    Year = 2024,
    Authors = "Yury Gorishniy, Akim Kotelnikov, Artem Babenko")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-3, WeightDecay = 3e-4, ReferenceBatchSize = 256,
                Source = "The authors' tabm package, README (default optimizer: AdamW, rate 0.002, weight decay 0.0003) and "
                        + "example.ipynb (batches of 256, gradients clipped to norm 1).")]
public partial class TabMNetwork<T> : TabularNeuralNetworkBase<T>
{
    private TabMOptions<T> _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    /// <summary>
    /// Gets the TabM-specific options.
    /// </summary>
    public new TabMOptions<T> Options => _options;

    /// <summary>
    /// Gets the number of ensemble members.
    /// </summary>
    public int NumEnsembleMembers => _options.NumEnsembleMembers;

    /// <summary>
    /// Initializes a regression network for ten numeric columns and ten outputs.
    /// </summary>
    public TabMNetwork()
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
    /// <param name="optimizer">The optimizer, or null for the authors' AdamW.</param>
    /// <param name="lossFunction">The loss, or null for the task's default.</param>
    public TabMNetwork(NeuralNetworkArchitecture<T> architecture,
        TabMOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ??= NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), options ??= new TabMOptions<T>())
    {
        options.Validate(architecture.CalculatedInputSize);
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction;
        InitializeLayers();
        // AiModelBuilder clips by the optimizer's settings, a direct Train by the network's.
        bool clips = _options.MaxGradNorm > 0;
        var settings = new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            WeightDecay = _options.WeightDecay,
            UseAdaptiveLearningRate = false,
            UseAdaptiveBetas = false,
            EnableGradientClipping = clips,
        };
        if (clips) settings.MaxGradientNorm = _options.MaxGradNorm;
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this, new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, settings));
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultTabMLayers(Architecture, _options));
        }
    }

    /// <inheritdoc/>
    private protected override void CheckSavedLayer(string layerType)
    {
        // The only layer of the earlier version, whose members were averaged before the loss.
        if (layerType.StartsWith("TabMEnsembleLayer", StringComparison.Ordinal)) throw OutdatedFile();
    }

    private TabMBackboneLayer<T>? Ensemble => Layers.OfType<TabMBackboneLayer<T>>().FirstOrDefault();

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Accelerate(input, () =>
        {
            Tensor<T> output = input;
            foreach (var layer in Layers)
            {
                output = layer.Forward(output);
            }

            // One row per input row and member: average the members.
            return Ensemble is not { } ensemble
                ? output
                : Engine.ReduceMean(
                    Engine.Reshape(output, new[] { output.Shape[0] / ensemble.MemberCount, ensemble.MemberCount, output.Shape[1] }),
                    new[] { 1 }, keepDims: false);
        });
    }

    /// <inheritdoc/>
    private protected override bool AdaptsTrainingTarget => true;

    /// <inheritdoc/>
    /// <remarks>
    /// Repeats the target of each row for every member. The average loss over all of them is then the average of the members'
    /// own losses.
    /// </remarks>
    private protected override Tensor<T> AdaptTrainingTarget(Tensor<T> output, Tensor<T> target)
    {
        if (Ensemble is not { MemberCount: > 1 } ensemble || output.Shape[0] % ensemble.MemberCount != 0) return target;
        int rows = output.Shape[0] / ensemble.MemberCount, members = ensemble.MemberCount;
        // A single row can come without its row axis.
        int[] row;
        if (target.Shape[0] == rows) row = target._shape.Skip(1).ToArray();
        else if (rows == 1 && target.Length * members == output.Length) row = target._shape;
        else return target;
        var single = Engine.Reshape(target, new[] { rows, 1 }.Concat(row).ToArray());
        var repeated = Engine.TensorTile(single, new[] { 1, members }.Concat(row.Select(_ => 1)).ToArray());
        return Engine.Reshape(repeated, new[] { rows * members }.Concat(row).ToArray());
    }

    /// <summary>
    /// Takes the bins of <see cref="TabMNumberEmbedding.PiecewiseLinear"/> from these rows.
    /// </summary>
    /// <param name="rows">The training table, <c>[rows, columns]</c>, with more rows than <see cref="TabMOptions{T}.NumBins"/>.</param>
    /// <remarks>
    /// Training does this by itself: through <c>AiModelBuilder</c> with the whole training table, otherwise with the first batch.
    /// Calling it on a trained network changes what its weights mean.
    /// </remarks>
    /// <exception cref="InvalidOperationException">The network has no such bins.</exception>
    public void InitializeFrom(Tensor<T> rows)
    {
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        if (rows.Rank != 2) throw new ArgumentException("The bins need a table of [rows, columns].", nameof(rows));
        if (Ensemble is not { } ensemble || _options.NumberEmbedding != TabMNumberEmbedding.PiecewiseLinear)
            throw new InvalidOperationException("Only NumberEmbedding = PiecewiseLinear takes anything from the table.");
        using var noGradient = new NoGradScope<T>();
        ensemble.InitializeFrom(rows);
        InvalidateWeightCachesAfterSuccessfulWeightUpdate();
    }

    /// <inheritdoc/>
    private protected override bool PreparesWholeBatch => true;

    /// <inheritdoc/>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        base.OnTrainingStepStarting(input, target);
        if (Ensemble is not { NeedsData: true }) return;
        InitializeFrom(TrainingSetInput is Tensor<T> { Rank: 2 } table ? table
            : input.Rank == 1 ? Engine.Reshape(input, new[] { 1, input.Shape[0] }) : input);
    }

    /// <summary>
    /// Not available: the weights of TabM don't say how much a column matters.
    /// </summary>
    /// <exception cref="NotSupportedException">Always. Measure it on data instead.</exception>
    public override Dictionary<string, T> GetFeatureImportance()
        => throw new NotSupportedException(
            "TabM has no feature importance of its own. Shuffle one column of a test table and compare the error with the original "
            + "table: the more it grows, the more the column matters.");

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "Architecture", "TabM" },
                { "NumFeatures", Architecture.CalculatedInputSize },
                { "OutputDim", Architecture.OutputSize },
                { "NumEnsembleMembers", _options.NumEnsembleMembers },
                { "NetworkArchitecture", _options.NetworkArchitecture.ToString() },
                { "NumLayers", _options.ResolvedNumLayers },
                { "HiddenDimension", _options.HiddenDimension },
                { "NumberEmbedding", _options.NumberEmbedding.ToString() },
                { "CategoricalColumns", _options.CategoricalCardinalities?.Length ?? 0 },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
