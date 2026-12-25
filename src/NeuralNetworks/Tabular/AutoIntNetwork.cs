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
/// AutoInt: a network for tables that finds by attention which combinations of columns matter.
/// </summary>
/// <remarks>
/// <para>
/// Reference: Song et al. 2019, "AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks" (CIKM
/// 2019). Layers and initial weights follow the authors' code, the defaults section 5.1.4 of the paper.
/// </para>
/// <para>
/// <b>For Beginners:</b> Many results depend on combinations, such as "young and interested in games". AutoInt turns every
/// column, number or category, into a vector and lets the columns look at each other in several layers, so you don't have to
/// build such combinations by hand. <see cref="GetAttentionMaps"/> shows which columns it combined.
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
/// var options = new AutoIntOptions&lt;float&gt;
/// {
///     CategoricalColumns = new[] { 1 },
///     CategoricalCardinalities = new[] { 3 }
/// };
/// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new AutoIntNetwork&lt;float&gt;(architecture, options))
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
[ResearchPaper("AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks",
    "https://arxiv.org/abs/1810.11921",
    Year = 2019,
    Authors = "Song, W., Shi, C., Xiao, Z., Duan, Z., Xu, Y., Zhang, M., & Tang, J.")]
[PaperOptimizer(OptimizerKind.Adam,
                LearningRate = 1e-3,
                Source = "Song et al. 2019, Sec. 5.1.4: Adam for all deep models. The rate 1e-3 is the default of the "
                        + "authors' train.py.")]
public partial class AutoIntNetwork<T> : TabularNeuralNetworkBase<T>
{
    private AutoIntOptions<T> _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    /// <summary>
    /// Gets the AutoInt-specific options.
    /// </summary>
    public new AutoIntOptions<T> Options => _options;

    /// <summary>
    /// Gets the embedding dimension.
    /// </summary>
    public int EmbeddingDimension => _options.EmbeddingDimension;

    /// <summary>
    /// Gets the number of attention heads.
    /// </summary>
    public int NumHeads => _options.NumHeads;

    /// <summary>
    /// Gets the number of interacting layers.
    /// </summary>
    public int NumLayers => _options.NumLayers;

    /// <summary>
    /// Initializes a regression network for ten numeric columns and ten outputs.
    /// </summary>
    public AutoIntNetwork()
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
    /// <param name="optimizer">The optimizer, or null for the authors' Adam.</param>
    /// <param name="lossFunction">The loss, or null for the task's default.</param>
    public AutoIntNetwork(NeuralNetworkArchitecture<T> architecture,
        AutoIntOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ??= NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), options ??= new AutoIntOptions<T>())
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultAutoIntLayers(Architecture, _options));
        }
    }

    private protected override bool AreOutdatedLayers(IReadOnlyList<string> layers)
        => layers.Count > 1 && layers[0] == typeof(FeatureTokenizerLayer<>).Name && layers[1] == typeof(TransformerEncoderLayer<>).Name;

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
    /// Not available: AutoInt measures how columns combine, not how much one column matters.
    /// </summary>
    /// <exception cref="NotSupportedException">Always; use <see cref="GetAttentionMaps"/>.</exception>
    public override Dictionary<string, T> GetFeatureImportance()
        => throw new NotSupportedException(
            "AutoInt has no importance per column. Call GetAttentionMaps(rows) to see which columns it combines.");

    /// <summary>
    /// Gets how much the columns attend to each other in each interacting layer, averaged over the rows and heads.
    /// </summary>
    /// <param name="rows">The rows to average over, <c>[rows, columns]</c>.</param>
    /// <returns>
    /// One <c>[columns, columns]</c> map per interacting layer, in table order. Row <c>i</c> says how much column <c>i</c>
    /// takes from every column and sums to 1.
    /// </returns>
    /// <remarks>
    /// <para>Song et al. 2019, section 5.4, which reads combinations of columns from the attention weights.</para>
    /// <para>
    /// <b>For Beginners:</b> A high value at row "age", column "product" means that the network combined the two. Pass a
    /// single row to see what mattered for that prediction.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">The network has custom layers.</exception>
    public Tensor<T>[] GetAttentionMaps(Tensor<T> rows)
    {
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        if (Layers.Count == 0 || Layers[0] is not AutoIntLayer<T> model)
            throw new InvalidOperationException("The attention of custom layers can't be read.");
        bool training = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGrad = new NoGradScope<T>();
            return model.AttentionMaps(rows);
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
                { "Architecture", "AutoInt" },
                { "NumFeatures", Architecture.CalculatedInputSize },
                { "OutputDim", Architecture.OutputSize },
                { "EmbeddingDimension", _options.EmbeddingDimension },
                { "NumHeads", _options.NumHeads },
                { "NumLayers", _options.NumLayers },
                { "AttentionDimension", _options.AttentionDimension },
                { "CategoricalColumns", _options.CategoricalCardinalities?.Length ?? 0 },
                { "UseResidual", _options.UseResidual },
                { "UseFirstOrderTerm", _options.UseFirstOrderTerm },
                { "DeepHiddenDimensions", _options.DeepHiddenDimensions?.ToArray() ?? Array.Empty<int>() },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
