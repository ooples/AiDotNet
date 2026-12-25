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
/// FT-Transformer (Feature Tokenizer + Transformer): a transformer that treats every column of a table as a token.
/// </summary>
/// <remarks>
/// <para>
/// Reference: Gorishniy et al. 2021, "Revisiting Deep Learning Models for Tabular Data" (NeurIPS 2021). Layers, defaults,
/// initial weights and optimizer follow the authors' <c>rtdl_revisiting_models</c> package.
/// </para>
/// <para>
/// <b>For Beginners:</b> The network works in four steps:
/// <list type="number">
/// <item><description>Each column, number or category, becomes a vector (a token).</description></item>
/// <item><description>An extra token, [CLS], is added to collect what matters for the prediction.</description></item>
/// <item><description>Transformer blocks let the tokens look at each other.</description></item>
/// <item><description>A small head turns the [CLS] token into the prediction.</description></item>
/// </list>
/// The architecture's task decides the last step and the loss: probabilities for binary, multi-class and multi-label
/// classification, plain numbers for regression. Scale numeric columns to about mean 0 and deviation 1 first.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // A table with columns age, color (3 colors) and income, and two classes.
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: 3, outputSize: 2);
/// var options = new FTTransformerOptions&lt;float&gt;
/// {
///     CategoricalColumns = new[] { 1 },
///     CategoricalCardinalities = new[] { 3 }
/// };
/// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new FTTransformerNetwork&lt;float&gt;(architecture, options))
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
[ResearchPaper("Revisiting Deep Learning Models for Tabular Data",
    "https://arxiv.org/abs/2106.11959",
    Year = 2021,
    Authors = "Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A.")]
[PaperOptimizer(OptimizerKind.AdamW,
                LearningRate = 1e-4,
                Source = "Gorishniy et al. 2021, Sec. 4, and make_default_optimizer of the authors' "
                        + "rtdl_revisiting_models package: AdamW, rate 1e-4, weight decay 1e-5, none on the "
                        + "tokens, the biases and the norms of the blocks.")]
public partial class FTTransformerNetwork<T> : TabularNeuralNetworkBase<T>
{
    private FTTransformerOptions<T> _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    /// <summary>
    /// Gets the FT-Transformer-specific options.
    /// </summary>
    public new FTTransformerOptions<T> Options => _options;

    /// <summary>
    /// Gets the embedding dimension.
    /// </summary>
    public int EmbeddingDimension => _options.EmbeddingDimension;

    /// <summary>
    /// Gets the number of attention heads.
    /// </summary>
    public int NumHeads => _options.NumHeads;

    /// <summary>
    /// Gets the number of transformer layers.
    /// </summary>
    public int NumLayers => _options.NumLayers;

    /// <summary>
    /// Initializes a regression network for ten numeric columns and ten outputs.
    /// </summary>
    public FTTransformerNetwork()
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
    /// <param name="architecture">The number of columns and outputs, and the task, which picks the head and the loss.</param>
    /// <param name="options">The settings, or null for the authors' defaults.</param>
    /// <param name="optimizer">The optimizer, or null for the authors' AdamW.</param>
    /// <param name="lossFunction">The loss, or null for the task's default.</param>
    public FTTransformerNetwork(NeuralNetworkArchitecture<T> architecture,
        FTTransformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ??= NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), options ??= new FTTransformerOptions<T>())
    {
        options.Validate(architecture.CalculatedInputSize);
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction;
        InitializeLayers();
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    WeightDecay = _options.WeightDecay,
                    WeightDecayMask = DecayMask(),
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultFTTransformerLayers(Architecture, _options));
        }
    }

    private protected override bool AreOutdatedLayers(IReadOnlyList<string> layers)
        => layers.Count > 2 && layers[0] == typeof(FeatureTokenizerLayer<>).Name && layers[1] == typeof(PrependCLSTokenLayer<>).Name
            && layers[2] == typeof(TransformerEncoderLayer<>).Name;

    // One entry per weight, in the order the optimizer steps them, as the authors' make_parameter_groups: 0 for the
    // tokens, the biases and the norms of the blocks, 1 for the matrices and for the scale of the head's norm, which the
    // authors leave in the decayed group. Custom layers have no known roles, so every weight of theirs decays.
    private Vector<T>? DecayMask()
    {
        if (Layers.Count == 0 || Layers[0] is not TabularTokenizerLayer<T>) return null;
        foreach (var layer in Layers.OfType<LayerBase<T>>()) layer.MaterializeParameters();
        var tokens = new HashSet<Tensor<T>>(ParametersOf(new[] { Layers[0] }));
        var headScale = ParametersOf(Layers.Where(layer => layer is LayerNormalizationLayer<T>)).FirstOrDefault();
        T decayed = NumOps.One, exempt = NumOps.Zero;
        return new Vector<T>(ParametersOf(Layers).SelectMany(p =>
            Enumerable.Repeat((p.Rank > 1 && !tokens.Contains(p)) || ReferenceEquals(p, headScale) ? decayed : exempt, p.Length)));

        static IReadOnlyList<Tensor<T>> ParametersOf(IEnumerable<ILayer<T>> layers)
            => Training.TapeTrainingStep<T>.CollectParameters(layers, -1);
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
    /// Not available without data: the importance of a column comes from the attention it gets on given rows.
    /// </summary>
    /// <exception cref="NotSupportedException">Always; use <see cref="GetAttentionFeatureImportance"/>.</exception>
    public override Dictionary<string, T> GetFeatureImportance()
        => throw new NotSupportedException(
            "FT-Transformer measures the importance of columns on data. Call GetAttentionFeatureImportance(rows) instead.");

    /// <summary>
    /// Gets how much the [CLS] token attends to each column, averaged over the rows, blocks and heads.
    /// </summary>
    /// <param name="rows">The rows to average over, <c>[rows, columns]</c>.</param>
    /// <returns>One non-negative value per column, in table order. With the share of [CLS] itself they sum to 1.</returns>
    /// <remarks>
    /// <para>Gorishniy et al. 2021, section 5.3 ("Obtaining feature importances from attention maps").</para>
    /// <para>
    /// <b>For Beginners:</b> The [CLS] token collects the information for the prediction. A column it looks at more counts as
    /// more important.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// The network has custom layers, or its attention is compressed and no longer belongs to single columns.
    /// </exception>
    public Vector<T> GetAttentionFeatureImportance(Tensor<T> rows)
    {
        if (rows is null) throw new ArgumentNullException(nameof(rows));
        // Replaying only the tokenizer and attention blocks is valid for the default stack. A custom
        // stack can start with the same tokenizer but transform its output before the first block.
        if (Architecture.Layers is { Count: > 0 } || Layers.Count < 2 || Layers[0] is not TabularTokenizerLayer<T> tokenizer
            || Layers[1] is not TabularTransformerBlockLayer<T>)
            throw new InvalidOperationException("The attention of custom layers can't be read as column importance.");
        var blocks = Layers.OfType<TabularTransformerBlockLayer<T>>().ToList();
        if (blocks.Any(block => !block.AttendsToSingleTokens))
            throw new InvalidOperationException("With KeyValueCompressionRatio set, attention no longer belongs to single columns.");

        bool training = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGrad = new NoGradScope<T>();
            var x = tokenizer.Forward(rows);
            int tokens = x.Shape[1];
            Tensor<T>? total = null;
            foreach (var block in blocks)
            {
                x = block.ForwardWithAttention(x, out var attention);
                var fromClassToken = Engine.TensorSlice(attention, new[] { 0, 0, 1 }, new[] { attention.Shape[0], 1, tokens - 1 });
                var mean = Engine.ReduceMean(fromClassToken, new[] { 0, 1 }, keepDims: false);
                total = total is null ? mean : Engine.TensorAdd(total, mean);
            }

            var byToken = Engine.TensorDivideScalar(total ?? new Tensor<T>(new[] { tokens - 1 }), NumOps.FromDouble(blocks.Count));
            // Tokens list the numeric columns first; bring them back into table order.
            var order = tokenizer.TokenColumns;
            var position = Enumerable.Range(0, order.Length).OrderBy(token => order[token]).ToArray();
            return Engine.TensorIndexSelect(byToken, new Tensor<int>(new[] { position.Length }, new Vector<int>(position)), 0).ToVector();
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
                { "Architecture", "FT-Transformer" },
                { "NumFeatures", Architecture.CalculatedInputSize },
                { "OutputDim", Architecture.OutputSize },
                { "EmbeddingDimension", _options.EmbeddingDimension },
                { "NumHeads", _options.NumHeads },
                { "NumLayers", _options.NumLayers },
                { "CategoricalColumns", _options.CategoricalCardinalities?.Length ?? 0 },
                { "FeedForwardDimension", _options.FeedForwardDimension },
                { "FeedForwardActivation", _options.FeedForwardActivation.ToString() },
                { "UsePreLayerNorm", _options.UsePreLayerNorm },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }
}
