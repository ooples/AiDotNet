using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;

namespace AiDotNet.Finance.Risk;

/// <summary>
/// TabTransformer model for tabular data, using transformers for categorical features.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> TabTransformer applies the power of Transformers (like BERT/GPT) specifically
/// to the categorical parts of your data (e.g., "Sector", "Country", "Rating"). It learns deep
/// contextual embeddings for these categories before combining them with numerical data.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Define architecture for categorical-rich tabular risk data (10 features, single output)
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 10, outputSize: 1);
///
/// // Training mode: transformer contextualizes categorical embeddings before MLP
/// var model = new TabTransformer&lt;double&gt;(architecture);
///
/// // Parameterless constructor with default architecture
/// var defaultModel = new TabTransformer&lt;double&gt;();
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Tabular)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.TabularModel)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TabTransformer: Tabular Data Modeling Using Contextual Embeddings", "https://arxiv.org/abs/2012.06678", Year = 2021, Authors = "Xin Huang, Ashish Khetan, Milan Cvitkovic, Zohar Karnin")]
[TaskVariantOf(typeof(AiDotNet.NeuralNetworks.Tabular.TabTransformerNetwork<>), "financial risk scoring")]
public partial class TabTransformer<T> : RiskModelBase<T>
{
    #region Shared Fields

    private readonly TabTransformerOptions<T> _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;

    #endregion

    /// <summary>
    /// Initializes a new instance of the TabTransformer model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when training TabTransformer from scratch.
    /// It sets up the transformer layers that specialize in understanding categorical features.
    /// </para>
    /// <para>
    /// If you already defined custom layers in <paramref name="architecture"/>,
    /// those layers will be used instead of the default TabTransformer layers.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public TabTransformer()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            // The default options' 50 features (#2147).
            inputSize: 50,
            outputSize: 1))
    {
    }

    /// <summary>
    /// Builds the default optimizer from the model's own configured settings.
    /// </summary>
    /// <remarks>
    /// AdamW, not Adam, and constructed from <paramref name="options"/> rather than default-built.
    /// <c>TabTransformerOptions.LearningRate</c> and <c>WeightDecay</c> previously existed as public,
    /// documented, copy-constructed settings that NOTHING read: the default optimizer was
    /// <c>new AdamOptimizer(this)</c>, which takes Adam's own 0.01 learning rate and has no weight
    /// decay at all. A user setting either one saw no change and got no error. AdamW is the type that
    /// can carry the decay, and it is what the transformer literature uses -- decoupled decay rather
    /// than Adam's L2-into-the-gradient.
    ///
    /// A caller-supplied optimizer still wins; this only fills the default.
    /// </remarks>
    // Cross-entropy for classes and squared error for numbers, as TabTransformerNetwork trains.
    private static ILossFunction<T> ResolveLoss(
        NeuralNetworkArchitecture<T> architecture, TabTransformerOptions<T>? options, ILossFunction<T>? lossFunction)
        => lossFunction ?? options?.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);

    private AdamWOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer(TabTransformerOptions<T> options)
        => new(this, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = options.LearningRate,
            WeightDecay = options.WeightDecay
        });

    public TabTransformer(
        NeuralNetworkArchitecture<T> architecture,
        TabTransformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            (options ?? DefaultOptionsFor<TabTransformerOptions<T>>(architecture)).NumFeatures,
            options?.ConfidenceLevel ?? 0.95,
            options?.TimeHorizon ?? 1,
            ResolveLoss(architecture, options, lossFunction))
    {
        _options = options ?? DefaultOptionsFor<TabTransformerOptions<T>>(architecture);
        Options = _options;
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        _lossFunction = ResolveLoss(architecture, _options, lossFunction);
        _optimizer = optimizer ?? CreateDefaultOptimizer(_options);
        // Wire it into the base slot, or the field is assigned and never read: Train routes through
        // FinancialModelBase -> TrainWithTape(.., TrainingOptimizer), which defaults to null and lets
        // the framework default optimizer win. Without this the LearningRate and WeightDecay now
        // flowing into CreateDefaultOptimizer would reach an optimizer that never runs -- the same
        // dead dependency YingLong had, fixed the same way.
        //
        // base., not this.: SetBaseTrainOptimizer is internal VIRTUAL (Transformer overrides it) and
        // this class is not sealed, so an unqualified call would dispatch into a subclass override
        // before that subclass's constructor has run -- handing it a half-built object. Qualifying
        // with base. makes the dispatch non-virtual, which is what a constructor needs and what this
        // line always meant. Behavior is identical for every existing caller, none of which override it.
        base.SetBaseTrainOptimizer(_optimizer);

        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance from ONNX.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to load a pretrained TabTransformer
    /// from an ONNX file. This is best for inference (predictions) rather than training.
    /// </para>
    /// </remarks>
    public TabTransformer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TabTransformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            onnxModelPath,
            (options ?? DefaultOptionsFor<TabTransformerOptions<T>>(architecture)).NumFeatures,
            options?.ConfidenceLevel ?? 0.95,
            options?.TimeHorizon ?? 1)
    {
        _options = options ?? DefaultOptionsFor<TabTransformerOptions<T>>(architecture);
        Options = _options;
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
        _lossFunction = ResolveLoss(architecture, _options, lossFunction);
        _optimizer = optimizer ?? CreateDefaultOptimizer(_options);
        // Wire it into the base slot, or the field is assigned and never read: Train routes through
        // FinancialModelBase -> TrainWithTape(.., TrainingOptimizer), which defaults to null and lets
        // the framework default optimizer win. Without this the LearningRate and WeightDecay now
        // flowing into CreateDefaultOptimizer would reach an optimizer that never runs -- the same
        // dead dependency YingLong had, fixed the same way.
        //
        // base., not this.: SetBaseTrainOptimizer is internal VIRTUAL (Transformer overrides it) and
        // this class is not sealed, so an unqualified call would dispatch into a subclass override
        // before that subclass's constructor has run -- handing it a half-built object. Qualifying
        // with base. makes the dispatch non-virtual, which is what a constructor needs and what this
        // line always meant. Behavior is identical for every existing caller, none of which override it.
        base.SetBaseTrainOptimizer(_optimizer);

        InitializeLayers();
    }

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for TabTransformer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> TabTransformer uses attention to learn how categories
    /// relate to each other (like sector and country). This method builds that
    /// attention pipeline using default layers unless you provided custom ones.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else if (UseNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultTabTransformerLayers(
                Architecture,
                _options.NumFeatures,
                _options.HiddenDimension,
                _options.NumHeads,
                _options.NumLayers,
                numClasses: Architecture.OutputSize > 0 ? Architecture.OutputSize : 1,
                dropoutRate: _options.DropoutRate,
                feedForwardDimension: _options.FeedForwardDimension));
        }
    }

    #endregion

    /// <summary>
    /// Not available: this network predicts the mean of its target, which is not a risk measure.
    /// </summary>
    /// <param name="input">Unused.</param>
    /// <returns>Nothing; the method always throws.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> A risk measure answers "how bad can it get?"; an average prediction doesn't. Use
    /// <see cref="NeuralVaR{T}"/>, which is trained to predict the loss that is exceeded only rarely.
    /// </remarks>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override T CalculateRisk(Tensor<T> input) => throw NoRiskMeasure();

    /// <summary>
    /// Not available, because <see cref="CalculateRisk"/> isn't.
    /// </summary>
    /// <param name="action">Unused.</param>
    /// <param name="riskBudget">Unused.</param>
    /// <returns>Nothing; the method always throws.</returns>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override Tensor<T> AdjustForRisk(Tensor<T> action, T riskBudget) => throw NoRiskMeasure();

    private static NotSupportedException NoRiskMeasure() => new(
        "TabTransformer predicts an expected value by default, which is not a risk measure. "
        + "Use NeuralVaR or NeuralCVaR for a value at risk or an expected shortfall.");

    #region NeuralNetworkBase Overrides

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.

    #endregion
}
