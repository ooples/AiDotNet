using AiDotNet.Optimizers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// TabM (Parameter-Efficient Ensemble) neural network for tabular data.
/// </summary>
/// <remarks>
/// <para>
/// TabM uses BatchEnsemble-style parameter sharing to create multiple ensemble members
/// with minimal parameter overhead. Each member shares base weights but has its own
/// small rank vectors that modulate the shared weights.
/// This implementation follows the standard neural network architecture pattern with:
/// - Proper inheritance from NeuralNetworkBase
/// - Layer-based architecture using ILayer components
/// - Engine-based tensor operations for CPU/GPU acceleration
/// - Full autodiff and JIT compilation support
/// </para>
/// <para>
/// <b>For Beginners:</b> TabM gets ensemble benefits efficiently:
///
/// Architecture:
/// 1. **Shared Base Weights**: Core network weights shared by all ensemble members
/// 2. **Rank Vectors**: Small per-member vectors that customize each member
/// 3. **Weight Modulation**: Rank vectors scale the shared weights
/// 4. **Ensemble Aggregation**: Average or concatenate member predictions
///
/// Key insight: Traditional ensembles need N times the parameters for N models.
/// TabM only adds about 1-5% extra parameters per member while getting similar
/// benefits. This is like having multiple experts share most of their knowledge
/// but each having their own "style" or perspective.
/// </para>
/// <para>
/// Reference: "TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling" (2024)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
/// var options = new TabMOptions&lt;double&gt; { NumFeatures = 20};
/// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 20 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new TabMNetwork&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var output = result.Predict(input);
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
[PaperOptimizer(OptimizerKind.AdamW,
                LearningRate = 2e-3,
                WeightDecay = 3e-4,
                Source = "Gorishniy et al. 2024, Sec. 4: the AdamW optimizer. The paper tunes the rate and the decay for each "
                        + "dataset; the values are those of the authors' example (yandex-research/tabm, example.ipynb).")]
public partial class TabMNetwork<T> : TabularNeuralNetworkBase<T>
{
    private readonly TabMOptions<T> _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private ILossFunction<T> _lossFunction;

    // The rate of the default optimizer. Saved, because files from before the authors' rate was the default were trained
    // with 0.001 and are trained further with it.
    private double _defaultLearningRate = 2e-3;

    [Scratch]
    private readonly bool _buildsOptimizer;

    [Scratch]
    private (double Rate, double Decay) _builtWith;

    /// <summary>
    /// Gets the TabM-specific options.
    /// </summary>
    public new TabMOptions<T> Options => _options;

    /// <summary>
    /// Gets the number of ensemble members.
    /// </summary>
    public int NumEnsembleMembers => _options.NumEnsembleMembers;

    /// <summary>
    /// Initializes a new TabM network with default configuration.
    /// </summary>
    public TabMNetwork()
        : this(new NeuralNetworkArchitecture<T>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 1))
    {
    }

    /// <summary>
    /// Initializes a new TabM network with the specified architecture.
    /// </summary>
    public TabMNetwork(NeuralNetworkArchitecture<T> architecture,
        TabMOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType), (options ??= new TabMOptions<T>()).MaxGradNorm)
    {
        _options = options;
        base.Options = _options;
        _lossFunction = lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType);
        _buildsOptimizer = optimizer is null;
        _optimizer = optimizer ?? DefaultOptimizer();

        InitializeLayers();
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> DefaultOptimizer()
    {
        _builtWith = (_defaultLearningRate, _options.WeightDecay);
        return PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
                learningRateOverride: _defaultLearningRate, weightDecayOverride: _options.WeightDecay)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
                new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _defaultLearningRate,
                    WeightDecay = _options.WeightDecay,
                });
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("TabMNetwork._defaultLearningRate", () => _defaultLearningRate = 1e-3);
    }

    /// <inheritdoc/>
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        if (!_buildsOptimizer || _builtWith == (_defaultLearningRate, _options.WeightDecay)) return;
        _optimizer = DefaultOptimizer();
        ReplaceDefaultedOptimizer(_optimizer);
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

    // The ensemble whose members answer and learn on their own. Null for custom layers, and for files saved when the
    // members shared one output layer: those were trained on the averaged answer and keep answering that way.
    private TabMEnsembleLayer<T>? SeparateMembers()
        => Layers.Count > 0 && Layers[0] is TabMEnsembleLayer<T> { HasEarlierLayout: false } ensemble ? ensemble : null;

    // Every member's answer after the output activation: probabilities are averaged, not scores.
    private Tensor<T> MemberAnswers(TabMEnsembleLayer<T> ensemble, Tensor<T> input)
    {
        var answers = ensemble.ForwardMembers(input);
        for (int i = 1; i < Layers.Count; i++) answers = Layers[i].Forward(answers);
        return answers;
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
        => SeparateMembers() is { } ensemble ? ensemble.AverageMembers(MemberAnswers(ensemble, input)) : base.ForwardForTraining(input);

    /// <inheritdoc/>
    /// <remarks>
    /// Each member is trained on its own loss and the losses are averaged (Gorishniy et al. 2024). The loss of the averaged
    /// answer would let the members make up for each other's errors, which overfits more.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (SeparateMembers() is not { } ensemble || DefaultLossFunction is not LossFunctionBase<T> loss) return null;

        int batch = input.Rank == 1 ? 1 : input.Shape[0];
        return
        [
            new Training.TrainingObjective<T>([input, ensemble.RepeatForMembers(target, batch)], data =>
            {
                var answers = MemberAnswers(ensemble, data[0]);
                return loss.ComputeTapeLoss(answers, AlignTargetToOutputShape(answers, data[1]));
            })
        ];
    }

    private protected override bool AccumulatesDeclaredObjective => SeparateMembers() is not null;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {

        return Accelerate(input, () =>
        {
            if (SeparateMembers() is { } ensemble) return ensemble.AverageMembers(MemberAnswers(ensemble, input));

            Tensor<T> currentOutput = input;
            foreach (var layer in Layers)
            {
                currentOutput = layer.Forward(currentOutput);
            }

            return currentOutput;
        });
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc/>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var importance = new Dictionary<string, T>();
        int numFeatures = Architecture.CalculatedInputSize;

        var uniformValue = NumOps.FromDouble(1.0 / numFeatures);
        for (int f = 0; f < numFeatures; f++)
        {
            importance[$"feature_{f}"] = uniformValue;
        }

        return importance;
    }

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
                { "HiddenDimensions", _options.HiddenDimensions },
                { "UseFeatureEmbeddings", _options.UseFeatureEmbeddings },
                { "LayerCount", Layers.Count },
                { "LayerTypes", Layers.Select(l => l.GetType().Name).ToArray() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>

}
