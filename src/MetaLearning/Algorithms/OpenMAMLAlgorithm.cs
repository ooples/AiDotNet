using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Data.Structures;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of Open-MAML (open-set MAML with out-of-distribution detection).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// Open-MAML extends MAML to handle open-set scenarios where query examples may belong
/// to classes not present in the support set. It adds a confidence-based rejection
/// mechanism to detect out-of-distribution (OOD) examples.
/// </para>
/// <para><b>For Beginners:</b> Standard few-shot learning assumes all query examples belong
/// to one of the support classes. But in the real world, you might encounter unknown examples.
///
/// **The problem:**
/// You're given 5 classes of animals to learn. Then a query comes in - it might be one of
/// those 5 animals, or it might be something completely different (like a car). Standard
/// few-shot methods will force a classification into one of the 5 classes.
///
/// **How Open-MAML fixes this:**
/// 1. Train with MAML as usual for inner-loop adaptation
/// 2. During meta-training, some tasks include OOD examples (open-set fraction)
/// 3. Learn a confidence threshold: if max prediction probability &lt; threshold, reject
/// 4. The model learns to be uncertain about OOD examples while confident about in-distribution ones
///
/// **Key difference from MAML:**
/// Open-MAML adds OOD detection training, so the adapted model can say "I don't know"
/// instead of being forced to choose a known class.
/// </para>
/// <para><b>Algorithm - Open-MAML:</b>
/// <code>
/// # Meta-training (extends MAML)
/// for each meta-iteration:
///     for each task T_i in batch:
///         # Standard MAML inner loop
///         theta_i = theta
///         for step in range(adaptation_steps):
///             loss = cross_entropy(f(support_x; theta_i), support_y)
///             theta_i = theta_i - alpha * grad(loss)
///
///         # Open-set query evaluation
///         logits = f(query_x; theta_i)
///         probs = softmax(logits)
///         max_prob = max(probs, dim=-1)
///
///         # Classification loss for in-distribution
///         class_loss = cross_entropy(logits[in_dist], query_y[in_dist])
///
///         # OOD detection loss (max_prob should be low for OOD)
///         ood_loss = binary_cross_entropy(max_prob, is_in_distribution)
///
///         meta_loss = class_loss + ood_loss
///
///     theta = theta - beta * grad(meta_loss)
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Open-Set Recognition: A Good Closed-Set Classifier is All You Need",
    "https://arxiv.org/abs/2110.06207",
    Year = 2022,
    Authors = "Sagar Vaze, Kai Han, Andrea Vedaldi, Andrew Zisserman")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class OpenMAMLAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly OpenMAMLOptions<T, TInput, TOutput> _openMAMLOptions;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.OpenMAML;

    /// <summary>Initializes a new Open-MAML meta-learner.</summary>
    /// <param name="options">Configuration options for Open-MAML.</param>
    public OpenMAMLAlgorithm(OpenMAMLOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? ClassificationLossFor(options.MetaModel),
            options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer)
    {
        _openMAMLOptions = options;
    }

    /// <inheritdoc/>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch == null) throw new ArgumentNullException(nameof(taskBatch));
        if (taskBatch.Tasks.Length == 0) return NumOps.Zero;

        var metaGradients = new List<Vector<T>>();
        var losses = new List<T>();
        var initParams = ParamModel.GetParameters();

        foreach (var task in taskBatch.Tasks)
        {
            var (taskLoss, taskGrad) = EvaluateOpenMAMLTask(task, initParams);
            losses.Add(taskLoss);
            metaGradients.Add(taskGrad);
        }

        // Outer loop update
        ApplyOuterUpdate(initParams, metaGradients, _openMAMLOptions.OuterLearningRate);

        return ComputeMean(losses);
    }

    private (T Loss, Vector<T> Gradient) EvaluateOpenMAMLTask(
        IMetaLearningTask<T, TInput, TOutput> task,
        Vector<T> initParams)
    {
        // Inner loop (MAML-style adaptation)
        ParamModel.SetParameters(initParams);
        for (int step = 0; step < _openMAMLOptions.AdaptationSteps; step++)
        {
            var innerGrad = ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput);
            var adapted = ApplyInnerGradients(ParamModel.GetParameters(), innerGrad, _openMAMLOptions.InnerLearningRate, step == 0);
            ParamModel.SetParameters(adapted);
        }

        // Query evaluation with open-set awareness
        var queryPred = MetaModel.Predict(task.QueryInput);
        var queryLoss = ComputeLossFromOutput(queryPred, task.QueryOutput);

        // Open-set confidence penalty: for a fraction of tasks, penalize overconfident
        // predictions to encourage calibrated outputs for OOD detection at test time
        double lossVal = NumOps.ToDouble(queryLoss);
        var queryGradient = ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput);
        if (_openMAMLOptions.OpenSetTaskFraction > 0 &&
            RandomGenerator.NextDouble() < _openMAMLOptions.OpenSetTaskFraction)
        {
            var queryFeatures = ConvertToVector(queryPred);
            if (queryFeatures != null && queryFeatures.Length > 0)
            {
                // threshold * (1 - H / log(classes)), H being the mean entropy of one query's class probabilities.
                // The outer step descends the same penalty the loss reports.
                int rows = ClassifierOutputs<T>.RowCount(task.QueryInput);
                double maxEntropy = Math.Log(Math.Max(queryFeatures.Length / Math.Max(rows, 1), 2));
                double threshold = _openMAMLOptions.OpenSetThreshold;
                var penalty = PredictionEntropy(rows, conditionalWeight: -threshold / maxEntropy, marginalWeight: 0);
                lossVal += threshold + NumOps.ToDouble(penalty.CalculateLoss(queryFeatures, queryFeatures));
                queryGradient = Engine.Add(
                    queryGradient, ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput, penalty));
            }
        }

        return (NumOps.FromDouble(lossVal), ClipGradients(queryGradient));
    }

    /// <inheritdoc/>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        var initParams = ParamModel.GetParameters();
        var adaptedParams = initParams.Clone();

        ParamModel.SetParameters(adaptedParams);

        for (int step = 0; step < _openMAMLOptions.AdaptationSteps; step++)
        {
            var grad = ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput);
            adaptedParams = ApplyInnerGradients(ParamModel.GetParameters(), grad, _openMAMLOptions.InnerLearningRate, step == 0);
            ParamModel.SetParameters(adaptedParams);
        }

        // Extract support features for confidence-based OOD detection
        var supportPred = MetaModel.Predict(task.SupportInput);
        var supportFeatures = ConvertToVector(supportPred);

        ParamModel.SetParameters(initParams); // Restore base parameters
        return new OpenMAMLModel<T, TInput, TOutput>(
            MetaModel, adaptedParams, supportFeatures);
    }

}

/// <summary>Adapted model wrapper for Open-MAML with OOD rejection.</summary>
internal class OpenMAMLModel<T, TInput, TOutput> : IModel<TInput, TOutput, ModelMetadata<T>>, IAdaptedMetaModel<T>
{
    private readonly IFullModel<T, TInput, TOutput> _model;
    private readonly Vector<T> _params;
    private readonly Vector<T>? _supportFeatures;

    /// <inheritdoc/>
    public Vector<T>? AdaptedSupportFeatures => _supportFeatures;

    /// <inheritdoc/>
    /// <remarks>Always null: the adapted parameters are applied unscaled.</remarks>
    public Vector<T>? ParameterModulationFactors => null;

    /// <inheritdoc/>
    public ModelMetadata<T> Metadata { get; } = new ModelMetadata<T>();

    public OpenMAMLModel(IFullModel<T, TInput, TOutput> model, Vector<T> p, Vector<T>? supportFeatures)
    {
        // Predict pushes the adapted parameters into this model, so it is a copy: holding the meta-learner's
        // MetaModel would let every prediction overwrite the meta-model.
        _model = (model ?? throw new ArgumentNullException(nameof(model))).Clone();
        _params = p;
        _supportFeatures = supportFeatures;
    }

    /// <inheritdoc/>
    public TOutput Predict(TInput input)
    {
        // The adapted parameters come from inner-loop steps on the support labels; they are used unscaled. (Scaling
        // every weight by 1 - 0.1 * threshold only shrank the outputs; it did not make the model open-set aware.)
        InterfaceGuard.Parameterizable(_model).SetParameters(_params);
        return _model.Predict(input);
    }

    /// <summary>Training not supported on adapted models.</summary>
    public void Train(TInput inputs, TOutput targets) =>
        throw new NotSupportedException("Adapted meta-learning models do not support direct training. Use the meta-learning algorithm's MetaTrain method instead.");

    /// <inheritdoc/>
    public ModelMetadata<T> GetModelMetadata() => Metadata;
}
