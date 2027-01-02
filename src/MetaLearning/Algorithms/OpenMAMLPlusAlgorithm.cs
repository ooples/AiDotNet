using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Data.Structures;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of Open-MAML++: MAML with per-parameter learning rates and an entropy regularizer for open-set
/// training.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// Open-MAML++ combines MAML++ improvements (per-parameter learning rates, multi-step
/// loss) with an entropy regularizer that pushes the adapted model toward confident predictions on known classes,
/// so that a high prediction entropy can mark an input as novel. This class trains that objective; it does not make
/// a novel/unknown decision itself, and the adapted model returns the base model's output. A caller who wants
/// open-set rejection compares each prediction's entropy <c>H(softmax(z))</c> with a threshold of its choosing. The
/// multi-step loss ensures stable intermediate adaptation steps.
/// </para>
/// <para><b>Algorithm:</b>
/// <code>
/// Meta-learned: θ_0, per-param learning rates α (MAML++)
///
/// Inner loop (MAML++ style):
///   θ_τ = θ_0
///   multi_step_losses = []
///   For step k = 1..K:
///     θ_τ ← θ_τ - α ⊙ ∇L(θ_τ; D_support)  (element-wise LR)
///     multi_step_losses.append(L(θ_τ; D_query))
///
///   L_total = L_K + w_ms * mean(L_1..L_{K-1})  (multi-step loss)
///
/// Entropy, per query example over its classes:
///   For prediction p = softmax(f(x; θ_τ)):
///     H(p) = -Σ p_i log(p_i)
///
/// Outer loop:
///   Update θ_0 along the first-order gradient of L_total + λ_H mean_x H(p(x))
///   Update α via SPSA
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("How to Train Your MAML",
    "https://arxiv.org/abs/1810.09502",
    Year = 2019,
    Authors = "Antreas Antoniou, Harrison Edwards, Amos Storkey")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class OpenMAMLPlusAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly OpenMAMLPlusOptions<T, TInput, TOutput> _algoOptions;
    // Not readonly: re-derived from the meta-model when a restore installs one of another width (RebuildForMetaModel).
    private int _paramDim;

    /// <summary>Meta-learned per-parameter learning rates (MAML++ style).</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _perParamLR;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.OpenMAMLPlus;

    public OpenMAMLPlusAlgorithm(OpenMAMLPlusOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? ClassificationLossFor(options.MetaModel),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer)
    {
        _algoOptions = options;
        RequirePlainSgdInnerSteps(options.LearnPerParamLR, "learned per-parameter inner learning rates");
        SizeForMetaModel();
    }

    /// <summary>
    /// Derives the parameter dimension from the meta-model and allocates the per-parameter learning rates.
    /// </summary>
    [System.Diagnostics.CodeAnalysis.MemberNotNull(nameof(_perParamLR))]
    [AiDotNet.Attributes.ScalarKernel("Sequential random initialization: each element takes the next draw of the seeded generator, in order.")]
    private void SizeForMetaModel()
    {
        _paramDim = ParamModel.GetParameters().Length;

        // Initialize per-parameter learning rates
        _perParamLR = new Vector<T>(_paramDim);
        for (int d = 0; d < _paramDim; d++)
            _perParamLR[d] = NumOps.FromDouble(_algoOptions.InnerLearningRate);
    }

    /// <inheritdoc />
    /// <remarks>Re-sizes the members this learner derives from the meta-model, exactly as the constructor does.</remarks>
    protected override void RebuildForMetaModel()
    {
        base.RebuildForMetaModel();
        SizeForMetaModel();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The meta-gradient is the first-order gradient of the whole documented objective,
    /// <c>L_q(theta_K) + w_ms * mean_k L_q(theta_k) + lambda_H * H(f(x_q; theta_K))</c>: the final query loss, the
    /// multi-step query losses at the intermediate inner steps, and the prediction entropy. Only the first used to
    /// reach the update; the other two were added to the reported loss alone (#3034).
    /// </remarks>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch == null) throw new ArgumentNullException(nameof(taskBatch));
        if (taskBatch.Tasks.Length == 0)
            return NumOps.Zero;

        var losses = new List<T>();
        var metaGradients = new List<Vector<T>>();
        var initParams = ParamModel.GetParameters();
        var entropyLoss = new PredictionEntropyLoss<T>();
        var multiStepWeight = NumOps.FromDouble(_algoOptions.MultiStepLossWeight);
        var entropyWeight = NumOps.FromDouble(_algoOptions.EntropyRegWeight);

        foreach (var task in taskBatch.Tasks)
        {
            var (taskLoss, taskGrad) = EvaluateOpenMAMLPlusTask(task, initParams, entropyLoss, multiStepWeight, entropyWeight);
            losses.Add(taskLoss);
            metaGradients.Add(taskGrad);
        }

        // Outer loop
        ApplyOuterUpdate(initParams, metaGradients, _algoOptions.OuterLearningRate);

        // Update per-parameter learning rates via SPSA
        if (_algoOptions.LearnPerParamLR)
            UpdateAuxiliaryParamsSPSA(taskBatch, ref _perParamLR, _algoOptions.OuterLearningRate * 0.01, ComputeOpenMAMLLoss);

        return ComputeMean(losses);
    }

    private (T Loss, Vector<T> Gradient) EvaluateOpenMAMLPlusTask(
        IMetaLearningTask<T, TInput, TOutput> task,
        Vector<T> initParams,
        PredictionEntropyLoss<T> entropyLoss,
        T multiStepWeight,
        T entropyWeight)
    {
        var adaptedParams = initParams.GetSubVector(0, _paramDim);

        var multiStepLosses = new List<T>();
        var multiStepGradients = new List<Vector<T>>();

        // Inner loop with per-parameter LR (MAML++ style)
        for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
        {
            ParamModel.SetParameters(adaptedParams);
            var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
            adaptedParams = InnerStep(adaptedParams, grad, step);

            // Multi-step loss: the query loss at each intermediate step, with its gradient
            if (step < _algoOptions.AdaptationSteps - 1)
            {
                ParamModel.SetParameters(adaptedParams);
                multiStepLosses.Add(ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput));
                if (_algoOptions.MultiStepLossWeight != 0)
                    multiStepGradients.Add(ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput));
            }
        }

        // Final step query loss
        ParamModel.SetParameters(adaptedParams);
        var queryPrediction = MetaModel.Predict(task.QueryInput);
        var finalLoss = ComputeLossFromOutput(queryPrediction, task.QueryOutput);
        var metaGradient = ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput);

        // Multi-step loss: final + weighted intermediate
        var totalTaskLoss = finalLoss;
        if (multiStepLosses.Count > 0)
        {
            totalTaskLoss = NumOps.Add(finalLoss, NumOps.Multiply(multiStepWeight, ComputeMean(multiStepLosses)));
            if (multiStepGradients.Count > 0)
                metaGradient = Engine.Add(metaGradient, Engine.Multiply(AverageVectors(multiStepGradients), multiStepWeight));
        }

        // Entropy regularization on the final predictions
        double entropy = ComputePredictionEntropy(queryPrediction);
        totalTaskLoss = NumOps.Add(totalTaskLoss, NumOps.FromDouble(_algoOptions.EntropyRegWeight * entropy));
        if (_algoOptions.EntropyRegWeight != 0)
        {
            var entropyGradient = ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput, entropyLoss);
            metaGradient = Engine.Add(metaGradient, Engine.Multiply(entropyGradient, entropyWeight));
        }

        return (totalTaskLoss, ClipGradients(metaGradient));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The adapted model is the plain inner-loop result. Adapt used to multiply the second half of the flat
    /// parameter vector by sigmoid(novelty threshold), about 0.731, which shrank ordinary weights and biases and
    /// detected nothing (#3034). Open-set rejection, if wanted, compares a prediction's entropy with a threshold; it
    /// never changes the weights.
    /// </remarks>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        var initParams = ParamModel.GetParameters();
        var adaptedParams = initParams.GetSubVector(0, _paramDim);

        for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
        {
            ParamModel.SetParameters(adaptedParams);
            var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
            adaptedParams = InnerStep(adaptedParams, grad, step);
        }

        ParamModel.SetParameters(initParams);
        return new AdaptedMetaModel<T, TInput, TOutput>(MetaModel, adaptedParams);
    }

    /// <summary>
    /// One inner step: <c>theta - |alpha| (.) grad</c> with the learned per-parameter rates, or the configured inner
    /// optimizer's step.
    /// </summary>
    private Vector<T> InnerStep(Vector<T> parameters, Vector<T> gradient, int step)
    {
        if (!_algoOptions.LearnPerParamLR)
            return ApplyInnerGradients(parameters, gradient, _algoOptions.InnerLearningRate, step == 0);

        var rates = Engine.Abs(_perParamLR);
        return Engine.Subtract(parameters, Engine.Multiply(rates, gradient.GetSubVector(0, _paramDim)));
    }

    /// <summary>
    /// The mean over query examples of each example's prediction entropy H(p) = -Σ p_i log(p_i), with
    /// p = softmax over that example's classes (its row of logits).
    /// </summary>
    private double ComputePredictionEntropy(TOutput prediction)
    {
        var rows = ClassifierOutputs<T>.AsRows(prediction);
        if (rows.Length == 0) return 0;
        return NumOps.ToDouble(PredictionEntropyLoss<T>.EntropyValue(rows));
    }

    private double ComputeOpenMAMLLoss(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        double totalLoss = 0;
        var initParams = ParamModel.GetParameters();

        foreach (var task in taskBatch.Tasks)
        {
            var adaptedParams = initParams.GetSubVector(0, _paramDim);

            for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
            {
                ParamModel.SetParameters(adaptedParams);
                var grad = ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput);
                adaptedParams = InnerStep(adaptedParams, grad, step);
            }

            ParamModel.SetParameters(adaptedParams);
            double loss = NumOps.ToDouble(ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput));
            loss += _algoOptions.EntropyRegWeight * ComputePredictionEntropy(MetaModel.Predict(task.QueryInput));
            totalLoss += loss;
        }

        ParamModel.SetParameters(initParams);
        return totalLoss / Math.Max(taskBatch.Tasks.Length, 1);
    }
}

/// <summary>
/// The mean prediction entropy <c>mean_rows H(softmax(z_row)) = -mean_rows sum_i p_i log p_i</c> of a batch of logit
/// rows, as a loss whose target is ignored, so the entropy regulariser's gradient can be taken like any other loss's.
/// Each example's softmax runs over its own classes: one softmax over the whole flattened batch would couple unrelated
/// examples. A single row keeps the value of the flat form.
/// </summary>
internal sealed class PredictionEntropyLoss<T> : ILossFunction<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();
    private readonly int? _classes;

    /// <param name="classes">The class count of a flattened prediction (a vector loses its rows); null reads it from
    /// the trailing dimension of a rank-2 or higher prediction, and treats a rank-1 prediction as one row.</param>
    internal PredictionEntropyLoss(int? classes = null)
    {
        if (classes is <= 0) throw new ArgumentOutOfRangeException(nameof(classes), "The class count must be positive.");
        _classes = classes;
    }

    // [rows, classes] view of the logits.
    private static Tensor<T> Rows(Tensor<T> logits, int? classes)
    {
        int width = classes ?? (logits.Rank >= 2 ? logits.Shape[logits.Rank - 1] : logits.Length);
        if (width <= 0 || logits.Length % width != 0)
            throw new ArgumentException($"{logits.Length} logits do not split into rows of {width} classes.", nameof(logits));
        return AiDotNetEngine.Current.Reshape(logits, new[] { logits.Length / width, width });
    }

    /// <summary>The mean row entropy of the logits, reduced to a scalar tensor (recorded on a live tape).</summary>
    internal static Tensor<T> Entropy(Tensor<T> logits, int? classes = null)
    {
        var engine = AiDotNetEngine.Current;
        var logProbabilities = engine.TensorLogSoftmax(Rows(logits, classes), 1);
        var plogp = engine.TensorMultiply(engine.TensorExp(logProbabilities), logProbabilities);
        var rowEntropy = engine.TensorNegate(engine.ReduceSum(plogp, new[] { 1 }, keepDims: false));
        return engine.ReduceMean(rowEntropy, new[] { 0 }, keepDims: false);
    }

    /// <summary>The mean row entropy of the logits as a number.</summary>
    internal static T EntropyValue(Tensor<T> logits, int? classes = null)
    {
        using var noGrad = new NoGradScope<T>();
        return AiDotNetEngine.Current.TensorSum(Entropy(logits, classes));
    }

    public T CalculateLoss(Vector<T> predicted, Vector<T> actual)
        => predicted.Length == 0 ? Ops.Zero : EntropyValue(Tensor<T>.FromVector(predicted), _classes);

    public Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target) => Entropy(predicted, _classes);

    public (T Loss, Tensor<T> Gradient) CalculateLossAndGradientGpu(Tensor<T> predicted, Tensor<T> actual)
    {
        // Per row r: dH_r/dz_ri = -p_ri (log p_ri + H_r); the mean over the rows divides by their count.
        var engine = AiDotNetEngine.Current;
        var rows = Rows(predicted, _classes);
        int count = rows.Shape[0];
        var logProbabilities = engine.TensorLogSoftmax(rows, 1);
        var probabilities = engine.TensorExp(logProbabilities);
        var rowEntropy = engine.TensorNegate(
            engine.ReduceSum(engine.TensorMultiply(probabilities, logProbabilities), new[] { 1 }, keepDims: true)); // [rows, 1]
        T entropy = Ops.Divide(engine.TensorSum(rowEntropy), Ops.FromDouble(count));
        var gradient = engine.TensorMultiplyScalar(
            engine.TensorNegate(engine.TensorMultiply(probabilities, engine.TensorAdd(logProbabilities, rowEntropy))),
            Ops.FromDouble(1.0 / count));
        return (entropy, engine.Reshape(gradient, predicted.Shape.ToArray()));
    }
}
