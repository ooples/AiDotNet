using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Data.Structures;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of Open-MAML++: MAML with per-parameter learning rates and
/// open-set novelty detection.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// Open-MAML++ combines MAML++ improvements (per-parameter learning rates, multi-step
/// loss, learned layer-specific LR) with open-set recognition. The algorithm meta-learns
/// a novelty threshold based on prediction entropy: samples with entropy exceeding the
/// threshold are classified as novel/unknown. The multi-step loss ensures stable
/// intermediate adaptation steps.
/// </para>
/// <para><b>Algorithm:</b>
/// <code>
/// Meta-learned: θ_0, per-param learning rates α (MAML++), novelty threshold τ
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
/// Novelty detection:
///   For prediction p = softmax(f(x; θ_τ)):
///     H(p) = -Σ p_i log(p_i)  (entropy)
///     novel = H(p) > τ
///
/// Outer loop:
///   Update θ_0, α via meta-gradients
///   Update τ via SPSA on entropy-based loss
///
/// Entropy regularization: encourage low entropy for known classes
///   L_entropy = mean(H(p)) for correctly classified samples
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

    /// <summary>Meta-learned novelty threshold (on prediction entropy).</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _noveltyThreshold;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.OpenMAMLPlus;

    public OpenMAMLPlusAlgorithm(OpenMAMLPlusOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer)
    {
        _algoOptions = options;
        RequirePlainSgdInnerSteps(options.LearnPerParamLR, "learned per-parameter inner learning rates");
        SizeForMetaModel();

        // Novelty threshold (single scalar stored as 1-dim vector for SPSA)
        _noveltyThreshold = new Vector<T>(1);
        _noveltyThreshold[0] = NumOps.FromDouble(options.InitialNoveltyThreshold);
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
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch == null) throw new ArgumentNullException(nameof(taskBatch));
        if (taskBatch.Tasks.Length == 0)
            return NumOps.Zero;

        var losses = new List<T>();
        var metaGradients = new List<Vector<T>>();
        var initParams = ParamModel.GetParameters();

        foreach (var task in taskBatch.Tasks)
        {
            var adaptedParams = new Vector<T>(_paramDim);
            for (int d = 0; d < _paramDim; d++) adaptedParams[d] = initParams[d];

            var multiStepLosses = new List<T>();

            // Inner loop with per-parameter LR (MAML++ style)
            for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
            {
                ParamModel.SetParameters(adaptedParams);
                var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));

                // Element-wise learning rate application
                if (_algoOptions.LearnPerParamLR)
                {
                    for (int d = 0; d < _paramDim; d++)
                    {
                        double lr = Math.Abs(NumOps.ToDouble(_perParamLR[d])); // Ensure positive
                        adaptedParams[d] = NumOps.Subtract(adaptedParams[d], NumOps.FromDouble(lr * NumOps.ToDouble(grad[d])));
                    }
                }
                else
                {
                    adaptedParams = ApplyInnerGradients(adaptedParams, grad, _algoOptions.InnerLearningRate, step == 0);
                }

                // Multi-step loss: evaluate at each intermediate step
                if (step < _algoOptions.AdaptationSteps - 1)
                {
                    ParamModel.SetParameters(adaptedParams);
                    var intermediateLoss = ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput);
                    multiStepLosses.Add(intermediateLoss);
                }
            }

            // Final step query loss
            ParamModel.SetParameters(adaptedParams);
            var finalLoss = ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput);

            // Multi-step loss: final + weighted intermediate
            var totalTaskLoss = finalLoss;
            if (multiStepLosses.Count > 0)
            {
                var intermediateAvg = ComputeMean(multiStepLosses);
                totalTaskLoss = NumOps.Add(finalLoss,
                    NumOps.Multiply(NumOps.FromDouble(_algoOptions.MultiStepLossWeight), intermediateAvg));
            }

            // Entropy regularization on predictions
            var queryPred = ConvertToVector(MetaModel.Predict(task.QueryInput)) ?? new Vector<T>(1);
            double entropy = ComputePredictionEntropy(queryPred);
            totalTaskLoss = NumOps.Add(totalTaskLoss, NumOps.FromDouble(_algoOptions.EntropyRegWeight * entropy));

            losses.Add(totalTaskLoss);
            metaGradients.Add(ClipGradients(ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput)));
        }

        // Outer loop
        ApplyOuterUpdate(initParams, metaGradients, _algoOptions.OuterLearningRate);

        // Update per-parameter learning rates via SPSA
        if (_algoOptions.LearnPerParamLR)
            UpdateAuxiliaryParamsSPSA(taskBatch, ref _perParamLR, _algoOptions.OuterLearningRate * 0.01, ComputeOpenMAMLLoss);

        // Update novelty threshold via SPSA
        UpdateAuxiliaryParamsSPSA(taskBatch, ref _noveltyThreshold, _algoOptions.OuterLearningRate * 0.1, ComputeOpenMAMLLoss);

        return ComputeMean(losses);
    }

    /// <inheritdoc/>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        var initParams = ParamModel.GetParameters();
        var adaptedParams = new Vector<T>(_paramDim);
        for (int d = 0; d < _paramDim; d++) adaptedParams[d] = initParams[d];

        for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
        {
            ParamModel.SetParameters(adaptedParams);
            var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));

            if (_algoOptions.LearnPerParamLR)
            {
                for (int d = 0; d < _paramDim; d++)
                {
                    double lr = Math.Abs(NumOps.ToDouble(_perParamLR[d]));
                    adaptedParams[d] = NumOps.Subtract(adaptedParams[d], NumOps.FromDouble(lr * NumOps.ToDouble(grad[d])));
                }
            }
            else
            {
                adaptedParams = ApplyInnerGradients(adaptedParams, grad, _algoOptions.InnerLearningRate, step == 0);
            }
        }

        // Modulate adapted parameters based on novelty: parameters in the latter half
        // of the network are scaled proportionally to the novelty score (sigmoid of threshold).
        T noveltyGate = ScalarSigmoid(_noveltyThreshold[0]);
        int midpoint = _paramDim / 2;
        var modulationFactors = Vector<T>.Concatenate(
            Engine.Fill(midpoint, NumOps.One), Engine.Fill(_paramDim - midpoint, noveltyGate));

        ParamModel.SetParameters(initParams);
        return new AdaptedMetaModel<T, TInput, TOutput>(MetaModel, adaptedParams, modulationFactors: modulationFactors);
    }

    /// <summary>
    /// Computes prediction entropy: H(p) = -Σ p_i log(p_i).
    /// Treats the output vector as logits and applies softmax first.
    /// </summary>
    private double ComputePredictionEntropy(Vector<T> prediction)
    {
        if (prediction.Length == 0) return 0;

        // Softmax via Engine (SIMD), then entropy
        var probs = Softmax(prediction);
        double entropy = 0;
        for (int i = 0; i < probs.Length; i++)
        {
            double p = NumOps.ToDouble(probs[i]);
            if (p > 1e-10)
                entropy -= p * Math.Log(p);
        }

        return entropy;
    }

    private double ComputeOpenMAMLLoss(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        double totalLoss = 0;
        var initParams = ParamModel.GetParameters();

        foreach (var task in taskBatch.Tasks)
        {
            var adaptedParams = new Vector<T>(_paramDim);
            for (int d = 0; d < _paramDim; d++) adaptedParams[d] = initParams[d];

            for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
            {
                ParamModel.SetParameters(adaptedParams);
                var grad = ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput);
                if (_algoOptions.LearnPerParamLR)
                {
                    for (int d = 0; d < _paramDim; d++)
                    {
                        double lr = Math.Abs(NumOps.ToDouble(_perParamLR[d]));
                        adaptedParams[d] = NumOps.Subtract(adaptedParams[d], NumOps.FromDouble(lr * NumOps.ToDouble(grad[d])));
                    }
                }
                else
                {
                    adaptedParams = ApplyInnerGradients(adaptedParams, grad, _algoOptions.InnerLearningRate, step == 0);
                }
            }

            ParamModel.SetParameters(adaptedParams);
            double loss = NumOps.ToDouble(ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput));
            var pred = ConvertToVector(MetaModel.Predict(task.QueryInput)) ?? new Vector<T>(1);
            loss += _algoOptions.EntropyRegWeight * ComputePredictionEntropy(pred);
            totalLoss += loss;
        }

        ParamModel.SetParameters(initParams);
        return totalLoss / Math.Max(taskBatch.Tasks.Length, 1);
    }
}
