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
/// Implementation of Meta-LoRA: Low-Rank Adaptation for Meta-Learning (2024).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// Meta-LoRA applies Low-Rank Adaptation (LoRA) to the meta-learning inner loop.
/// Instead of adapting all d model parameters per task (as in MAML), it meta-learns
/// r low-rank basis vectors {v_1, ..., v_r} in parameter space and only adapts
/// r scalar coefficients {c_1, ..., c_r} during the inner loop.
/// </para>
/// <para><b>Algorithm:</b>
/// <code>
/// Meta-learned state: base parameters θ, basis vectors {v_i}, initial coefficients {c_i^0}
///
/// Inner loop (per task):
///   1. Initialize c = c^0
///   2. For each adaptation step:
///      a. Compute adapted params: θ' = θ + (α/r) * Σ c_i * v_i
///      b. Evaluate loss on support set with θ'
///      c. Compute gradient ∂L/∂c_j = (α/r) * ⟨∂L/∂θ', v_j⟩  (project full gradient onto basis)
///      d. Update c_j ← c_j - η_inner * ∂L/∂c_j
///   3. Evaluate query loss with final adapted params
///
/// Outer loop:
///   - Update θ using meta-gradients from query losses
///   - Update basis vectors {v_i} and initial coefficients {c_i^0} via SPSA
/// </code>
/// </para>
/// <para><b>Advantages over MAML:</b>
/// Inner loop only adapts r parameters instead of d, making adaptation much cheaper
/// for large models. The low-rank constraint also acts as an implicit regularizer,
/// preventing overfitting on few-shot support sets.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("LoRA: Low-Rank Adaptation of Large Language Models",
    "https://arxiv.org/abs/2106.09685",
    Year = 2022,
    Authors = "Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, et al.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class MetaLoRAAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly MetaLoRAOptions<T, TInput, TOutput> _algoOptions;

    /// <summary>
    /// Low-rank basis vectors stored as a flat vector of length rank * paramDim.
    /// Basis vector i occupies indices [i*paramDim, (i+1)*paramDim).
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _loraBasis;

    /// <summary>
    /// Meta-learned initial coefficients for the low-rank basis (length = rank).
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _loraCoeffInit;

    // Not readonly: re-derived from the meta-model when a restore installs one of another width (RebuildForMetaModel).
    private int _paramDim;
    private readonly int _rank;
    private readonly double _scalingFactor;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.MetaLoRA;

    public MetaLoRAAlgorithm(MetaLoRAOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer,
               optimizerUse: MetaLearnerOptimizerUse.InnerAndOuter)
    {
        _algoOptions = options;
        _rank = Math.Max(1, options.Rank);
        if (options.ScalingAlpha <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "ScalingAlpha must be positive.");
        _scalingFactor = options.ScalingAlpha / _rank;

        SizeForMetaModel();

        // Initialize coefficients to zero (no initial offset)
        _loraCoeffInit = new Vector<T>(_rank);
    }

    /// <summary>
    /// Derives the parameter width from the meta-model and allocates the low-rank basis sized by it.
    /// </summary>
    [System.Diagnostics.CodeAnalysis.MemberNotNull(nameof(_loraBasis))]
    [AiDotNet.Attributes.ScalarKernel("Sequential random initialization: each element takes the next draw of the seeded generator, in order.")]
    private void SizeForMetaModel()
    {
        _paramDim = ParamModel.GetParameters().Length;

        // Initialize basis vectors with small random values (Kaiming-like initialization)
        _loraBasis = new Vector<T>(_rank * _paramDim);
        double initStd = _algoOptions.BasisInitStdDev;
        for (int i = 0; i < _loraBasis.Length; i++)
            _loraBasis[i] = NumOps.FromDouble(SampleNormal() * initStd);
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
        var baseParams = ParamModel.GetParameters();

        foreach (var task in taskBatch.Tasks)
        {
            // Inner loop: adapt the coefficients from their meta-learned init on the support set
            var coeffs = AdaptCoefficients(task, baseParams);

            // Evaluate on query set with final adapted params
            var finalAdapted = ComputeAdaptedParams(baseParams, coeffs);
            ParamModel.SetParameters(finalAdapted);
            var queryLoss = ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput);
            losses.Add(queryLoss);

            // Compute meta-gradient for base parameters
            metaGradients.Add(ClipGradients(ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput)));
        }

        // Outer loop: update base parameters
        ParamModel.SetParameters(baseParams);
        if (metaGradients.Count > 0)
        {
            var avgGrad = AverageVectors(metaGradients);
            ParamModel.SetParameters(ApplyOuterGradients(baseParams, avgGrad, _algoOptions.OuterLearningRate));
        }

        // Update basis vectors and initial coefficients via SPSA
        UpdateAuxiliaryParamsSPSA(taskBatch, ref _loraBasis, _algoOptions.OuterLearningRate, ComputeLoRALoss);
        UpdateAuxiliaryParamsSPSA(taskBatch, ref _loraCoeffInit, _algoOptions.OuterLearningRate, ComputeLoRALoss);

        return ComputeMean(losses);
    }

    /// <inheritdoc/>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        var baseParams = ParamModel.GetParameters();

        // Inner loop: adapt the coefficients from their meta-learned init on the support set
        var coeffs = AdaptCoefficients(task, baseParams);

        var finalParams = ComputeAdaptedParams(baseParams, coeffs);
        ParamModel.SetParameters(baseParams); // Restore base params
        return new AdaptedMetaModel<T, TInput, TOutput>(MetaModel, finalParams);
    }

    /// <summary>
    /// Runs the inner loop on the support set: c starts at the meta-learned init and steps along
    /// dL/dc_j = scaling * &lt;dL/dtheta', v_j&gt;, the full gradient projected onto each basis vector.
    /// </summary>
    private Vector<T> AdaptCoefficients(IMetaLearningTask<T, TInput, TOutput> task, Vector<T> baseParams)
    {
        var coeffs = _loraCoeffInit.Clone();
        for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
        {
            // Compute adapted params: theta' = theta + scaling * sum c_i * v_i
            ParamModel.SetParameters(ComputeAdaptedParams(baseParams, coeffs));

            // Compute full gradient dL/dtheta' on support set and project it onto the basis
            var fullGrad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
            coeffs = ApplyInnerGradients(coeffs, ProjectOntoBasis(fullGrad), _algoOptions.InnerLearningRate, step == 0);
        }

        return coeffs;
    }

    /// <summary>The basis as a [rank, paramDim] matrix, one basis vector per row.</summary>
    private Tensor<T> BasisMatrix() => Engine.Reshape(Tensor<T>.FromVector(_loraBasis), new[] { _rank, _paramDim });

    /// <summary>
    /// Computes adapted parameters: theta' = theta_base + (alpha/r) * sum c_i * v_i. Coefficients whose
    /// scaled value is below 1e-15 in magnitude contribute nothing.
    /// </summary>
    private Vector<T> ComputeAdaptedParams(Vector<T> baseParams, Vector<T> coeffs)
    {
        var scaled = Tensor<T>.FromVector(Engine.Multiply(coeffs, NumOps.FromDouble(_scalingFactor)));
        var negligible = Engine.TensorLessThan(Engine.TensorAbs(scaled), NumOps.FromDouble(1e-15));
        var kept = Engine.TensorMultiply(scaled, Engine.ScalarMinusTensor(NumOps.One, negligible));
        var offset = Engine.TensorMatMul(Engine.Reshape(kept, new[] { 1, _rank }), BasisMatrix()).ToVector();
        return Engine.Add(baseParams, offset);
    }

    /// <summary>
    /// scaling * B g: the dot product of the gradient with every basis vector, over the first
    /// min(paramDim, |g|) entries of the gradient.
    /// </summary>
    private Vector<T> ProjectOntoBasis(Vector<T> gradient)
    {
        var g = gradient.Length == _paramDim ? gradient
            : gradient.Length > _paramDim ? gradient.GetSubVector(0, _paramDim)
            : Vector<T>.Concatenate(gradient, new Vector<T>(_paramDim - gradient.Length));
        var projected = Engine.TensorMatMul(BasisMatrix(), Tensor<T>.FromVector(g, new[] { _paramDim, 1 })).ToVector();
        return Engine.Multiply(projected, NumOps.FromDouble(_scalingFactor));
    }

    /// <summary>
    /// Loss function for SPSA-based updates of basis vectors and initial coefficients.
    /// </summary>
    private double ComputeLoRALoss(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        var baseParams = ParamModel.GetParameters();
        var losses = new List<T>(taskBatch.Tasks.Length);

        foreach (var task in taskBatch.Tasks)
        {
            // Quick adaptation
            var coeffs = AdaptCoefficients(task, baseParams);

            var finalAdapted = ComputeAdaptedParams(baseParams, coeffs);
            ParamModel.SetParameters(finalAdapted);
            losses.Add(ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput));
        }

        ParamModel.SetParameters(baseParams);

        // The SPSA callback contract is a double; the batch mean is reduced in T and converted once.
        return NumOps.ToDouble(ComputeMean(losses));
    }
}
