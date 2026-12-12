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
/// Implementation of BayProNet: Bayesian Prototypical Networks with uncertainty-aware
/// prototype distributions for few-shot learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// BayProNet extends Prototypical Networks by modeling class prototypes as Gaussian
/// distributions rather than point estimates. In the parameter-space formulation,
/// adaptation produces a posterior distribution N(θ_adapted, σ²) over parameters,
/// and predictions are made by ensembling over parameter samples. The variance σ² is
/// meta-learned per parameter dimension, enabling uncertainty-aware few-shot learning.
/// </para>
/// <para><b>Algorithm:</b>
/// <code>
/// Meta-learned state: θ_0 (meta params), log(σ²) (per-param log-variance)
///
/// Inner loop (Bayesian adaptation for each task):
///   1. θ_adapted = gradient descent on support from θ_0
///   2. Sample S parameter vectors: θ_s ~ N(θ_adapted, σ²)
///   3. Ensemble prediction: ŷ = (1/S) Σ_s f(x; θ_s)
///   4. Predictive uncertainty from ensemble variance
///
/// Outer loop:
///   L = (1/T) Σ_τ [ensemble_loss_τ + KL_weight * KL(N(θ_adapted, σ²) || N(θ_0, I))]
///   Update θ_0 via gradient descent
///   Update log(σ²) via SPSA
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Bayesian Few-Shot Classification with One-vs-Each Polya-Gamma Augmented Gaussian Processes",
    "https://arxiv.org/abs/2007.10417",
    Year = 2021,
    Authors = "Jake Snell, Richard Zemel")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class BayProNetAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly BayProNetOptions<T, TInput, TOutput> _algoOptions;
    // Not readonly: re-derived from the meta-model when a restore installs one of another width (RebuildForMetaModel).
    private int _paramDim;

    private const double SpsaLearningRateMultiplier = 0.1;

    /// <summary>Meta-learned per-parameter log-variance for the posterior distribution.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _posteriorLogVar;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.BayProNet;

    public BayProNetAlgorithm(BayProNetOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer)
    {
        _algoOptions = options;
        if (ParamModel.GetParameters().Length == 0)
            throw new ArgumentException("MetaModel has zero parameters.", nameof(options));

        SizeForMetaModel();
    }

    /// <summary>
    /// Derives the parameter dimension from the meta-model and allocates the per-parameter log-variance.
    /// </summary>
    [System.Diagnostics.CodeAnalysis.MemberNotNull(nameof(_posteriorLogVar))]
    private void SizeForMetaModel()
    {
        _paramDim = ParamModel.GetParameters().Length;

        // Initialize per-parameter log-variance
        _posteriorLogVar = Engine.Fill(_paramDim, NumOps.FromDouble(_algoOptions.InitialPrototypeLogVar));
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
        if (taskBatch.Tasks.Length == 0) return NumOps.Zero;

        var losses = new List<T>();
        var metaGradients = new List<Vector<T>>();
        var initParams = ParamModel.GetParameters();
        T klWeight = NumOps.FromDouble(_algoOptions.KLWeight);

        foreach (var task in taskBatch.Tasks)
        {
            // Inner loop: adapt backbone on support set
            var adaptedParams = initParams.Clone();

            for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
            {
                ParamModel.SetParameters(adaptedParams);
                var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
                adaptedParams = ApplyInnerGradients(adaptedParams, grad, _algoOptions.InnerLearningRate, step == 0);
            }

            // Sample S parameter vectors from N(θ_adapted, σ²) and compute ensemble loss
            int numSamples = Math.Max(1, _algoOptions.EmbeddingDim / 8); // use EmbeddingDim to control samples
            var sampleLosses = new List<T>();
            var sampleGrads = new List<Vector<T>>();

            for (int s = 0; s < numSamples; s++)
            {
                var sampledParams = SamplePosterior(adaptedParams);
                ParamModel.SetParameters(sampledParams);
                var queryLoss = ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput);
                sampleLosses.Add(queryLoss);
                sampleGrads.Add(ClipGradients(ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput)));
            }

            var ensembleLoss = ComputeMean(sampleLosses);

            // KL regularization: KL(N(θ_adapted, σ²) || N(θ_0, I))
            T klPenalty = ComputeAdaptedKL(adaptedParams, initParams);
            var totalLoss = NumOps.Add(ensembleLoss, NumOps.Multiply(klWeight, klPenalty));

            losses.Add(totalLoss);

            // Include KL gradient so outer update matches totalLoss objective:
            // dKL/dmu = (mu_adapted - mu_prior), scaled by the KL weight
            var avgGrad = AverageVectors(sampleGrads);
            avgGrad = Engine.Add(avgGrad, Engine.Multiply(Engine.Subtract(adaptedParams, initParams), klWeight));
            metaGradients.Add(avgGrad);
        }

        // Outer loop: update meta-parameters
        ApplyOuterUpdate(initParams, metaGradients, _algoOptions.OuterLearningRate);

        // Update posterior log-variance via SPSA
        UpdateAuxiliaryParamsSPSA(taskBatch, ref _posteriorLogVar, _algoOptions.OuterLearningRate * SpsaLearningRateMultiplier, ComputeBayProNetLoss);

        return ComputeMean(losses);
    }

    /// <inheritdoc/>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        var initParams = ParamModel.GetParameters();
        var adaptedParams = initParams.Clone();

        for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
        {
            ParamModel.SetParameters(adaptedParams);
            var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
            adaptedParams = ApplyInnerGradients(adaptedParams, grad, _algoOptions.InnerLearningRate, step == 0);
        }

        ParamModel.SetParameters(initParams);

        // Encode uncertainty as modulation: high-variance dims get dampened
        // Sigmoid-based confidence: high variance → low modulation, 1 / (1 + exp(logVar) / temperature)
        var logVar = _posteriorLogVar.Length == _paramDim ? _posteriorLogVar : _posteriorLogVar.GetSubVector(0, _paramDim);
        var scaledVariance = Engine.Divide(Engine.Exp(logVar), NumOps.FromDouble(_algoOptions.Temperature));
        var modulationFactors = Engine.Reciprocal(Engine.Add(Engine.Fill(_paramDim, NumOps.One), scaledVariance));

        return new AdaptedMetaModel<T, TInput, TOutput>(MetaModel, adaptedParams, modulationFactors: modulationFactors);
    }

    /// <summary>
    /// Samples parameters from the posterior: θ_s ~ N(θ_adapted, diag(σ²)).
    /// Uses Box-Muller transform for Gaussian noise.
    /// </summary>
    private Vector<T> SamplePosterior(Vector<T> mean)
    {
        var sample = new Vector<T>(_paramDim);
        for (int d = 0; d < _paramDim; d++)
        {
            double std = Math.Sqrt(Math.Exp(NumOps.ToDouble(_posteriorLogVar[d])));
            sample[d] = NumOps.Add(mean[d], NumOps.FromDouble(std * SampleNormal()));
        }
        return sample;
    }

    /// <summary>
    /// KL(N(μ_post, σ²_post) || N(μ_prior, I)) = 0.5 * Σ_d [σ²_d + (μ_post_d - μ_prior_d)² - 1 - log(σ²_d)]
    /// </summary>
    /// <remarks>
    /// Summed per dimension as expm1(log v) - log v plus the squared shift, accumulated in double: the form
    /// sum(v) + |shift|^2 - (D + sum(log v)) subtracts two sums near D, which loses a small KL to rounding in
    /// float and, for Half, saturates both sums at 2048 (D itself overflows past 65504).
    /// </remarks>
    private T ComputeAdaptedKL(Vector<T> posterior, Vector<T> prior)
        => WideReduction.DiagonalGaussianKL(Engine, _posteriorLogVar, posterior, prior, _paramDim);

    /// <summary>The KL penalty as the double the SPSA objective accumulates.</summary>
    private double ComputeAdaptedKLValue(Vector<T> posterior, Vector<T> prior)
        => NumOps.ToDouble(ComputeAdaptedKL(posterior, prior));

    private double ComputeBayProNetLoss(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        double totalLoss = 0;
        var initParams = ParamModel.GetParameters();

        foreach (var task in taskBatch.Tasks)
        {
            var adaptedParams = initParams.Clone();

            for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
            {
                ParamModel.SetParameters(adaptedParams);
                var grad = ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput);
                adaptedParams = ApplyInnerGradients(adaptedParams, grad, _algoOptions.InnerLearningRate, step == 0);
            }

            int numSamples = Math.Max(1, _algoOptions.EmbeddingDim / 8);
            double sampleLossSum = 0;
            for (int s = 0; s < numSamples; s++)
            {
                var sampledParams = SamplePosterior(adaptedParams);
                ParamModel.SetParameters(sampledParams);
                sampleLossSum += NumOps.ToDouble(ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput));
            }
            double ensembleLoss = sampleLossSum / numSamples;
            double klPenalty = ComputeAdaptedKLValue(adaptedParams, initParams);
            totalLoss += ensembleLoss + _algoOptions.KLWeight * klPenalty;
        }

        ParamModel.SetParameters(initParams);
        return totalLoss / Math.Max(taskBatch.Tasks.Length, 1);
    }
}
