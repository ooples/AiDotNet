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
/// Implementation of MOCA: Meta-learning with Online Complementary Augmentation.
/// </summary>
/// <remarks>
/// <para>
/// MOCA augments the meta-learning task distribution by generating complementary tasks
/// in gradient space. For each real task, it creates augmented versions by perturbing the
/// gradient with a direction orthogonal to the original gradient, scaled by historical
/// gradient statistics. This explores complementary adaptation directions that improve
/// generalization and robustness of the meta-learned initialization.
/// </para>
/// <para><b>Algorithm:</b>
/// <code>
/// Gradient history: g_mean = EMA(g_mean, grad), g_var = EMA(g_var, (grad - g_mean)²)
///
/// Complementary perturbation:
///   noise ~ N(0, I)
///   proj = noise - (noise · grad / ||grad||²) * grad   (Gram-Schmidt: orthogonal component)
///   perturbation = AugmentationStrength * sqrt(g_var) * normalize(proj)
///
/// Augmented gradient: grad_aug = grad + perturbation
///
/// Inner loop (original): θ' = θ - η * grad
/// Inner loop (augmented): θ'' = θ - η * grad_aug
///
/// L_meta = L_query(θ') + ComplementaryWeight * L_query(θ'')
/// Outer loop: update θ with combined meta-gradient
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("MOCA: Self-supervised Representation Learning by Predicting Masked Online Codebook Assignments",
    "https://arxiv.org/abs/2307.09361",
    Year = 2023,
    Authors = "Spyros Gidaris, Andrei Bursuc, Oriane Simeoni, Antonin Vobecky, et al.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class MOCAAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly MOCAOptions<T, TInput, TOutput> _algoOptions;
    private readonly int _paramDim;

    /// <summary>Running mean of gradients across tasks (EMA).</summary>
    [Buffer]
    private Vector<T> _gradMean;

    /// <summary>Running variance of gradients across tasks (EMA).</summary>
    [Buffer]
    private Vector<T> _gradVar;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.MOCA;

    public MOCAAlgorithm(MOCAOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? ClassificationLossFor(options.MetaModel),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer)
    {
        _algoOptions = options;
        _paramDim = InterfaceGuard.Parameterizable(options.MetaModel).GetParameters().Length;
        if (_paramDim == 0)
            throw new ArgumentException("MetaModel has zero parameters.", nameof(options));
        if (options.AugmentationStrength < 0)
            throw new ArgumentOutOfRangeException(nameof(options), "AugmentationStrength must be non-negative.");
        if (options.NumAugmentedTasks < 0)
            throw new ArgumentOutOfRangeException(nameof(options), "NumAugmentedTasks must be non-negative.");
        _gradMean = new Vector<T>(_paramDim);
        _gradVar = Engine.Fill(_paramDim, NumOps.One);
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
        T momentum = NumOps.FromDouble(_algoOptions.HistoryMomentum);
        T keep = NumOps.FromDouble(1.0 - _algoOptions.HistoryMomentum);
        T complementaryWeight = NumOps.FromDouble(_algoOptions.ComplementaryWeight);

        foreach (var task in taskBatch.Tasks)
        {
            var (taskLoss, taskGrad) = EvaluateMOCATask(task, initParams, momentum, keep, complementaryWeight);
            losses.Add(taskLoss);
            metaGradients.Add(taskGrad);
        }

        ApplyOuterUpdate(initParams, metaGradients, _algoOptions.OuterLearningRate);

        return ComputeMean(losses);
    }

    private (T Loss, Vector<T> Gradient) EvaluateMOCATask(
        IMetaLearningTask<T, TInput, TOutput> task,
        Vector<T> initParams,
        T momentum,
        T keep,
        T complementaryWeight)
    {
        // === Original task adaptation ===
        var adaptedOriginal = initParams.Clone();

        Vector<T>? lastGrad = null;
        for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
        {
            ParamModel.SetParameters(adaptedOriginal);
            lastGrad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
            adaptedOriginal = ApplyInnerGradients(adaptedOriginal, lastGrad, _algoOptions.InnerLearningRate, step == 0);
        }

        // Update gradient history
        if (lastGrad != null)
        {
            // EMA of the gradient and of its squared deviation from the previous mean
            var g = lastGrad.Length == _paramDim ? lastGrad : lastGrad.GetSubVector(0, _paramDim);
            var diff = Engine.Subtract(g, _gradMean);
            _gradMean = Engine.Add(Engine.Multiply(_gradMean, momentum), Engine.Multiply(g, keep));
            _gradVar = Engine.Add(Engine.Multiply(_gradVar, momentum), Engine.Multiply(Engine.Multiply(diff, diff), keep));
        }

        ParamModel.SetParameters(adaptedOriginal);
        var originalLoss = ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput);

        // === Augmented task adaptation(s) ===
        var augLosses = new List<T>();
        for (int aug = 0; aug < _algoOptions.NumAugmentedTasks; aug++)
        {
            var adaptedAug = initParams.Clone();

            for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
            {
                ParamModel.SetParameters(adaptedAug);
                var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));

                // Create complementary perturbation orthogonal to gradient
                var augGrad = CreateAugmentedGradient(grad);
                adaptedAug = ApplyInnerGradients(adaptedAug, augGrad, _algoOptions.InnerLearningRate, step == 0);
            }

            ParamModel.SetParameters(adaptedAug);
            augLosses.Add(ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput));
        }

        // Combine original and augmented losses
        T totalLoss = originalLoss;
        if (augLosses.Count > 0)
        {
            T augMean = ComputeMean(augLosses);
            totalLoss = NumOps.Add(originalLoss, NumOps.Multiply(complementaryWeight, augMean));
        }

        ParamModel.SetParameters(adaptedOriginal);
        return (totalLoss, ClipGradients(ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput)));
    }

    /// <inheritdoc/>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        var initParams = ParamModel.GetParameters();
        var adaptedParams = initParams.Clone();

        for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
        {
            ParamModel.SetParameters(adaptedParams);
            var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));
            adaptedParams = ApplyInnerGradients(adaptedParams, grad, _algoOptions.InnerLearningRate, step == 0);
        }

        ParamModel.SetParameters(initParams);
        return new AdaptedMetaModel<T, TInput, TOutput>(MetaModel, adaptedParams);
    }

    /// <summary>
    /// Creates an augmented gradient by adding a complementary perturbation orthogonal to
    /// the original gradient direction, scaled by historical variance.
    /// </summary>
    private Vector<T> CreateAugmentedGradient(Vector<T> grad)
    {
        if (_paramDim == 0) return new Vector<T>(0);
        var g = grad.Length == _paramDim ? grad : grad.GetSubVector(0, _paramDim);

        // Generate random noise
        var noiseTensor = new Tensor<T>(new[] { _paramDim });
        Engine.TensorNormalInPlace(noiseTensor, 0.0, 1.0, RandomGenerator.Next());
        var noise = noiseTensor.ToVector();

        // Gram-Schmidt: project out the gradient direction to get orthogonal component
        double gradNormSq = NumOps.ToDouble(Engine.DotProduct(g, g));
        if (gradNormSq > 1e-10)
        {
            double dotProduct = NumOps.ToDouble(Engine.DotProduct(noise, g));
            noise = Engine.Subtract(noise, Engine.Multiply(g, NumOps.FromDouble(dotProduct / gradNormSq)));
        }

        // Normalize the orthogonal component
        double noiseNorm = Math.Sqrt(NumOps.ToDouble(Engine.DotProduct(noise, noise))) + 1e-10;

        // Scale by augmentation strength and historical variance
        var eps = Vector<T>.CreateDefault(_paramDim, NumOps.FromDouble(1e-10));
        var std = Engine.Sqrt(Engine.Add(_gradVar, eps));
        var scaled = Engine.Multiply(Engine.Multiply(std, noise), NumOps.FromDouble(_algoOptions.AugmentationStrength / noiseNorm));
        return Engine.Add(g, scaled);
    }
}
