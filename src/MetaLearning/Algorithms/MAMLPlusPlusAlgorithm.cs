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
/// Implementation of MAML++ (How to Train Your MAML) for few-shot learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The input data type (e.g., Matrix&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <typeparam name="TOutput">The output data type (e.g., Vector&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <remarks>
/// <para>
/// MAML++ is a production-hardened MAML that addresses training instabilities through:
/// - Multi-Step Loss (MSL): Supervise every inner-loop step, not just the final one
/// - Per-Step Learning Rates (LSLR): Each adaptation step has its own learnable learning rate
/// - Derivative-Order Annealing: Gradually transition from first-order to second-order gradients
/// - Per-Step Batch Normalization: Separate BN statistics for each adaptation step
/// - Cosine Annealing: Learning rate schedule for the outer loop
/// </para>
/// <para><b>For Beginners:</b> MAML++ is the "industrial strength" version of MAML:
///
/// **Problems with vanilla MAML:**
/// 1. Training is unstable (loss can explode randomly)
/// 2. One learning rate doesn't work well for all adaptation steps
/// 3. Second-order gradients are noisy early in training
/// 4. Batch normalization statistics become stale during inner loop
///
/// **MAML++ solutions:**
/// 1. Multi-step loss: Check performance at EVERY step, not just the last
/// 2. Per-step learning rates: Each step gets its own rate, learned during training
/// 3. Derivative-order annealing: Start simple, gradually get more precise
/// 4. Per-step batch norm: Keep separate statistics for each step
///
/// **Analogy:** If MAML is a car, MAML++ adds:
/// - Anti-lock brakes (stability fixes)
/// - Cruise control (per-step learning rates)
/// - A GPS that updates gradually (derivative-order annealing)
/// - Multiple speedometers (per-step batch norm)
/// </para>
/// <para><b>Algorithm - MAML++:</b>
/// <code>
/// # Initialization
/// theta = model_parameters        # Meta-learned initialization
/// alpha = [lr] * K                # Per-step learning rates (learnable)
/// iteration = 0
///
/// # Meta-training
/// for each meta-iteration:
///     # Cosine annealing for outer learning rate
///     beta = cosine_anneal(beta_0, iteration, total_iterations)
///
///     for each task T_i in batch:
///         theta_i = copy(theta)
///         multi_step_loss = 0
///
///         # Inner loop with per-step rates and multi-step loss
///         for step k in range(K):
///             g = grad(compute_loss(theta_i, support_x, support_y), theta_i)
///             theta_i = theta_i - alpha[k] * g     # Per-step learning rate
///             # Multi-step loss: query loss after EVERY inner step
///             multi_step_loss += w_k * compute_loss(theta_i, query_x, query_y)
///
///         # Derivative-order annealing: second order backpropagates multi_step_loss through every
///         # inner update; first order treats d(theta_i)/d(theta) as the identity.
///
///     # Outer loop: Update theta AND alpha
///     theta = theta - beta * mean(grad(multi_step_loss, theta))
///     alpha = alpha - beta * mean(grad(multi_step_loss, alpha))
///     iteration += 1
/// </code>
/// </para>
/// <para>
/// Reference: Antoniou, A., Edwards, H., &amp; Storkey, A. (2019).
/// How to Train Your MAML. ICLR 2019.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("How to Train Your MAML",
    "https://arxiv.org/abs/1810.09502",
    Year = 2019,
    Authors = "Antreas Antoniou, Harrison Edwards, Amos Storkey")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class MAMLPlusPlusAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly MAMLPlusPlusOptions<T, TInput, TOutput> _mamlOptions;

    /// <summary>
    /// Per-step learning rates that are meta-learned during training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Each entry corresponds to one inner-loop adaptation step. These rates are
    /// initialized from InnerLearningRate and updated during the outer loop.
    /// </para>
    /// <para><b>For Beginners:</b> Each adaptation step gets its own learning rate.
    /// Early steps might use larger rates for coarse adjustments, while later steps
    /// use smaller rates for fine-tuning. These rates are learned automatically.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _perStepLearningRates;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.MAMLPlusPlus;

    /// <summary>
    /// Gets the current per-step learning rates.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Returns the learned learning rates for each adaptation step.
    /// You can inspect these after meta-training to see what the algorithm learned:
    /// typically early steps have larger rates and later steps have smaller rates.
    /// </para>
    /// </remarks>
    public Vector<T> PerStepLearningRates => _perStepLearningRates;

    /// <summary>
    /// Initializes a new instance of the MAML++ algorithm.
    /// </summary>
    /// <param name="options">Configuration options for MAML++.</param>
    /// <exception cref="ArgumentNullException">Thrown when options or MetaModel is null.</exception>
    /// <remarks>
    /// <para>
    /// The constructor initializes per-step learning rates from the base InnerLearningRate
    /// and sets up multi-step loss weights if not explicitly provided.
    /// </para>
    /// <para><b>For Beginners:</b> Creates a new MAML++ meta-learner. This sets up:
    /// - The model that will be meta-trained
    /// - Per-step learning rates (all starting at the same value)
    /// - Multi-step loss weights (how much to care about each adaptation step)
    /// </para>
    /// </remarks>
    public MAMLPlusPlusAlgorithm(MAMLPlusPlusOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer)
    {
        _mamlOptions = options;
        RequirePlainSgdInnerSteps(
            options.UsePerStepLearningRates || !options.UseFirstOrder,
            "meta-learned per-step inner learning rates or second-order meta-gradients");
        if (options.MultiStepLossWeights is { } weights && weights.Length != options.AdaptationSteps)
            throw new ArgumentException(
                $"MultiStepLossWeights needs one weight per adaptation step ({options.AdaptationSteps}), got {weights.Length}.",
                nameof(options));

        // Initialize per-step learning rates
        _perStepLearningRates = Engine.Fill(options.AdaptationSteps, NumOps.FromDouble(options.InnerLearningRate));
    }

    /// <summary>
    /// Performs one meta-training step with MAML++ enhancements.
    /// </summary>
    /// <param name="taskBatch">Batch of meta-learning tasks.</param>
    /// <returns>The average meta-loss across all tasks in the batch.</returns>
    /// <remarks>
    /// <para>
    /// Each meta-training step applies all MAML++ improvements:
    /// 1. Adapts each task using per-step learning rates
    /// 2. Computes multi-step loss (if enabled) supervising every inner step
    /// 3. Uses derivative-order annealing to select first-order or second-order gradients
    /// 4. Averages meta-gradients across the task batch
    /// 5. Updates initialization parameters with cosine-annealed outer learning rate
    /// 6. Updates per-step learning rates (LSLR)
    /// </para>
    /// <para><b>For Beginners:</b> This is the core training loop of MAML++:
    ///
    /// For each task in the batch:
    /// 1. Start from the meta-learned initialization
    /// 2. Adapt step-by-step, using different learning rates at each step
    /// 3. At each step, measure how well the model is doing (multi-step loss)
    /// 4. After all steps, also measure on the query set
    ///
    /// Then improve everything:
    /// - The starting parameters (initialization)
    /// - The learning rates for each step (LSLR)
    /// - Choose gradient accuracy based on training progress (annealing)
    /// </para>
    /// </remarks>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        var metaGradients = new List<Vector<T>>();
        var losses = new List<T>();

        var initParams = ParamModel.GetParameters();

        // Derivative-order annealing decides whether this iteration differentiates through the inner updates.
        bool useFirstOrder = ShouldUseFirstOrder();

        double effectiveOuterLR = ComputeCosineAnnealedLR();
        double[] stepRates = GetStepLearningRates();
        double[] queryWeights = GetQueryLossWeights();
        bool learnRates = _mamlOptions.UsePerStepLearningRates;
        var rateGradientSum = new double[stepRates.Length];
        var taskRateGradients = learnRates ? new double[stepRates.Length] : null;

        foreach (var task in taskBatch.Tasks)
        {
            // d/dθ₀ of Σ_i v_i L_query(θ_i) (MSL, Antoniou et al. 2019 §4) or of L_query(θ_K); second order
            // backpropagates through every inner update, first order treats each one as the identity. The same
            // reverse pass yields d/dα_i of that objective, so the step rates (LSLR) descend exactly the objective
            // and the training-mode gradients the initialisation does.
            var metaGrad = ComputeUnrolledMetaGradient(
                initParams, task, stepRates, queryWeights, !useFirstOrder, out T queryLoss, taskRateGradients);
            losses.Add(queryLoss);
            metaGradients.Add(ClipGradients(metaGrad));
            if (taskRateGradients is not null)
            {
                for (int step = 0; step < stepRates.Length; step++)
                    rateGradientSum[step] += taskRateGradients[step];
            }
        }

        // Restore and apply averaged meta-gradients
        ApplyOuterUpdate(initParams, metaGradients, effectiveOuterLR);

        // LSLR: alpha_i <- alpha_i - beta * dL/d(alpha_i), with the derivative taken at the pre-update initialisation
        // where the meta-loss was measured (Antoniou et al. 2019 update theta and alpha from the same loss).
        if (learnRates)
        {
            double numTasks = Math.Max(taskBatch.Tasks.Length, 1);
            // Rates beyond a lowered AdaptationSteps are kept as learned.
            double[] updated = Array.ConvertAll(_perStepLearningRates.ToArray(), NumOps.ToDouble);
            for (int step = 0; step < stepRates.Length; step++)
                updated[step] = UpdatedStepRate(stepRates[step], rateGradientSum[step] / numTasks, effectiveOuterLR);
            _perStepLearningRates = new Vector<T>(Array.ConvertAll(updated, NumOps.FromDouble));
        }

        return ComputeMean(losses);
    }

    /// <summary>
    /// The inner learning rate of each of the configured <c>AdaptationSteps</c>: the meta-learned per-step rates, or
    /// InnerLearningRate. Both <see cref="MetaTrain"/> and <see cref="Adapt"/> read the rates here.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// AdaptationSteps was raised after construction beyond the number of learned per-step rates.
    /// </exception>
    private double[] GetStepLearningRates()
    {
        int steps = _mamlOptions.AdaptationSteps;
        if (steps < 1)
            throw new InvalidOperationException($"AdaptationSteps must be at least 1, got {steps}.");
        if (!_mamlOptions.UsePerStepLearningRates)
            return Enumerable.Repeat(_mamlOptions.InnerLearningRate, steps).ToArray();

        if (steps > _perStepLearningRates.Length)
            throw new InvalidOperationException(
                $"AdaptationSteps ({steps}) exceeds the {_perStepLearningRates.Length} per-step learning rates learned " +
                "for this learner; it can be lowered after construction but not raised.");

        return Array.ConvertAll(_perStepLearningRates.ToArray(), NumOps.ToDouble).Take(steps).ToArray();
    }

    /// <summary>
    /// The weight of the query loss after each inner step (index i − 1 for θ_i): the multi-step loss weights when
    /// UseMultiStepLoss is on, otherwise all weight on the final step.
    /// </summary>
    private double[] GetQueryLossWeights()
    {
        int steps = _mamlOptions.AdaptationSteps;
        var weights = new double[steps];
        if (!_mamlOptions.UseMultiStepLoss)
        {
            weights[steps - 1] = 1.0;
            return weights;
        }

        if (_mamlOptions.MultiStepLossWeights is { } custom)
        {
            if (custom.Length != steps)
                throw new InvalidOperationException(
                    $"MultiStepLossWeights needs one weight per adaptation step ({steps}), got {custom.Length}.");
            return (double[])custom.Clone();
        }

        return Enumerable.Repeat(1.0 / steps, steps).ToArray();
    }

    /// <summary>
    /// alpha - outerLR * dL/d(alpha), clamped to [1e-6, 1.0] for stability (NaN passes through).
    /// </summary>
    private static double UpdatedStepRate(double current, double gradient, double outerLR)
    {
        double newLR = current - outerLR * gradient;
        if (newLR > 1.0) newLR = 1.0;
        if (newLR < 1e-6) newLR = 1e-6;
        return newLR;
    }

    /// <summary>
    /// Adapts the meta-learned model to a new task using MAML++ per-step learning rates.
    /// </summary>
    /// <param name="task">The task to adapt to.</param>
    /// <returns>An adapted model specialized for the given task.</returns>
    /// <remarks>
    /// <para>
    /// Adaptation uses the learned per-step learning rates for each gradient step.
    /// This applies the MAML++ initialization with the meta-learned step sizes for
    /// optimal adaptation.
    /// </para>
    /// <para><b>For Beginners:</b> When you have a new task:
    /// 1. Start from the meta-learned initialization (a good starting point)
    /// 2. Take several gradient steps, each with its own learned learning rate
    /// 3. The per-step rates were learned during meta-training to be optimal
    /// 4. Return the adapted model, ready for predictions
    /// </para>
    /// </remarks>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        var initParams = ParamModel.GetParameters();
        var adaptedParams = initParams.Clone();

        double[] stepRates = GetStepLearningRates();

        try
        {
            ParamModel.SetParameters(adaptedParams);

            // Inner loop with per-step learning rates
            for (int step = 0; step < stepRates.Length; step++)
            {
                var gradients = ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput);
                gradients = ClipGradients(gradients);
                adaptedParams = ApplyInnerGradients(adaptedParams, gradients, stepRates[step], step == 0);
                ParamModel.SetParameters(adaptedParams);
            }
        }
        finally
        {
            ParamModel.SetParameters(initParams); // Restore base parameters
        }

        return new MAMLPlusPlusModel<T, TInput, TOutput>(MetaModel, adaptedParams);
    }

    /// <summary>
    /// Determines whether to use first-order gradients based on derivative-order annealing.
    /// </summary>
    /// <returns>True if first-order gradients should be used for this iteration.</returns>
    /// <remarks>
    /// <para>
    /// Derivative-order annealing linearly transitions from first-order to second-order
    /// over AnnealingIterations. Before reaching the annealing threshold, first-order
    /// is always used. After, second-order is used (unless UseFirstOrder is globally set).
    /// </para>
    /// <para><b>For Beginners:</b> This decides whether to use simple or complex gradients:
    /// - Early in training: Always use simple gradients (stable but approximate)
    /// - After enough iterations: Switch to complex gradients (precise but potentially unstable)
    /// - The transition is gradual, preventing sudden instability
    /// </para>
    /// </remarks>
    private bool ShouldUseFirstOrder()
    {
        if (_mamlOptions.UseFirstOrder) return true;

        if (!_mamlOptions.UseDerivativeOrderAnnealing) return false;

        // Linear annealing: probability of using second-order increases over time
        double annealProgress = Math.Min(1.0, (double)_currentIteration / _mamlOptions.AnnealingIterations);
        return RandomGenerator.NextDouble() > annealProgress;
    }

    /// <summary>
    /// Computes the cosine-annealed outer learning rate for the current iteration.
    /// </summary>
    /// <returns>The effective outer learning rate.</returns>
    /// <remarks>
    /// <para>
    /// Cosine annealing smoothly decreases the learning rate following a cosine curve,
    /// starting from OuterLearningRate and decreasing to OuterLearningRate * CosineAnnealingMinRatio.
    /// </para>
    /// <para><b>For Beginners:</b> The outer learning rate decreases smoothly during training:
    /// - Starts at OuterLearningRate (e.g., 0.001)
    /// - Follows a cosine curve downward
    /// - Ends at OuterLearningRate * MinRatio (e.g., 0.001 * 0.01 = 0.00001)
    /// This helps training converge to a better solution.
    /// </para>
    /// </remarks>
    private double ComputeCosineAnnealedLR()
    {
        double progress = (double)_currentIteration / Math.Max(_mamlOptions.NumMetaIterations, 1);
        double minLR = _mamlOptions.OuterLearningRate * _mamlOptions.CosineAnnealingMinRatio;
        double cosineDecay = 0.5 * (1.0 + Math.Cos(Math.PI * progress));
        return minLR + (_mamlOptions.OuterLearningRate - minLR) * cosineDecay;
    }

    /// <summary>
    /// Gets the multi-step loss weights for each adaptation step plus the final query step.
    /// </summary>
    /// <returns>Array of weights with length AdaptationSteps + 1.</returns>
    /// <remarks>
    /// <para>
    /// Returns custom weights if specified in options, otherwise returns uniform weights.
    /// The last weight corresponds to the final query set loss.
    /// </para>
    /// <para><b>For Beginners:</b> Returns how much to weight the loss at each adaptation step.
    /// With 5 steps and uniform weights, each step contributes equally. Custom weights let you
    /// emphasize later steps (which should be more adapted) over earlier ones.
    /// </para>
    /// </remarks>
    private double[] GetMultiStepWeights()
    {
        int totalSteps = _mamlOptions.AdaptationSteps + 1; // +1 for query loss

        if (_mamlOptions.MultiStepLossWeights != null &&
            _mamlOptions.MultiStepLossWeights.Length == totalSteps)
        {
            return _mamlOptions.MultiStepLossWeights;
        }

        // Default: uniform weights
        var weights = new double[totalSteps];
        double weight = 1.0 / totalSteps;
        for (int i = 0; i < totalSteps; i++)
        {
            weights[i] = weight;
        }

        return weights;
    }

}

/// <summary>
/// Adapted model wrapper for MAML++ inference.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> After MAML++ adapts a model to a specific task, this wrapper
/// holds the adapted parameters. Use it to make predictions on that task.
/// </para>
/// </remarks>
internal class MAMLPlusPlusModel<T, TInput, TOutput> : IModel<TInput, TOutput, ModelMetadata<T>>
{
    private readonly IFullModel<T, TInput, TOutput> _model;
    private readonly Vector<T> _adaptedParams;

    /// <inheritdoc/>
    public ModelMetadata<T> Metadata { get; } = new ModelMetadata<T>();

    /// <summary>
    /// Creates a new MAML++ adapted model.
    /// </summary>
    /// <param name="model">The base model architecture.</param>
    /// <param name="adaptedParams">Task-adapted parameters.</param>
    public MAMLPlusPlusModel(IFullModel<T, TInput, TOutput> model, Vector<T> adaptedParams)
    {
        // Predict pushes the adapted parameters into this model, so it is a copy: holding the meta-learner's
        // MetaModel would let every prediction overwrite the meta-model.
        _model = (model ?? throw new ArgumentNullException(nameof(model))).Clone();
        _adaptedParams = adaptedParams;
    }

    /// <inheritdoc/>
    public TOutput Predict(TInput input)
    {
        InterfaceGuard.Parameterizable(_model).SetParameters(_adaptedParams);
        return _model.Predict(input);
    }

    /// <summary>
    /// Training is not supported on adapted models. Use MAML++ MetaTrain for further training.
    /// </summary>
    public void Train(TInput inputs, TOutput targets) =>
        throw new NotSupportedException("Adapted meta-learning models do not support direct training. Use the meta-learning algorithm's MetaTrain method instead.");

    /// <inheritdoc/>
    public ModelMetadata<T> GetModelMetadata() => Metadata;
}
