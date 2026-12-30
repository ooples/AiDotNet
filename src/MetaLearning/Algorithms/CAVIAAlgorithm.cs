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
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;
using AiDotNet.Data.Structures;
using AiDotNet.NeuralNetworks;
using AiDotNet.Training;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of CAVIA (Fast Context Adaptation via Meta-Learning) for few-shot learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The input data type (e.g., Matrix&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <typeparam name="TOutput">The output data type (e.g., Vector&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <remarks>
/// <para>
/// CAVIA separates model parameters into shared body parameters and task-specific context
/// parameters. Only the small context vector is adapted during the inner loop, making CAVIA
/// significantly faster than full MAML while achieving comparable performance.
/// </para>
/// <para><b>For Beginners:</b> CAVIA is a smarter version of MAML that adapts faster:
///
/// **How it works:**
/// 1. The model has two kinds of parameters:
///    - Body parameters (shared across all tasks) - these are the model's "core skills"
///    - Context parameters (adapted per task) - these are task-specific adjustments
/// 2. For a new task, only context parameters are updated (much faster!)
/// 3. The body parameters improve over time across all tasks
/// 4. Context is a small vector concatenated with/added to the input
///
/// **Simple example:**
/// - Body params: How to recognize shapes, edges, textures (shared knowledge)
/// - Context params: "Right now I'm looking at animals" vs "Right now I'm looking at vehicles"
/// - For each new task, only adjust what kind of thing you're looking at
/// - Your fundamental perception skills stay the same
///
/// **Why it's better than MAML:**
/// - MAML adapts ALL parameters (expensive, O(P) where P = total params)
/// - CAVIA adapts only context (cheap, O(C) where C = context_dim, C &lt;&lt; P)
/// - Less prone to meta-overfitting (fewer adapted parameters)
/// - Mathematically cleaner separation of shared vs. task-specific knowledge
/// </para>
/// <para><b>Algorithm - CAVIA:</b>
/// <code>
/// # Initialization
/// phi = model_parameters          # Shared body parameters
/// psi_dim = context_dimension     # Size of context vector (e.g., 100)
///
/// # Meta-training
/// for each meta-iteration:
///     for each task T_i in batch:
///         # Initialize fresh context for this task
///         psi_i = zeros(psi_dim)
///
///         # Inner loop: Adapt context only
///         for step in range(K):
///             x_augmented = inject_context(support_x, psi_i)
///             loss = model(x_augmented; phi) vs support_y
///             psi_i = psi_i - alpha * grad(loss, psi_i)  # Only update context!
///
///         # Evaluate on query set with adapted context
///         q_augmented = inject_context(query_x, psi_i)
///         meta_loss_i = model(q_augmented; phi) vs query_y
///
///     # Outer loop: Update body parameters
///     phi = phi - beta * mean(grad(meta_loss, phi))  # Update body only!
/// </code>
/// </para>
/// <para><b>Key Insights:</b>
///
/// 1. **Separation of Concerns**: Body parameters capture shared structure across tasks,
///    while context parameters capture task-specific information.
///
/// 2. **Efficient Adaptation**: Only adapting the small context vector means the inner
///    loop is O(context_dim) instead of O(total_params), typically 100x-1000x cheaper.
///
/// 3. **Reduced Meta-Overfitting**: Fewer adapted parameters means less risk of overfitting
///    the meta-learner to the training tasks.
///
/// 4. **Interpretable Context**: The context vector provides a low-dimensional representation
///    of what makes each task unique.
/// </para>
/// <para>
/// Reference: Zintgraf, L. M., Shiarli, K., Kurin, V., Hofmann, K., &amp; Whiteson, S. (2019).
/// Fast Context Adaptation via Meta-Learning. ICML 2019.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Fast Context Adaptation via Meta-Learning",
    "https://arxiv.org/abs/1810.03642",
    Year = 2019,
    Authors = "Luisa M. Zintgraf, Kyriacos Shiarli, Vitaly Kurin, et al.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class CAVIAAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{
    private readonly CAVIAOptions<T, TInput, TOutput> _caviaOptions;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _caviaOptions;

    /// <summary>
    /// Initializes a new instance of the CAVIAAlgorithm class.
    /// </summary>
    /// <param name="options">The configuration options for CAVIA.</param>
    /// <exception cref="ArgumentNullException">Thrown when options or required components are null.</exception>
    /// <exception cref="ArgumentException">Thrown when configuration validation fails.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a CAVIA model ready for few-shot learning.
    ///
    /// <b>What CAVIA needs:</b>
    /// - <b>MetaModel:</b> Neural network whose input dimension accounts for the context
    ///   (input_dim + context_dim when using Concatenation mode)
    /// - <b>ContextDimension:</b> Size of the task-specific context vector (default 100)
    /// - <b>AdaptationSteps:</b> Number of context updates per task (default 5)
    ///
    /// <b>Important:</b> When using Concatenation mode, your model's input layer
    /// must accept (original_input_dim + context_dim) features.
    /// </para>
    /// </remarks>
    public CAVIAAlgorithm(CAVIAOptions<T, TInput, TOutput> options)
        : base(
            options?.MetaModel ?? throw new ArgumentNullException(nameof(options), "MetaModel must be set in options."),
            options.LossFunction ?? options.MetaModel.DefaultLossFunction,
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.InnerAndOuter)
    {
        _caviaOptions = options;
        RequirePlainSgdInnerSteps(!options.UseFirstOrder, "second-order meta-gradients through the context updates");

        // Validate configuration
        if (!_caviaOptions.IsValid())
        {
            throw new ArgumentException("CAVIA configuration is invalid. Check all parameters.", nameof(options));
        }
    }

    /// <summary>
    /// Gets the algorithm type identifier for this meta-learner.
    /// </summary>
    /// <value>Returns <see cref="MetaLearningAlgorithmType.CAVIA"/>.</value>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.CAVIA;

    /// <summary>
    /// Performs one meta-training step using CAVIA's context adaptation strategy.
    /// </summary>
    /// <param name="taskBatch">A batch of tasks to meta-train on.</param>
    /// <returns>The average meta-loss across all tasks in the batch.</returns>
    /// <exception cref="ArgumentException">Thrown when the task batch is null or empty.</exception>
    /// <remarks>
    /// <para>
    /// CAVIA meta-training differs from MAML in that the inner loop only adapts context
    /// parameters while the outer loop updates the model's body parameters:
    /// </para>
    /// <para>
    /// <b>For each task in the batch:</b>
    /// 1. Initialize context parameters to the configured initial value (typically zeros)
    /// 2. Inner loop: Adapt context by gradient descent on support set (body frozen)
    /// 3. Augment query inputs with the adapted context
    /// 4. Compute meta-loss on the augmented query set
    /// 5. Compute gradients w.r.t. body parameters
    /// </para>
    /// <para>
    /// <b>Meta-update:</b>
    /// Average body gradients across all tasks and update shared model parameters.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Each call improves both the shared model (body) and
    /// the model's ability to quickly adapt its context for new tasks.
    /// The returned loss should decrease over training iterations.
    /// </para>
    /// </remarks>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch == null || taskBatch.BatchSize == 0)
        {
            throw new ArgumentException("Task batch cannot be null or empty.", nameof(taskBatch));
        }

        T totalLoss = NumOps.Zero;
        Vector<T>? accumulatedBodyGradients = null;

        foreach (var task in taskBatch.Tasks)
        {
            // Step 1-2: fresh context, adapted on the support set; every context on the way is kept for the
            // second-order backward pass.
            var (contexts, supportDraws) = AdaptContextTrajectory(CreateInitialContext(), task.SupportInput, task.SupportOutput);
            var context = contexts[contexts.Count - 1];

            // Step 3: Compute meta-loss on query set with adapted context
            var augmentedQueryInput = AugmentInput(task.QueryInput, context);
            var queryPredictions = MetaModel.Predict(augmentedQueryInput);
            T metaLoss = ComputeLossFromOutput(queryPredictions, task.QueryOutput);
            totalLoss = NumOps.Add(totalLoss, metaLoss);

            // Step 4: Gradient w.r.t. body parameters. First order treats the adapted context as a constant;
            // second order (Zintgraf et al. 2019, Alg. 1) adds the path through the context updates.
            // The query gradient is taken of the training objective (dropout on); its draw is kept so the context
            // adjoint of the second-order path differentiates the same objective.
            Vector<T> bodyGradients;
            CompiledStepRandom<T>.CaptureScope queryDraw;
            using (var capture = CompiledStepRandom<T>.CaptureDraws())
            {
                bodyGradients = InTrainingMode(() => ComputeGradients(MetaModel, augmentedQueryInput, task.QueryOutput));
                queryDraw = capture.Detached();
            }

            if (!_caviaOptions.UseFirstOrder)
            {
                bodyGradients = Engine.Add(bodyGradients, ContextPathGradient(contexts, supportDraws, queryDraw, task));
            }

            // Accumulate body gradients
            if (accumulatedBodyGradients == null)
            {
                accumulatedBodyGradients = bodyGradients;
            }
            else
            {
                accumulatedBodyGradients = Engine.Add(accumulatedBodyGradients, bodyGradients);
            }
        }

        if (accumulatedBodyGradients != null)
        {
            // Average body gradients
            T batchSizeT = NumOps.FromDouble(taskBatch.BatchSize);
            accumulatedBodyGradients = Engine.Divide(accumulatedBodyGradients, batchSizeT);

            // Apply gradient clipping if configured
            if (_caviaOptions.GradientClipThreshold.HasValue && _caviaOptions.GradientClipThreshold.Value > 0)
            {
                accumulatedBodyGradients = ClipGradients(accumulatedBodyGradients, _caviaOptions.GradientClipThreshold.Value);
            }

            // Update body (model) parameters
            var currentParams = InterfaceGuard.Parameterizable(MetaModel).GetParameters();
            var updatedParams = ApplyOuterGradients(currentParams, accumulatedBodyGradients, _caviaOptions.OuterLearningRate);
            InterfaceGuard.Parameterizable(MetaModel).SetParameters(updatedParams);
        }

        // Return average meta-loss
        return NumOps.Divide(totalLoss, NumOps.FromDouble(taskBatch.BatchSize));
    }

    /// <summary>
    /// Adapts to a new task by learning task-specific context parameters.
    /// </summary>
    /// <param name="task">The new task containing support set examples.</param>
    /// <returns>A <see cref="CAVIAModel{T, TInput, TOutput}"/> that uses the adapted context for predictions.</returns>
    /// <exception cref="ArgumentNullException">Thrown when task is null.</exception>
    /// <remarks>
    /// <para>
    /// This is where CAVIA's efficiency shines - adaptation involves only updating the small
    /// context vector, not the entire model. The process is:
    /// </para>
    /// <para>
    /// 1. Initialize context to zeros (or configured initial value)
    /// 2. Perform K gradient steps on the support set, updating only context
    /// 3. Return a model that uses the adapted context + frozen body for inference
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> When you have a new task with a few labeled examples:
    /// 1. Call this method with the support set
    /// 2. Get back a model customized for this specific task
    /// 3. Use the returned model to classify new examples
    ///
    /// The adaptation is very fast because only the context vector changes!
    /// </para>
    /// </remarks>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null)
        {
            throw new ArgumentNullException(nameof(task));
        }

        // Initialize fresh context
        var context = CreateInitialContext();

        // Adapt context on support set
        context = AdaptContext(context, task.SupportInput, task.SupportOutput);

        // Return a model that uses adapted context for inference
        return new CAVIAModel<T, TInput, TOutput>(
            MetaModel,
            context,
            _caviaOptions);
    }

    /// <summary>
    /// Creates the initial context vector with the configured initial value.
    /// </summary>
    /// <returns>A context vector of dimension ContextDimension * NumContextVectors,
    /// initialized to the configured initial value (default: zeros).</returns>
    /// <remarks>
    /// <para>
    /// The initial context is the starting point for task-specific adaptation. In the original
    /// CAVIA paper, context is initialized to zeros so the model starts from a neutral state.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Think of the context as a blank notepad before starting a new task.
    /// Each task fills in the notepad differently during adaptation. Starting from zeros means
    /// no assumptions about the task. If you set a non-zero initial value, the model starts
    /// with some prior belief about the task (useful when tasks share a common baseline).
    /// </para>
    /// </remarks>
    private Vector<T> CreateInitialContext()
    {
        int totalContextSize = _caviaOptions.ContextDimension * _caviaOptions.NumContextVectors;
        if (Math.Abs(_caviaOptions.ContextInitValue) > 1e-15)
        {
            return Engine.Fill(totalContextSize, NumOps.FromDouble(_caviaOptions.ContextInitValue));
        }

        return new Vector<T>(totalContextSize);
    }

    /// <summary>
    /// Adapts the context vector using gradient descent on the support set.
    /// </summary>
    /// <param name="context">The current context vector.</param>
    /// <param name="supportInput">Support set inputs.</param>
    /// <param name="supportOutput">Support set outputs (labels).</param>
    /// <returns>The adapted context vector after K gradient steps.</returns>
    /// <remarks>
    /// <para>
    /// This is CAVIA's inner loop - the core of task-specific adaptation. Unlike MAML which
    /// updates all model parameters, CAVIA only updates the small context vector:
    /// </para>
    /// <para>
    /// <b>For each adaptation step:</b>
    /// 1. Augment support inputs with current context (inject task information)
    /// 2. Forward pass through the frozen body model (body params don't change)
    /// 3. Compute loss between predictions and support labels
    /// 4. Compute gradient of loss w.r.t. context parameters only (not body parameters)
    /// 5. Update context using gradient descent: psi = psi - alpha * grad
    /// 6. Optionally apply L2 regularization to prevent context from growing too large
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is like fine-tuning a dial instead of rebuilding the whole machine.
    /// The model's core abilities (body) stay frozen - only the task-specific "dial" (context) turns.
    ///
    /// **Example with 5 adaptation steps:**
    /// - Step 1: Context = [0, 0, 0] -> Loss = 2.3 (random guessing)
    /// - Step 2: Context = [0.1, -0.2, 0.05] -> Loss = 1.8 (starting to learn task)
    /// - Step 3: Context = [0.15, -0.3, 0.1] -> Loss = 1.2 (getting better)
    /// - Step 4: Context = [0.2, -0.35, 0.12] -> Loss = 0.8 (good adaptation)
    /// - Step 5: Context = [0.22, -0.38, 0.13] -> Loss = 0.6 (well adapted!)
    ///
    /// Because the context vector is small (e.g., 100 dimensions vs. millions of body params),
    /// this adaptation is extremely fast.
    /// </para>
    /// </remarks>
    private Vector<T> AdaptContext(Vector<T> context, TInput supportInput, TOutput supportOutput)
    {
        var (trajectory, _) = AdaptContextTrajectory(context, supportInput, supportOutput);
        return trajectory[trajectory.Count - 1];
    }

    /// <summary>
    /// Runs the context inner loop and returns every context on the way, φ₀, φ₁, …, φ_K, with the random draw
    /// (dropout masks) of each step's support objective.
    /// </summary>
    /// <remarks>
    /// Step k descends the training objective of the support set (the forward <c>ComputeGradients</c>
    /// differentiates, dropout included) under one draw: every finite-difference probe of its context gradient
    /// replays that draw, so the difference measures the context and not two different masks. The second-order
    /// backward pass replays the same draw for step k's mixed derivative.
    /// </remarks>
    private (List<Vector<T>> Contexts, List<CompiledStepRandom<T>.CaptureScope> Draws) AdaptContextTrajectory(
        Vector<T> context, TInput supportInput, TOutput supportOutput)
    {
        var trajectory = new List<Vector<T>>(_caviaOptions.AdaptationSteps + 1) { context };
        var draws = new List<CompiledStepRandom<T>.CaptureScope>(_caviaOptions.AdaptationSteps);
        for (int step = 0; step < _caviaOptions.AdaptationSteps; step++)
        {
            var draw = DrawObjectiveRandomness(AugmentInput(supportInput, context), supportOutput);
            draws.Add(draw);
            var contextGradients = SupportContextGradient(context, supportInput, supportOutput, draw);

            // Update context: psi = psi - alpha * grad (or the supplied inner optimizer's step)
            context = ApplyInnerGradients(context, contextGradients, _caviaOptions.InnerLearningRate, step == 0);
            trajectory.Add(context);
        }

        return (trajectory, draws);
    }

    /// <summary>
    /// Runs one evaluation of the training objective on <paramref name="input"/> and returns its random draw (the
    /// dropout masks' step counters and any per-step samples), for later evaluations to replay.
    /// </summary>
    private CompiledStepRandom<T>.CaptureScope DrawObjectiveRandomness(TInput input, TOutput expectedOutput)
    {
        EnsureStochasticLayersSeeded();
        using var capture = CompiledStepRandom<T>.CaptureDraws();
        _ = WithBuffersRestored(() => TrainingObjectiveLoss(input, expectedOutput));
        return capture.Detached();
    }

    /// <summary>
    /// Gives every unseeded stochastic layer of a neural-network body a seed from this learner's generator. An
    /// unseeded dropout layer draws its mask from a process-wide source, which a replayed step counter cannot
    /// reproduce; seeded, its mask is a function of the seed and the counter, and replaying the counter replays it.
    /// </summary>
    private void EnsureStochasticLayersSeeded()
    {
        if (MetaModel is not NeuralNetworkBase<T> network)
        {
            return;
        }

        foreach (var layer in network.CollectStochasticLayers())
        {
            if (layer.RandomSeed is null && layer.StochasticFallbackSeed is null)
            {
                layer.StochasticFallbackSeed = RandomGenerator.Next(1, int.MaxValue);
            }
        }
    }

    /// <summary>
    /// Runs <paramref name="evaluate"/> with a neural-network body in training mode (dropout on), the mode its
    /// <c>ComputeGradients</c> differentiates, and restores the body's mode afterwards.
    /// </summary>
    private TResult InTrainingMode<TResult>(Func<TResult> evaluate)
    {
        if (MetaModel is not NeuralNetworkBase<T> network)
        {
            return evaluate();
        }

        bool wasTraining = network.IsTrainingMode;
        if (!wasTraining) network.SetTrainingMode(true);
        try
        {
            return evaluate();
        }
        finally
        {
            if (network.IsTrainingMode != wasTraining) network.SetTrainingMode(wasTraining);
        }
    }

    /// <summary>
    /// Runs a numerical probe of the body (a finite-difference evaluation or a draw-capturing warm-up) and puts the
    /// body's registered buffers back afterwards. The probe runs the training objective in training mode, so batch
    /// normalization updates its running statistics on every evaluation; those updates belong to no real training
    /// step and would otherwise leave the statistics inference reads (of the adapted model and the shared body) moved
    /// by each perturbation.
    /// </summary>
    private TResult WithBuffersRestored<TResult>(Func<TResult> probe)
    {
        if (MetaModel is not NeuralNetworkBase<T> network)
        {
            return probe();
        }

        var buffers = network.CollectRegisteredBuffers();
        if (buffers.Count == 0)
        {
            return probe();
        }

        var saved = TensorCheckpoint<T>.Capture(buffers);
        try
        {
            return probe();
        }
        finally
        {
            TensorCheckpoint<T>.Restore(buffers, saved);
        }
    }

    /// <summary>
    /// The objective <c>ComputeGradients</c> differentiates, as a number: for a neural-network body its training
    /// objective (training forward, dropout on); for any other model the loss of its prediction.
    /// </summary>
    private double TrainingObjectiveLoss(TInput input, TOutput expectedOutput)
    {
        var alignedExpected = AlignTargetsForLoss(MetaModel, input, expectedOutput, LossFunction);
        if (MetaModel is NeuralNetworkBase<T> network && input is Tensor<T> inputTensor && alignedExpected is Tensor<T> target)
        {
            // A support step consumes a dropout draw. Its finite differences replay that
            // draw, just like the analytical body gradient. The side-effect-free evaluator
            // only peeks at the counter and never records it in the capture scope.
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            return InTrainingMode(() =>
            {
                var objective = network.BuildTrainingObjective(inputTensor, target, LossFunction);
                return objective.Length > 0 ? NumOps.ToDouble(objective[0]) : 0.0;
            });
        }

        return NumOps.ToDouble(ComputeLossFromOutput(MetaModel.Predict(input), expectedOutput));
    }

    /// <summary>
    /// The gradient the inner loop steps along: ∇_φ L_support(θ, φ) under <paramref name="draw"/>, plus the L2
    /// context penalty when enabled.
    /// </summary>
    private Vector<T> SupportContextGradient(Vector<T> context, TInput supportInput, TOutput supportOutput,
        CompiledStepRandom<T>.CaptureScope draw)
    {
        var gradients = ComputeContextGradients(context, supportInput, supportOutput, draw);
        if (_caviaOptions.UseContextRegularization)
        {
            gradients = Engine.Add(gradients, ScaleVector(context, _caviaOptions.ContextRegularizationStrength));
        }

        return gradients;
    }

    /// <summary>
    /// The part of dL_query(θ, φ_K(θ))/dθ that flows through the context updates φ_{k+1} = φ_k − α G(θ, φ_k).
    /// </summary>
    /// <param name="contexts">The inner trajectory φ₀ … φ_K.</param>
    /// <param name="task">The task whose support set drove the inner loop.</param>
    /// <returns>(dφ_K/dθ)ᵀ ∇_φ L_query(θ, φ_K).</returns>
    /// <remarks>
    /// Reverse-mode accumulation with the context adjoint μ = ∂L/∂φ_{k+1}: each step contributes
    /// −α (∂²L_support/∂θ∂φ) μ to the body gradient and maps μ to (I − α ∂G/∂φ) μ. Both mixed products are central
    /// differences of the support gradients along μ: the body part of the model's analytic gradient and the
    /// context gradient. This is what autograd with <c>create_graph=True</c> computes. Step k's probes replay the
    /// draw (dropout masks) step k adapted under, so the plus and minus probes of each difference, and the context
    /// gradient they differentiate, are one training objective; the adjoint replays the query gradient's draw.
    /// </remarks>
    private Vector<T> ContextPathGradient(List<Vector<T>> contexts, List<CompiledStepRandom<T>.CaptureScope> supportDraws,
        CompiledStepRandom<T>.CaptureScope queryDraw, IMetaLearningTask<T, TInput, TOutput> task)
    {
        int steps = contexts.Count - 1;
        double alpha = _caviaOptions.InnerLearningRate;
        double relative = typeof(T) == typeof(double) ? 1e-4 : 1e-2;
        var correction = new Vector<T>(checked((int)ParamModel.ParameterCount));
        var adjoint = ComputeContextGradients(contexts[steps], task.QueryInput, task.QueryOutput, queryDraw);

        for (int k = steps - 1; k >= 0; k--)
        {
            double adjointNorm = Math.Sqrt(L2NormSquared(adjoint));
            if (!(adjointNorm > 0) || double.IsInfinity(adjointNorm))
            {
                break;
            }

            double epsilon = relative * (1.0 + Math.Sqrt(L2NormSquared(contexts[k]))) / adjointNorm;
            var offset = ScaleVector(adjoint, epsilon);
            var plus = Engine.Add(contexts[k], offset);
            var minus = Engine.Subtract(contexts[k], offset);

            var draw = supportDraws[k];
            var bodyPlus = BodyGradient(AugmentInput(task.SupportInput, plus), task.SupportOutput, draw);
            var bodyMinus = BodyGradient(AugmentInput(task.SupportInput, minus), task.SupportOutput, draw);
            correction = Engine.Subtract(
                correction, ScaleVector(Engine.Subtract(bodyPlus, bodyMinus), alpha / (2.0 * epsilon)));

            if (k > 0)
            {
                var contextPlus = SupportContextGradient(plus, task.SupportInput, task.SupportOutput, draw);
                var contextMinus = SupportContextGradient(minus, task.SupportInput, task.SupportOutput, draw);
                var curvature = ScaleVector(Engine.Subtract(contextPlus, contextMinus), 1.0 / (2.0 * epsilon));
                adjoint = Engine.Subtract(adjoint, ScaleVector(curvature, alpha));
            }
        }

        return correction;
    }

    /// <summary>The body gradient of the training objective under <paramref name="draw"/>.</summary>
    private Vector<T> BodyGradient(TInput input, TOutput expectedOutput, CompiledStepRandom<T>.CaptureScope draw)
    {
        using var replay = CompiledStepRandom<T>.ReplayDraws(draw);
        return WithBuffersRestored(() => InTrainingMode(() => ComputeGradients(MetaModel, input, expectedOutput)));
    }

    /// <summary>
    /// Computes gradients of the loss with respect to context parameters using finite differences.
    /// </summary>
    /// <param name="context">The current context vector.</param>
    /// <param name="input">Input data to evaluate on.</param>
    /// <param name="expectedOutput">Expected output (labels).</param>
    /// <returns>Gradient vector with respect to each context parameter.</returns>
    /// <remarks>
    /// <para>
    /// Since context parameters are separate from the model's internal parameters,
    /// we compute their gradients using central finite differences:
    /// <c>d(loss)/d(psi_i) = (L(psi + eps_i) - L(psi - eps_i)) / (2 eps)</c>
    /// where eps_i is a small perturbation in the i-th context dimension.
    /// </para>
    /// <para>
    /// This is efficient because the context vector is small (typically 32-256 dimensions),
    /// so we only need 2 * context_dim forward passes per gradient computation.
    /// For a context of size 100, that's 200 forward passes - much cheaper than backpropagating
    /// through the entire model.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> To figure out how to adjust each context dimension, we use a simple trick:
    ///
    /// 1. Measure the loss with the current context (baseline)
    /// 2. For each context dimension:
    ///    a. Slightly increase that dimension (by a tiny amount epsilon)
    ///    b. Measure the loss again
    ///    c. If loss went up, this dimension should decrease (positive gradient)
    ///    d. If loss went down, this dimension should increase (negative gradient)
    /// 3. The gradient tells us which direction to move each dimension to reduce loss
    ///
    /// This is called "finite differences" and works like experimentally nudging each dial
    /// to see which way makes things better.
    /// </para>
    /// </remarks>
    private Vector<T> ComputeContextGradients(Vector<T> context, TInput input, TOutput expectedOutput,
        CompiledStepRandom<T>.CaptureScope draw)
    {
        double epsilon = typeof(T) == typeof(double) ? 1e-5 : 1e-3;
        double[] values = Array.ConvertAll(context.ToArray(), NumOps.ToDouble);
        var gradients = new double[values.Length];

        // Central differences: error O(eps^2), exact (up to rounding) for losses quadratic in the context.
        for (int i = 0; i < values.Length; i++)
        {
            double original = values[i];
            values[i] = original + epsilon;
            double lossPlus = ContextLoss(values, input, expectedOutput, draw);
            values[i] = original - epsilon;
            double lossMinus = ContextLoss(values, input, expectedOutput, draw);
            values[i] = original;
            gradients[i] = (lossPlus - lossMinus) / (2.0 * epsilon);
        }

        return new Vector<T>(Array.ConvertAll(gradients, NumOps.FromDouble));
    }

    /// <summary>
    /// The training objective of the body model on <paramref name="input"/> augmented with <paramref name="context"/>,
    /// under <paramref name="draw"/>'s dropout masks.
    /// </summary>
    private double ContextLoss(double[] context, TInput input, TOutput expectedOutput, CompiledStepRandom<T>.CaptureScope draw)
    {
        var contextVector = new Vector<T>(Array.ConvertAll(context, NumOps.FromDouble));
        using var replay = CompiledStepRandom<T>.ReplayDraws(draw);
        return WithBuffersRestored(() => TrainingObjectiveLoss(AugmentInput(input, contextVector), expectedOutput));
    }

    /// <summary>
    /// Augments the input by injecting the context vector according to the configured injection mode.
    /// </summary>
    /// <param name="input">The original input.</param>
    /// <param name="context">The context vector to inject.</param>
    /// <returns>The augmented input with context information.</returns>
    /// <remarks>
    /// <para>
    /// This is the mechanism that makes CAVIA work: the context vector is injected into the input
    /// so the body model receives both the original features and the task-specific context.
    /// The injection mode determines how context is combined with input:
    /// </para>
    /// <para>
    /// <b>Injection Modes:</b>
    /// <list type="bullet">
    /// <item><b>Concatenation (default):</b> Appends context to each input sample's features.
    /// Input [batch, D] becomes [batch, D + C]. Model's first layer must accept D + C inputs.</item>
    /// <item><b>Addition:</b> Adds context element-wise to input features.
    /// Requires context_dim = input_dim. Acts as a learned bias per task.</item>
    /// <item><b>Multiplication:</b> Multiplies context element-wise with input features (FiLM-style).
    /// Requires context_dim = input_dim. Acts as a learned scaling per task.</item>
    /// </list>
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The context vector needs to reach the model somehow. There are three ways:
    ///
    /// 1. **Concatenation** (recommended): Glue the context to the end of each input.
    ///    Like adding extra columns to a spreadsheet. Most flexible and commonly used.
    ///    Example: input=[1.0, 2.0, 3.0] + context=[0.5, -0.3] = [1.0, 2.0, 3.0, 0.5, -0.3]
    ///
    /// 2. **Addition**: Add context values to matching input values.
    ///    Like adjusting each feature by a task-specific offset.
    ///    Example: input=[1.0, 2.0, 3.0] + context=[0.5, -0.3, 0.1] = [1.5, 1.7, 3.1]
    ///
    /// 3. **Multiplication**: Scale each feature by a task-specific factor (FiLM-style gating).
    ///    Like adjusting the importance of each feature per task.
    ///    Example: input=[1.0, 2.0, 3.0] * context=[1.5, 0.5, 1.0] = [1.5, 1.0, 3.0]
    /// </para>
    /// </remarks>
    private TInput AugmentInput(TInput input, Vector<T> context) =>
        CAVIAContextHelper<T>.AugmentInput<TInput>(input, context, _caviaOptions.ContextInjectionMode);
}

/// <summary>
/// Shared static helper for CAVIA context injection operations.
/// Eliminates duplication between CAVIAAlgorithm and CAVIAModel.
/// </summary>
internal static class CAVIAContextHelper<T>
{
    /// <summary>Augments input by injecting context according to the specified injection mode.</summary>
    public static TInput AugmentInput<TInput>(TInput input, Vector<T> context, CAVIAContextInjectionMode mode)
    {
        return mode switch
        {
            CAVIAContextInjectionMode.Concatenation => ConcatenateContext<TInput>(input, context),
            CAVIAContextInjectionMode.Addition => AddContext<TInput>(input, context),
            CAVIAContextInjectionMode.Multiplication => MultiplyContext<TInput>(input, context),
            _ => throw new ArgumentOutOfRangeException(nameof(mode), mode, $"Unknown CAVIAContextInjectionMode: {mode}")
        };
    }

    public static TInput ConcatenateContext<TInput>(TInput input, Vector<T> context)
    {
        if (input is Tensor<T> tensor)
            return (TInput)(object)ConcatenateTensorWithContext(tensor, context);
        if (input is Matrix<T> matrix)
            return (TInput)(object)ConcatenateMatrixWithContext(matrix, context);
        if (input is Vector<T> vector)
            return (TInput)(object)ConcatenateVectorWithContext(vector, context);
        throw new NotSupportedException(
            $"Input type {typeof(TInput).Name} is not supported for context concatenation. " +
            $"Supported types: Tensor<T>, Matrix<T>, Vector<T>.");
    }

    public static Tensor<T> ConcatenateTensorWithContext(Tensor<T> tensor, Vector<T> context)
    {
        var engine = AiDotNetEngine.Current;
        if (tensor.Shape.Length == 1)
        {
            return engine.Concat(new[] { tensor, Tensor<T>.FromVector(context) }, 0);
        }
        else if (tensor.Shape.Length == 2)
        {
            // Every row gets the same context appended after its features.
            int batchSize = tensor.Shape[0];
            var rows = engine.TensorBroadcastTo(
                engine.Reshape(Tensor<T>.FromVector(context), new[] { 1, context.Length }),
                new[] { batchSize, context.Length });
            return engine.Concat(new[] { tensor, rows }, 1);
        }
        throw new NotSupportedException(
            $"Tensor with {tensor.Shape.Length} dimensions is not supported for context concatenation.");
    }

    public static Matrix<T> ConcatenateMatrixWithContext(Matrix<T> matrix, Vector<T> context)
    {
        return ConcatenateTensorWithContext(Tensor<T>.FromMatrix(matrix), context).ToMatrix();
    }

    public static Vector<T> ConcatenateVectorWithContext(Vector<T> vector, Vector<T> context)
    {
        return Vector<T>.Concatenate(vector, context);
    }

    public static TInput AddContext<TInput>(TInput input, Vector<T> context)
    {
        if (input is Tensor<T> tensor)
            return (TInput)(object)AddContextToTensor(tensor, context);
        if (input is Matrix<T> matrix)
            return (TInput)(object)AddContextToMatrix(matrix, context);
        if (input is Vector<T> vector)
        {
            if (vector.Length != context.Length)
                throw new ArgumentException(
                    $"Context dimension ({context.Length}) must match input dimension ({vector.Length}) for Addition injection mode.");
            return (TInput)(object)AiDotNetEngine.Current.Add(vector, context);
        }
        throw new NotSupportedException($"Input type {typeof(TInput).Name} is not supported for context addition.");
    }

    public static Tensor<T> AddContextToTensor(Tensor<T> tensor, Vector<T> context)
    {
        if (tensor.Shape.Length == 1)
        {
            if (tensor.Shape[0] != context.Length)
                throw new ArgumentException(
                    $"Context dimension ({context.Length}) must match tensor dimension ({tensor.Shape[0]}) for Addition injection mode.");
            return AiDotNetEngine.Current.TensorAdd(tensor, Tensor<T>.FromVector(context));
        }
        else if (tensor.Shape.Length == 2)
        {
            if (tensor.Shape[1] != context.Length)
                throw new ArgumentException(
                    $"Context dimension ({context.Length}) must match feature dimension ({tensor.Shape[1]}) for Addition injection mode.");
            return AiDotNetEngine.Current.TensorAdd(tensor, ContextRows(tensor.Shape[0], context));
        }
        throw new NotSupportedException($"Tensor with {tensor.Shape.Length} dimensions is not supported for context addition.");
    }

    public static Matrix<T> AddContextToMatrix(Matrix<T> matrix, Vector<T> context)
    {
        if (matrix.Columns != context.Length)
            throw new ArgumentException(
                $"Context dimension ({context.Length}) must match feature dimension ({matrix.Columns}) for Addition injection mode.");
        return AiDotNetEngine.Current.TensorAdd(
            Tensor<T>.FromMatrix(matrix), ContextRows(matrix.Rows, context)).ToMatrix();
    }

    /// <summary>The context repeated as each of <paramref name="rows"/> rows, shape [rows, context.Length].</summary>
    private static Tensor<T> ContextRows(int rows, Vector<T> context)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorBroadcastTo(
            engine.Reshape(Tensor<T>.FromVector(context), new[] { 1, context.Length }),
            new[] { rows, context.Length });
    }

    public static TInput MultiplyContext<TInput>(TInput input, Vector<T> context)
    {
        if (input is Tensor<T> tensor)
            return (TInput)(object)MultiplyContextWithTensor(tensor, context);
        if (input is Matrix<T> matrix)
            return (TInput)(object)MultiplyContextWithMatrix(matrix, context);
        if (input is Vector<T> vector)
        {
            if (vector.Length != context.Length)
                throw new ArgumentException(
                    $"Context dimension ({context.Length}) must match input dimension ({vector.Length}) for Multiplication injection mode.");
            return (TInput)(object)AiDotNetEngine.Current.Multiply(vector, context);
        }
        throw new NotSupportedException($"Input type {typeof(TInput).Name} is not supported for context multiplication.");
    }

    public static Tensor<T> MultiplyContextWithTensor(Tensor<T> tensor, Vector<T> context)
    {
        if (tensor.Shape.Length == 1)
        {
            if (tensor.Shape[0] != context.Length)
                throw new ArgumentException(
                    $"Context dimension ({context.Length}) must match tensor dimension ({tensor.Shape[0]}) for Multiplication injection mode.");
            return AiDotNetEngine.Current.TensorMultiply(tensor, Tensor<T>.FromVector(context));
        }
        else if (tensor.Shape.Length == 2)
        {
            if (tensor.Shape[1] != context.Length)
                throw new ArgumentException(
                    $"Context dimension ({context.Length}) must match feature dimension ({tensor.Shape[1]}) for Multiplication injection mode.");
            return AiDotNetEngine.Current.TensorMultiply(tensor, ContextRows(tensor.Shape[0], context));
        }
        throw new NotSupportedException($"Tensor with {tensor.Shape.Length} dimensions is not supported for context multiplication.");
    }

    public static Matrix<T> MultiplyContextWithMatrix(Matrix<T> matrix, Vector<T> context)
    {
        if (matrix.Columns != context.Length)
            throw new ArgumentException(
                $"Context dimension ({context.Length}) must match feature dimension ({matrix.Columns}) for Multiplication injection mode.");
        return AiDotNetEngine.Current.TensorMultiply(
            Tensor<T>.FromMatrix(matrix), ContextRows(matrix.Rows, context)).ToMatrix();
    }
}


/// <summary>
/// CAVIA inference model that uses adapted context parameters for predictions.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// This model wraps the meta-learned body parameters with task-specific context parameters.
/// It is returned by <see cref="CAVIAAlgorithm{T, TInput, TOutput}.Adapt"/> and provides
/// fast inference by augmenting inputs with the adapted context before passing to the model.
/// </para>
/// <para><b>For Beginners:</b> After adapting CAVIA to a new task, you get this model.
/// It automatically adds the learned task context to your inputs, so you can use it
/// just like any other model: call Predict() with new examples.
/// </para>
/// </remarks>
public class CAVIAModel<T, TInput, TOutput> : IModel<TInput, TOutput, ModelMetadata<T>>
{
    private readonly IFullModel<T, TInput, TOutput> _bodyModel;
    private readonly Vector<T> _adaptedContext;
    private readonly CAVIAOptions<T, TInput, TOutput> _options;

    /// <summary>
    /// Initializes a new instance of the CAVIAModel with adapted context.
    /// </summary>
    /// <param name="bodyModel">The meta-learned body model (frozen during inference).</param>
    /// <param name="adaptedContext">The task-adapted context vector.</param>
    /// <param name="options">CAVIA configuration options.</param>
    /// <exception cref="ArgumentNullException">Thrown when any required parameter is null.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This model is created by <see cref="CAVIAAlgorithm{T, TInput, TOutput}.Adapt"/>
    /// after learning a task-specific context from the support set. You don't create this directly -
    /// instead, call Adapt() with your few-shot examples and use the returned CAVIAModel for predictions.
    ///
    /// The model combines:
    /// - The shared body model (learned across all tasks during meta-training)
    /// - The adapted context (learned specifically for this task during adaptation)
    ///
    /// When you call Predict(), the context is automatically injected into the input before
    /// passing it through the body model, so you use it like any normal model.
    /// </para>
    /// </remarks>
    public CAVIAModel(
        IFullModel<T, TInput, TOutput> bodyModel,
        Vector<T> adaptedContext,
        CAVIAOptions<T, TInput, TOutput> options)
    {
        Guard.NotNull(bodyModel);
        _bodyModel = bodyModel;
        Guard.NotNull(adaptedContext);
        _adaptedContext = adaptedContext;
        Guard.NotNull(options);
        _options = options;
    }

    /// <summary>
    /// Gets the model metadata.
    /// </summary>
    public ModelMetadata<T> Metadata { get; } = new ModelMetadata<T>();

    /// <summary>
    /// Gets the adapted context vector for inspection or further processing.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The context vector provides a low-dimensional summary of the task.
    /// It can be used for:
    /// - Task clustering (similar tasks have similar contexts)
    /// - Visualization (project context to 2D for analysis)
    /// - Transfer (reuse context from a similar seen task)
    /// </para>
    /// </remarks>
    public Vector<T> AdaptedContext => Vector<T>.Wrap(_adaptedContext.ToArray());

    /// <summary>
    /// Makes predictions by augmenting input with the adapted context and running through the body model.
    /// </summary>
    /// <param name="input">The input to classify or regress.</param>
    /// <returns>Model predictions (class probabilities, regression values, etc.).</returns>
    /// <remarks>
    /// <para>
    /// The prediction process is:
    /// 1. Inject the adapted context into the input (using the configured injection mode)
    /// 2. Pass the augmented input through the frozen body model
    /// 3. Return the model's output
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This works just like any other model's Predict() method. The only
    /// difference is that behind the scenes, your input is augmented with the task-specific context
    /// before being processed. You don't need to worry about the context injection - it happens
    /// automatically based on the configuration.
    ///
    /// Example usage:
    /// <code>
    /// // Adapt to a new task
    /// var adaptedModel = caviaAlgorithm.Adapt(fewShotTask);
    ///
    /// // Use like any model - context injection is automatic
    /// var predictions = adaptedModel.Predict(newInput);
    /// </code>
    /// </para>
    /// </remarks>
    public TOutput Predict(TInput input)
    {
        // Augment input with adapted context
        var augmentedInput = AugmentInput(input, _adaptedContext);

        // Forward through the body model
        return _bodyModel.Predict(augmentedInput);
    }

    /// <summary>
    /// Trains the model (not applicable for CAVIA inference models).
    /// </summary>
    /// <param name="inputs">Training inputs (unused).</param>
    /// <param name="targets">Training targets (unused).</param>
    /// <exception cref="NotSupportedException">Always thrown - CAVIA inference models are frozen.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> CAVIA inference models are "frozen" after adaptation - they can't be
    /// trained further. If you need to adapt to a different task, call
    /// <see cref="CAVIAAlgorithm{T, TInput, TOutput}.Adapt"/> again with the new task's support set.
    /// </para>
    /// </remarks>
    public void Train(TInput inputs, TOutput targets)
    {
        throw new NotSupportedException(
            "CAVIA inference models don't support training. " +
            "Use CAVIAAlgorithm.Adapt() to create a new adapted model.");
    }

    /// <summary>
    /// Updates model parameters (not applicable for CAVIA inference models).
    /// </summary>
    /// <param name="parameters">Parameters to set (unused).</param>
    /// <exception cref="NotSupportedException">Always thrown - CAVIA inference models are frozen.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The adapted model's parameters (body + context) are fixed after
    /// adaptation. To get a model with different parameters, create a new one via Adapt().
    /// </para>
    /// </remarks>
    public void UpdateParameters(Vector<T> parameters)
    {
        throw new NotSupportedException("CAVIA inference models don't have directly trainable parameters.");
    }

    /// <summary>
    /// Gets model parameters (not applicable for CAVIA inference models).
    /// </summary>
    /// <returns>This method always throws.</returns>
    /// <exception cref="NotSupportedException">Always thrown - use <see cref="AdaptedContext"/> to inspect the context.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The adapted context can be inspected via the <see cref="AdaptedContext"/>
    /// property. The body model's parameters are managed by the meta-learning algorithm.
    /// </para>
    /// </remarks>
    public Vector<T> GetParameters()
    {
        throw new NotSupportedException("CAVIA inference models don't expose parameters directly.");
    }

    /// <summary>
    /// Gets metadata about this CAVIA inference model.
    /// </summary>
    /// <returns>Model metadata describing this adapted CAVIA model.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns descriptive information about the model, including
    /// the fact that it's a CAVIA-adapted model with a specific context vector.
    /// </para>
    /// </remarks>
    public ModelMetadata<T> GetModelMetadata()
    {
        return Metadata;
    }

    /// <summary>
    /// Augments input by injecting context according to the configured injection mode.
    /// </summary>
    /// <param name="input">The original input to augment.</param>
    /// <param name="context">The adapted context vector to inject.</param>
    /// <returns>The augmented input with context information included.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the same context injection used during adaptation, now applied
    /// at inference time. The context is injected into every input before the model sees it,
    /// so the model always processes inputs with the task-specific context information.
    /// </para>
    /// </remarks>
    private TInput AugmentInput(TInput input, Vector<T> context) =>
        CAVIAContextHelper<T>.AugmentInput<TInput>(input, context, _options.ContextInjectionMode);
}
