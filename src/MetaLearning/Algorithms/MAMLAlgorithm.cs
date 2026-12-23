using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Data.Structures;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of the MAML (Model-Agnostic Meta-Learning) algorithm.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <typeparam name="TInput">The input data type (e.g., Matrix&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <typeparam name="TOutput">The output data type (e.g., Vector&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <remarks>
/// <para>
/// MAML (Model-Agnostic Meta-Learning) is a meta-learning algorithm that trains models
/// to be easily fine-tunable. It learns initial parameters such that a small number of
/// gradient steps on a new task will lead to good performance.
/// </para>
/// <para>
/// Key features:
/// - Model-agnostic: works with any model trainable with gradient descent
/// - Learns good initialization rather than learning a fixed feature extractor
/// - Enables few-shot learning with just 1-5 examples per class
/// </para>
/// <para>
/// <b>For Beginners:</b> MAML is like teaching someone how to learn quickly.
///
/// Normal machine learning: Train a model for one specific task
/// MAML: Train a model to be easily trainable for many different tasks
///
/// It's like learning how to learn - by practicing on many tasks, the model
/// learns what kind of parameters make it easy to adapt to new tasks quickly.
/// </para>
/// <para>
/// Reference: Finn, C., Abbeel, P., &amp; Levine, S. (2017).
/// Model-agnostic meta-learning for fast adaptation of deep networks.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks",
    "https://arxiv.org/abs/1703.03400",
    Year = 2017,
    Authors = "Chelsea Finn, Pieter Abbeel, Sergey Levine")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class MAMLAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{
    private readonly MAMLOptions<T, TInput, TOutput> _mamlOptions;

    /// <summary>
    /// Initializes a new instance of the MAMLAlgorithm class.
    /// </summary>
    /// <param name="options">MAML configuration options containing the model and all hyperparameters.</param>
    /// <exception cref="ArgumentNullException">Thrown when options is null.</exception>
    /// <exception cref="InvalidOperationException">Thrown when required components are not set in options.</exception>
    /// <example>
    /// <code>
    /// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(inputFeatures: 4, outputSize: 2);
    /// var myNeuralNetwork = new NeuralNetwork&lt;double&gt;(architecture);
    /// // Create MAML with minimal configuration (uses all defaults)
    /// var options = new MAMLOptions&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(myNeuralNetwork);
    /// var maml = new MAMLAlgorithm&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(options);
    ///
    /// // Create MAML with custom configuration
    /// var options2 = new MAMLOptions&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(myNeuralNetwork)
    /// {
    ///     LossFunction = new CrossEntropyLoss&lt;double&gt;(),
    ///     InnerLearningRate = 0.01,
    ///     OuterLearningRate = 0.001,
    ///     AdaptationSteps = 5,
    ///     UseFirstOrderApproximation = true
    /// };
    /// var maml2 = new MAMLAlgorithm&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(options2);
    /// </code>
    /// </example>
    public MAMLAlgorithm(MAMLOptions<T, TInput, TOutput> options)
        : base(
            options?.MetaModel ?? throw new ArgumentNullException(nameof(options), "MetaModel must be set in options."),
            options.LossFunction ?? options.MetaModel.DefaultLossFunction,
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer)
    {
        _mamlOptions = options;
        // Second-order MAML differentiates through plain SGD inner steps for every model (exactly, via
        // Hessian-vector products), so an inner optimizer is incompatible with it rather than silently
        // turning the run into FOMAML.
        if (!options.UseFirstOrderApproximation && InnerOptimizer is not null)
        {
            throw new ArgumentException(
                "Second-order MAML (UseFirstOrder = false, the default) differentiates the meta-gradient through " +
                "plain SGD inner steps at InnerLearningRate, so it cannot use a custom InnerOptimizer. " +
                "Set UseFirstOrder = true to adapt with a custom inner optimizer (first-order MAML), " +
                "or leave InnerOptimizer null for exact second-order MAML.",
                nameof(options));
        }
    }

    /// <summary>
    /// Gets the algorithm type identifier for this meta-learner.
    /// </summary>
    /// <value>Returns <see cref="MetaLearningAlgorithmType.MAML"/>.</value>
    /// <remarks>
    /// <para>
    /// This property identifies the algorithm as MAML (Model-Agnostic Meta-Learning),
    /// which is useful for serialization, logging, and algorithm-specific handling.
    /// </para>
    /// </remarks>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.MAML;

    /// <summary>
    /// Performs one meta-training step using MAML's bi-level optimization.
    /// </summary>
    /// <param name="taskBatch">A batch of tasks to meta-train on, each containing support and query sets.</param>
    /// <returns>The average meta-loss across all tasks in the batch.</returns>
    /// <exception cref="ArgumentException">Thrown when the task batch is null or empty.</exception>
    /// <exception cref="InvalidOperationException">Thrown when meta-gradient computation fails.</exception>
    /// <remarks>
    /// <para>
    /// MAML meta-training consists of two nested optimization loops:
    /// </para>
    /// <para>
    /// <b>Inner Loop (Task Adaptation):</b>
    /// For each task in the batch:
    /// 1. Clone the meta-model with current meta-parameters
    /// 2. Perform K gradient descent steps on the task's support set
    /// 3. Evaluate the adapted model on the task's query set
    /// </para>
    /// <para>
    /// <b>Outer Loop (Meta-Update):</b>
    /// 1. Compute meta-gradients based on query set performance
    /// 2. Average meta-gradients across all tasks in the batch
    /// 3. Apply gradient clipping if configured
    /// 4. Update meta-parameters using the averaged meta-gradients
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Each call to this method makes the model slightly better
    /// at learning new tasks quickly. The returned loss value should decrease over time.
    /// </para>
    /// </remarks>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch == null || taskBatch.BatchSize == 0)
        {
            throw new ArgumentException("Task batch cannot be null or empty.", nameof(taskBatch));
        }

        // Accumulate meta-gradients across all tasks
        Vector<T>? accumulatedMetaGradients = null;
        T totalMetaLoss = NumOps.Zero;

        foreach (var rawTask in taskBatch.Tasks)
        {
            // Clone the meta model for this task
            var taskModel = CloneModel();
            var task = WithLossTargets(rawTask, taskModel);
            var initialParams = InterfaceGuard.Parameterizable(taskModel).GetParameters();

            // Inner loop: Adapt to the task using support set
            var adaptedParams = InnerLoopAdaptation(taskModel, task);
            InterfaceGuard.Parameterizable(taskModel).SetParameters(adaptedParams);

            // Compute meta-loss on query set
            var queryPredictions = taskModel.Predict(task.QueryInput);
            T metaLoss = ComputeLossFromOutput(queryPredictions, task.QueryOutput);
            totalMetaLoss = NumOps.Add(totalMetaLoss, metaLoss);

            // Compute meta-gradients (gradients with respect to initial parameters)
            var taskMetaGradients = ComputeMetaGradients(initialParams, task);

            // Accumulate meta-gradients
            if (accumulatedMetaGradients == null)
            {
                accumulatedMetaGradients = taskMetaGradients;
            }
            else
            {
                accumulatedMetaGradients = Engine.Add(accumulatedMetaGradients, taskMetaGradients);
            }
        }

        if (accumulatedMetaGradients == null)
        {
            throw new InvalidOperationException("Failed to compute meta-gradients.");
        }

        // Average the meta-gradients
        T batchSizeT = NumOps.FromDouble(taskBatch.BatchSize);
        accumulatedMetaGradients = Engine.Divide(accumulatedMetaGradients, batchSizeT);

        // Apply gradient clipping if configured
        if (_mamlOptions.GradientClipThreshold.HasValue && _mamlOptions.GradientClipThreshold.Value > 0)
        {
            accumulatedMetaGradients = ClipGradients(accumulatedMetaGradients, _mamlOptions.GradientClipThreshold.Value);
        }

        // Outer loop: Update meta-parameters
        var currentMetaParams = InterfaceGuard.Parameterizable(MetaModel).GetParameters();
        var updatedMetaParams = ApplyOuterGradients(currentMetaParams, accumulatedMetaGradients, _mamlOptions.OuterLearningRate);
        InterfaceGuard.Parameterizable(MetaModel).SetParameters(updatedMetaParams);

        // Return average meta-loss
        return NumOps.Divide(totalMetaLoss, batchSizeT);
    }

    /// <summary>
    /// Adapts the meta-learned model to a new task using MAML's inner loop optimization.
    /// </summary>
    /// <param name="task">The new task containing support set examples for adaptation.</param>
    /// <returns>A new model instance that has been fine-tuned to the given task.</returns>
    /// <exception cref="ArgumentNullException">Thrown when task is null.</exception>
    /// <remarks>
    /// <para>
    /// This is where MAML's "learning to learn" capability shines. The meta-learned
    /// initialization allows the model to quickly adapt to new tasks with just a few
    /// gradient steps on a small support set.
    /// </para>
    /// <para>
    /// <b>Adaptation Process:</b>
    /// 1. Clone the meta-model to preserve the learned initialization
    /// 2. Perform K gradient descent steps on the task's support set
    /// 3. Return the adapted model, ready for inference on new examples
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> After meta-training, call this method when you have a new
    /// task with a few labeled examples. The returned model will be specialized for
    /// that task and ready to make predictions.
    /// </para>
    /// <para>
    /// The number of gradient steps is controlled by <see cref="MAMLOptions{T, TInput, TOutput}.AdaptationSteps"/>.
    /// Typically 1-10 steps are sufficient thanks to the good initialization learned during meta-training.
    /// </para>
    /// </remarks>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null)
        {
            throw new ArgumentNullException(nameof(task));
        }

        // Clone the meta model
        var adaptedModel = CloneModel();
        task = WithLossTargets(task, adaptedModel);

        // Perform inner loop adaptation
        var adaptedParameters = InnerLoopAdaptation(adaptedModel, task);
        InterfaceGuard.Parameterizable(adaptedModel).SetParameters(adaptedParameters);

        return adaptedModel;
    }

    /// <summary>
    /// Performs the inner loop adaptation to a specific task.
    /// </summary>
    /// <param name="model">The model to adapt.</param>
    /// <param name="task">The task to adapt to.</param>
    /// <returns>The adapted parameters.</returns>
    private Vector<T> InnerLoopAdaptation(IFullModel<T, TInput, TOutput> model, IMetaLearningTask<T, TInput, TOutput> task)
    {
        var parameters = InterfaceGuard.Parameterizable(model).GetParameters();

        // Perform K gradient steps on the support set
        for (int step = 0; step < _mamlOptions.AdaptationSteps; step++)
        {
            // Compute gradients on support set
            var gradients = ComputeGradients(model, task.SupportInput, task.SupportOutput);

            // Apply gradients with inner learning rate
            parameters = ApplyInnerGradients(parameters, gradients, _mamlOptions.InnerLearningRate, step == 0);
            InterfaceGuard.Parameterizable(model).SetParameters(parameters);
        }

        return parameters;
    }

    /// <summary>
    /// Computes meta-gradients for the outer loop update.
    /// </summary>
    /// <param name="initialParams">The initial parameters before adaptation.</param>
    /// <param name="task">The task to compute meta-gradients for.</param>
    /// <returns>The meta-gradient vector.</returns>
    /// <remarks>
    /// <para>
    /// This method supports both full second-order MAML and first-order MAML (FOMAML):
    /// </para>
    /// <para>
    /// <b>Full Second-Order MAML:</b>
    /// When <see cref="MAMLOptions{T, TInput, TOutput}.UseFirstOrderApproximation"/> is false, true second-order
    /// gradients are computed by backpropagating through the inner loop adaptation process (through the
    /// model's <see cref="ISecondOrderGradientComputable{T, TInput, TOutput}"/> implementation when it has one).
    /// This computes dL/dtheta = dL/dtheta' * dtheta'/dtheta using Hessian-vector products.
    /// </para>
    /// <para>
    /// <b>FOMAML Approximation:</b>
    /// When UseFirstOrderApproximation is true, the gradient is computed w.r.t. adapted parameters, treating them as constants.
    /// This ignores the dependency dtheta'/dtheta but is much more efficient and
    /// performs nearly as well in practice (Finn et al., 2017).
    /// </para>
    /// <para>
    /// <b>Computational Cost:</b>
    /// - Full MAML: O(K * P^2) where K is adaptation steps and P is parameter count
    /// - FOMAML: O(K * P) - linear in parameters, much more efficient
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Full MAML asks: "How should I change my starting point to improve learning?"
    /// FOMAML asks: "How should I change my ending point to improve performance?"
    /// FOMAML is simpler but works almost as well, so it's the default recommendation
    /// for large models.
    /// </para>
    /// </remarks>
    private Vector<T> ComputeMetaGradients(Vector<T> initialParams, IMetaLearningTask<T, TInput, TOutput> task)
    {
        // Clone meta model and set initial parameters
        var model = CloneModel();
        InterfaceGuard.Parameterizable(model).SetParameters(initialParams);

        // Check if we should use full second-order MAML
        // Full MAML whenever it is requested: models implementing ISecondOrderGradientComputable use their
        // own implementation, every other model gets exact Hessian-vector products from the base class.
        bool useSecondOrder = !_mamlOptions.UseFirstOrderApproximation;

        if (useSecondOrder)
        {
            // Full MAML: Compute second-order gradients through adaptation process
            // Build adaptation steps list for second-order gradient computation
            var adaptationSteps = BuildAdaptationStepsList(task);

            // Use the base class method which leverages ISecondOrderGradientComputable
            return ComputeSecondOrderGradients(
                model,
                adaptationSteps,
                task.QueryInput,
                task.QueryOutput,
                NumOps.FromDouble(_mamlOptions.InnerLearningRate));
        }
        else
        {
            // FOMAML: First-order approximation
            // Adapt to the task
            var adaptedParams = InnerLoopAdaptation(model, task);
            InterfaceGuard.Parameterizable(model).SetParameters(adaptedParams);

            // Compute gradient w.r.t. adapted parameters on query set
            return ComputeGradients(model, task.QueryInput, task.QueryOutput);
        }
    }

    /// <summary>
    /// Builds the list of adaptation steps for second-order gradient computation.
    /// </summary>
    /// <param name="task">The task containing support set data.</param>
    /// <returns>List of (input, target) tuples representing each adaptation step.</returns>
    /// <remarks>
    /// <para>
    /// For second-order MAML, we need to record each step of the inner loop adaptation
    /// so we can backpropagate through it. This method creates the step list that will
    /// be passed to <see cref="ISecondOrderGradientComputable{T, TInput, TOutput}.ComputeSecondOrderGradients"/>.
    /// </para>
    /// <para>
    /// The number of steps equals <see cref="MAMLOptions{T, TInput, TOutput}.AdaptationSteps"/>.
    /// Each step uses the same support set data (full-batch inner loop).
    /// </para>
    /// </remarks>
    /// <summary>
    /// The task with class-index labels one-hot encoded when the loss compares outputs to targets element by element.
    /// </summary>
    /// <remarks>
    /// With a regression network MAML's default loss is the network's own (mean squared error), which needs a target
    /// of the output's shape; class indices <c>[n]</c> against scores <c>[n, classes]</c> threw "Tensor shapes must
    /// match". When the support and query labels are rank-1 tensors of whole numbers in <c>[0, classes)</c> and the
    /// model scores each row over two or more classes, they become one-hot rows, the same targets one-hot labels give.
    /// Cross-entropy losses read class indices themselves and get the task unchanged; so does anything else.
    /// </remarks>
    private IMetaLearningTask<T, TInput, TOutput> WithLossTargets(IMetaLearningTask<T, TInput, TOutput> task, IFullModel<T, TInput, TOutput> model)
    {
        if (FewShotEpisodeObjective<T>.IsCrossEntropy(LossFunction)
            || task.SupportOutput is not Tensor<T> { Shape.Length: 1 } support
            || task.QueryOutput is not Tensor<T> { Shape.Length: 1 } query
            || model.Predict(task.SupportInput) is not Tensor<T> { Shape.Length: 2 } scores
            || scores.Shape[0] != support.Length || scores.Shape[1] < 2)
        {
            return task;
        }

        int classes = scores.Shape[1];
        var supportOneHot = OneHotOrNull(support, classes);
        var queryOneHot = OneHotOrNull(query, classes);
        if (supportOneHot is null || queryOneHot is null)
        {
            return task;
        }

        return new MetaLearningTask<T, TInput, TOutput>
        {
            SupportSetX = task.SupportInput,
            SupportSetY = (TOutput)(object)supportOneHot,
            QuerySetX = task.QueryInput,
            QuerySetY = (TOutput)(object)queryOneHot,
            NumWays = task.NumWays,
            NumShots = task.NumShots,
            NumQueryPerClass = task.NumQueryPerClass,
            Name = task.Name,
            Metadata = task.Metadata,
            TaskId = task.TaskId
        };
    }

    /// <summary>One-hot rows <c>[n, classes]</c> of whole-number labels in <c>[0, classes)</c>; null for anything else.</summary>
    [AiDotNet.Attributes.ScalarKernel("Validates and one-hot encodes a handful of episode labels, one class index per row.")]
    private Tensor<T>? OneHotOrNull(Tensor<T> labels, int classes)
    {
        var values = labels.ToArray();
        var oneHot = new Tensor<T>(new[] { values.Length, classes });
        for (int i = 0; i < values.Length; i++)
        {
            double v = NumOps.ToDouble(values[i]);
            if (v != Math.Floor(v) || v < 0 || v >= classes)
            {
                return null;
            }

            oneHot[i, (int)v] = NumOps.One;
        }

        return oneHot;
    }

    private List<(TInput input, TOutput target)> BuildAdaptationStepsList(IMetaLearningTask<T, TInput, TOutput> task)
    {
        var steps = new List<(TInput input, TOutput target)>();

        // Each adaptation step uses the support set
        for (int step = 0; step < _mamlOptions.AdaptationSteps; step++)
        {
            steps.Add((task.SupportInput, task.SupportOutput));
        }

        return steps;
    }
}
