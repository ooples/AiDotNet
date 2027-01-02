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
/// Implementation of Conditional Neural Adaptive Processes (CNAP) for meta-learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <typeparam name="TInput">The input data type (e.g., Matrix&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <typeparam name="TOutput">The output data type (e.g., Vector&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <remarks>
/// <para>
/// CNAP extends Neural Processes by conditioning on task-specific context points
/// and learning to produce fast adaptation weights for each task. Unlike MAML,
/// which adapts through gradient descent, CNAP learns to directly generate
/// task-specific weight modifications from context examples.
/// </para>
/// <para>
/// <b>Key Innovation:</b> Instead of computing gradients on support sets, CNAP:
/// 1. Encodes support set examples into a task representation
/// 2. Uses an adaptation network to generate task-specific fast weights
/// 3. Applies these fast weights to modify the base model for that task
/// </para>
/// <para>
/// <b>For Beginners:</b> CNAP is like having a teacher who can instantly understand
/// a new subject from a few examples:
/// </para>
/// <para>
/// - MAML: Learns how to learn quickly (by finding a good starting point)
/// - CNAP: Learns to directly generate solutions (by understanding the task)
///
/// Imagine showing someone a few examples of a new font. CNAP doesn't need to
/// practice writing in that font (like MAML would). Instead, it understands
/// the pattern from examples and directly modifies how it writes.
/// </para>
/// <para>
/// <b>Architecture:</b>
/// - <b>Encoder:</b> Processes each context (input, output) pair into embeddings
/// - <b>Aggregator:</b> Combines embeddings into a single task representation
/// - <b>Adaptation Network:</b> Generates fast weights from task representation
/// - <b>Base Model:</b> Modified by fast weights to perform the task
/// </para>
/// <para>
/// <b>Algorithm:</b>
/// <code>
/// For each task batch:
///   For each task:
///     1. Encode context points: z_i = encoder(x_i, y_i)
///     2. Aggregate to task representation: z = aggregate(z_1, ..., z_k)
///     3. Generate fast weights: α = adaptation_network(z)
///     4. Apply fast weights to base model: model' = apply_fast_weights(model, α)
///     5. Evaluate on query set: loss = query_loss(model', query_data)
///   Meta-update all networks based on query losses
/// </code>
/// </para>
/// <para>
/// Reference: Requeima, J., Gordon, J., Bronskill, J., Nowozin, S., &amp; Turner, R. E. (2019).
/// Fast and Flexible Multi-Task Classification Using Conditional Neural Adaptive Processes.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Fast and Flexible Multi-Task Classification Using Conditional Neural Adaptive Processes",
    "https://arxiv.org/abs/1906.07697",
    Year = 2019,
    Authors = "James Requeima, Jonathan Gordon, John Bronskill, et al.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class CNAPAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly CNAPOptions<T, TInput, TOutput> _cnapOptions;

    // Task representation state
    [Scratch]
    private Vector<T>? _currentTaskRepresentation;
    [Scratch]
    private Vector<T>? _currentFastWeights;

    // Adaptation network parameters (learned during meta-training)
    private Vector<T> _encoderWeights;
    private Vector<T> _adaptationNetworkWeights;

    /// <summary>
    /// Initializes a new instance of the CNAPAlgorithm class.
    /// </summary>
    /// <param name="options">CNAP configuration options containing the model and all hyperparameters.</param>
    /// <exception cref="ArgumentNullException">Thrown when options is null.</exception>
    /// <exception cref="InvalidOperationException">Thrown when required components are not set in options.</exception>
    /// <example>
    /// <code>
    /// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(inputFeatures: 4, outputSize: 2);
    /// var myNeuralNetwork = new NeuralNetwork&lt;double&gt;(architecture);
    /// // Create CNAP with minimal configuration
    /// var options = new CNAPOptions&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(myNeuralNetwork);
    /// var cnap = new CNAPAlgorithm&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(options);
    ///
    /// // Create CNAP with custom configuration
    /// var options2 = new CNAPOptions&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(myNeuralNetwork)
    /// {
    ///     RepresentationDimension = 512,
    ///     UseAttention = true,
    ///     NumAttentionHeads = 8,
    ///     FastWeightMode = FastWeightApplicationMode.FiLM
    /// };
    /// var cnap2 = new CNAPAlgorithm&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(options2);
    /// </code>
    /// </example>
    public CNAPAlgorithm(CNAPOptions<T, TInput, TOutput> options)
        : base(
            options?.MetaModel ?? throw new ArgumentNullException(nameof(options), "MetaModel must be set in options."),
            options.LossFunction ?? options.MetaModel.DefaultLossFunction,
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _cnapOptions = options;

        // Initialize encoder and adaptation network weights
        // Encoder: maps (input, output) pairs to representation dimension
        // Simple MLP-based encoder for now
        int encoderInputDim = EstimateInputOutputDimension();
        int encoderSize = encoderInputDim * _cnapOptions.HiddenDimension +
                         _cnapOptions.HiddenDimension * _cnapOptions.RepresentationDimension;
        _encoderWeights = InitializeWeights(encoderSize);

        // Adaptation network: maps representation to fast weights
        int modelParamCount = ParamModel.GetParameters().Length;
        int adaptationSize = _cnapOptions.RepresentationDimension * _cnapOptions.HiddenDimension +
                            _cnapOptions.HiddenDimension * modelParamCount;
        _adaptationNetworkWeights = InitializeWeights(adaptationSize);
    }

    /// <summary>
    /// Gets the algorithm type identifier for this meta-learner.
    /// </summary>
    /// <value>Returns <see cref="MetaLearningAlgorithmType.CNAP"/>.</value>
    /// <remarks>
    /// <para>
    /// This property identifies the algorithm as CNAP (Conditional Neural Adaptive Processes),
    /// a feed-forward meta-learning algorithm that generates task-specific weights
    /// from context examples without gradient-based adaptation.
    /// </para>
    /// </remarks>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.CNAP;

    /// <summary>
    /// Performs one meta-training step using CNAP's feed-forward adaptation approach.
    /// </summary>
    /// <param name="taskBatch">A batch of tasks to meta-train on, each containing support and query sets.</param>
    /// <returns>The average meta-loss across all tasks in the batch (evaluated on query sets).</returns>
    /// <exception cref="ArgumentException">Thrown when the task batch is null or empty.</exception>
    /// <exception cref="InvalidOperationException">Thrown when meta-gradient computation fails.</exception>
    /// <remarks>
    /// <para>
    /// CNAP meta-training differs fundamentally from gradient-based methods like MAML:
    /// </para>
    /// <para>
    /// <b>CNAP Approach (Feed-Forward):</b>
    /// 1. Encode context points from support set into embeddings
    /// 2. Aggregate embeddings into a single task representation
    /// 3. Generate fast weights directly from the task representation
    /// 4. Apply fast weights to modify base model
    /// 5. Evaluate on query set and compute loss
    /// 6. Update encoder and adaptation networks based on query loss
    /// </para>
    /// <para>
    /// <b>Key Differences from MAML:</b>
    /// - No gradient steps during inner loop (feed-forward only)
    /// - Fast weights are generated, not computed through gradients
    /// - More efficient at test time (no gradient computation needed)
    /// - Can be more sample-efficient for similar task distributions
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> While MAML learns "how to learn quickly," CNAP learns
    /// "how to directly understand tasks." CNAP looks at the support set examples
    /// and generates a task-specific modification in one shot, without iterating.
    /// This is faster at test time but requires the task distribution to be
    /// well-structured enough for the adaptation network to learn patterns.
    /// </para>
    /// </remarks>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch == null || taskBatch.BatchSize == 0)
        {
            throw new ArgumentException("Task batch cannot be null or empty.", nameof(taskBatch));
        }

        // Accumulate gradients for encoder and adaptation network
        Vector<T>? accumulatedEncoderGradients = null;
        Vector<T>? accumulatedAdaptationGradients = null;
        T totalLoss = NumOps.Zero;

        foreach (var task in taskBatch.Tasks)
        {
            // Step 1: Encode support set into task representation
            var taskRepresentation = EncodeTask(task.SupportInput, task.SupportOutput);

            // Step 2: Generate fast weights from task representation
            var fastWeights = GenerateFastWeights(taskRepresentation);

            // Step 3: Clone base model and apply fast weights
            var taskModel = CloneModel();
            ApplyFastWeights(taskModel, fastWeights);

            // Step 4: Evaluate on query set, through the class-mean head for a classification task
            T taskLoss = TaskQueryLoss(taskModel, task);
            totalLoss = NumOps.Add(totalLoss, taskLoss);

            // Step 5: Compute gradients for encoder and adaptation network
            var (encoderGradients, adaptationGradients) = ComputeNetworkGradients(
                task, taskRepresentation, fastWeights, taskModel, taskLoss);

            // Accumulate gradients
            if (accumulatedEncoderGradients == null)
            {
                accumulatedEncoderGradients = encoderGradients;
                accumulatedAdaptationGradients = adaptationGradients;
            }
            else
            {
                if (accumulatedEncoderGradients != null)
                {
                    accumulatedEncoderGradients = (Vector<T>)Engine.Add(accumulatedEncoderGradients, encoderGradients);
                }
                if (accumulatedAdaptationGradients != null)
                {
                    accumulatedAdaptationGradients = (Vector<T>)Engine.Add(accumulatedAdaptationGradients, adaptationGradients);
                }
            }
        }

        if (accumulatedEncoderGradients == null || accumulatedAdaptationGradients == null)
        {
            throw new InvalidOperationException("Failed to compute network gradients.");
        }

        // Average and apply gradients
        T batchSizeT = NumOps.FromDouble(taskBatch.BatchSize);
        accumulatedEncoderGradients = Engine.Divide(accumulatedEncoderGradients, batchSizeT);
        accumulatedAdaptationGradients = Engine.Divide(accumulatedAdaptationGradients, batchSizeT);

        // Clip gradients if configured
        if (_cnapOptions.GradientClipThreshold.HasValue && _cnapOptions.GradientClipThreshold.Value > 0)
        {
            accumulatedEncoderGradients = ClipGradients(accumulatedEncoderGradients, _cnapOptions.GradientClipThreshold.Value);
            accumulatedAdaptationGradients = ClipGradients(accumulatedAdaptationGradients, _cnapOptions.GradientClipThreshold.Value);
        }

        // Update encoder and adaptation network weights
        // Also update base model if gradients are available
        var baseModelGradients = ComputeBaseModelGradients(taskBatch);
        var baseModelParams = baseModelGradients is null ? new Vector<T>(0) : ParamModel.GetParameters();
        var updated = ApplyOuterGradients(_cnapOptions.OuterLearningRate,
            (_encoderWeights, accumulatedEncoderGradients),
            (_adaptationNetworkWeights, accumulatedAdaptationGradients),
            (baseModelParams, baseModelGradients ?? new Vector<T>(0)));
        _encoderWeights = updated[0];
        _adaptationNetworkWeights = updated[1];
        if (baseModelGradients is not null)
            ParamModel.SetParameters(updated[2]);

        return NumOps.Divide(totalLoss, batchSizeT);
    }

    /// <summary>
    /// Adapts the meta-learned model to a new task using CNAP's feed-forward approach.
    /// </summary>
    /// <param name="task">The new task containing support set examples for adaptation.</param>
    /// <returns>A new model instance that has been adapted to the given task using generated fast weights.</returns>
    /// <exception cref="ArgumentNullException">Thrown when task is null.</exception>
    /// <remarks>
    /// <para>
    /// CNAP adaptation is extremely efficient compared to gradient-based methods:
    /// </para>
    /// <para>
    /// <b>Adaptation Process:</b>
    /// 1. Encode all support set examples into embeddings
    /// 2. Aggregate embeddings into a task representation vector
    /// 3. Generate fast weights from the task representation
    /// 4. Apply fast weights to the base model
    /// 5. Return the adapted model (no gradient steps needed!)
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> When adapting to a new task, CNAP works like instant
    /// recognition. You show it a few examples, it immediately "understands" the task
    /// pattern, and modifies its behavior accordingly - all in a single forward pass.
    /// </para>
    /// <para>
    /// <b>Advantages over MAML at test time:</b>
    /// - No gradient computation required (just forward passes)
    /// - Constant time regardless of number of adaptation steps
    /// - More memory efficient (no computational graph needed)
    /// - Better suited for real-time applications
    /// </para>
    /// <para>
    /// <b>Trade-offs:</b>
    /// - May be less flexible than MAML for out-of-distribution tasks
    /// - Requires task distribution to be learnable by the adaptation network
    /// - Fast weight generation adds parameters that need to be trained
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

        // Encode task from support set
        var taskRepresentation = EncodeTask(task.SupportInput, task.SupportOutput);

        // Generate fast weights
        var fastWeights = GenerateFastWeights(taskRepresentation);

        // Apply fast weights to the model
        ApplyFastWeights(adaptedModel, fastWeights);

        // Store for potential further use
        _currentTaskRepresentation = taskRepresentation;
        _currentFastWeights = fastWeights;

        // Classification: the classifier is built from the class means of the adapted support features
        // (Requeima et al. 2019, section 3.2). Any other task returns the adapted network itself.
        var head = BuildClassMeanHead(adaptedModel, task);
        return head is null ? adaptedModel : new CNAPAdaptedModel<T, TInput, TOutput>(adaptedModel, head);
    }

    /// <summary>
    /// Encodes support set data into a task representation vector, pooled over every support example.
    /// </summary>
    /// <param name="supportInput">The support set inputs.</param>
    /// <param name="supportOutput">The support set outputs.</param>
    /// <returns>A vector representing the task's characteristics.</returns>
    /// <remarks>
    /// <para>
    /// Each support example is encoded as its residual (target minus the base model's prediction, or the prediction
    /// itself when targets and predictions do not line up), and the encodings are mean-pooled over the support set,
    /// as CNAPs pools its context encodings (Requeima et al. 2019). The pooled vector is cut or padded (with its mean)
    /// to RepresentationDimension and passed through the learned encoder transform.
    /// </para>
    /// <para>
    /// This used to read the first RepresentationDimension values of the flattened residual, which with a
    /// representation as wide as one example is the first support example alone (#3034).
    /// </para>
    /// </remarks>
    private Vector<T> EncodeTask(TInput supportInput, TOutput supportOutput)
    {
        int representationDim = _cnapOptions.RepresentationDimension;
        var predictions = ClassifierOutputs<T>.AsRows(MetaModel.Predict(supportInput));
        int rows = predictions.Shape[0];
        int width = predictions.Shape[1];

        Tensor<T> encodings = predictions;
        if (rows > 0)
        {
            var targets = ClassifierOutputs<T>.AsRows(supportOutput);
            if (targets.Shape[0] == rows && targets.Shape[1] == width)
                encodings = Engine.TensorSubtract(targets, predictions);
            else if (_cnapOptions.UseClassMeanHead && CNAPClassMeanHead<T>.TryOneHot(supportOutput, rows, width, out var oneHot))
                encodings = Engine.TensorSubtract(oneHot, predictions);
        }

        var pooled = rows == 0
            ? new Vector<T>(width)
            : Engine.ReduceMean(encodings, new[] { 0 }, keepDims: false).ToVector();

        Vector<T> representation;
        if (pooled.Length >= representationDim)
        {
            representation = pooled.Length == representationDim ? pooled : pooled.GetSubVector(0, representationDim);
        }
        else
        {
            var fill = Engine.Fill(representationDim - pooled.Length, ComputeMeanPartial(pooled, pooled.Length));
            representation = pooled.Length > 0 ? Vector<T>.Concatenate(pooled, fill) : fill;
        }

        // Apply learned encoder transform
        return ApplyEncoderTransform(representation);
    }

    /// <summary>
    /// The class-mean head of a fast-weight-adapted model on the task's support set, or null for a regression task
    /// (<see cref="CNAPOptions{T, TInput, TOutput}.UseClassMeanHead"/> off) or support labels that are not class labels.
    /// The task type comes from the options, not from the label values: whole-number regression targets are not classes.
    /// </summary>
    private CNAPClassMeanHead<T>? BuildClassMeanHead(IFullModel<T, TInput, TOutput> taskModel, IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (!_cnapOptions.UseClassMeanHead) return null;
        var supportFeatures = ClassifierOutputs<T>.AsRows(taskModel.Predict(task.SupportInput));
        return CNAPClassMeanHead<T>.TryOneHot(task.SupportOutput, supportFeatures.Shape[0], null, out var oneHot)
            ? CNAPClassMeanHead<T>.Build(supportFeatures, oneHot)
            : null;
    }

    /// <summary>
    /// The task model's query loss: the configured loss of the class-mean head's probabilities for a classification
    /// task, otherwise the configured loss of the model's own output.
    /// </summary>
    private T TaskQueryLoss(IFullModel<T, TInput, TOutput> taskModel, IMetaLearningTask<T, TInput, TOutput> task)
    {
        var head = BuildClassMeanHead(taskModel, task);
        if (head is null) return ComputeLossFromOutput(taskModel.Predict(task.QueryInput), task.QueryOutput);
        var features = ClassifierOutputs<T>.AsRows(taskModel.Predict(task.QueryInput));
        return new CNAPClassMeanHeadLoss<T>(head, LossFunction).Value(features, task.QueryOutput);
    }

    /// <summary>
    /// Generates fast weights from the task representation.
    /// </summary>
    /// <param name="taskRepresentation">The encoded task representation.</param>
    /// <returns>Fast weights to be applied to the base model.</returns>
    private Vector<T> GenerateFastWeights(Vector<T> taskRepresentation)
    {
        int numModelParams = ParamModel.GetParameters().Length;

        // Apply adaptation network to generate fast weights
        // Simplified: linear projection with learned weights. Parameter i reads the weights
        // W[(i * R + j) mod |W|] for j < min(R, |rep|), the cyclic [numModelParams, R] table.
        int weightsPerParam = _cnapOptions.RepresentationDimension;
        int used = Math.Min(weightsPerParam, taskRepresentation.Length);
        var fastWeights = new Vector<T>(numModelParams);
        if (used > 0 && numModelParams > 0)
        {
            var table = ParameterModulation.Table(Engine, _adaptationNetworkWeights, numModelParams, weightsPerParam);
            if (used < weightsPerParam) table = ParameterModulation.Columns(Engine, table, 0, used);
            var representation = Tensor<T>.FromVector(
                taskRepresentation.Length == used ? taskRepresentation : taskRepresentation.GetSubVector(0, used), new[] { used, 1 });
            fastWeights = Engine.TensorMatMul(table, representation).ToVector();
        }

        // Apply scaling based on fast weight mode
        switch (_cnapOptions.FastWeightMode)
        {
            case FastWeightApplicationMode.Additive:
                fastWeights = Engine.Multiply(fastWeights, NumOps.FromDouble(_cnapOptions.FastWeightScale));
                break;

            case FastWeightApplicationMode.Multiplicative:
                // Generate scaling factors around 1.0
                fastWeights = Engine.Add(Engine.Fill(numModelParams, NumOps.One),
                    Engine.Multiply(fastWeights, NumOps.FromDouble(_cnapOptions.FastWeightScale * 0.1)));
                break;

            case FastWeightApplicationMode.FiLM:
                // FiLM style: will be interpreted as (gamma, beta) pairs
                break;

            default:
                // Master left the entries at zero for an unrecognised mode.
                fastWeights = new Vector<T>(numModelParams);
                break;
        }

        // Normalize fast weights if configured
        if (_cnapOptions.NormalizeFastWeights)
        {
            fastWeights = NormalizeFastWeights(fastWeights);
        }

        return fastWeights;
    }

    /// <summary>
    /// Applies fast weights to modify the model parameters.
    /// </summary>
    /// <param name="model">The model to modify.</param>
    /// <param name="fastWeights">The fast weights to apply.</param>
    private void ApplyFastWeights(IFullModel<T, TInput, TOutput> model, Vector<T> fastWeights)
    {
        var currentParams = InterfaceGuard.Parameterizable(model).GetParameters();

        if (currentParams.Length != fastWeights.Length)
        {
            // If sizes don't match, scale fast weights appropriately
            fastWeights = ResizeFastWeights(fastWeights, currentParams.Length);
        }

        var modifiedParams = new Vector<T>(currentParams.Length);

        switch (_cnapOptions.FastWeightMode)
        {
            case FastWeightApplicationMode.Additive:
                modifiedParams = (Vector<T>)Engine.Add(currentParams, fastWeights);
                break;

            case FastWeightApplicationMode.Multiplicative:
                modifiedParams = (Vector<T>)Engine.Multiply(currentParams, fastWeights);
                break;

            case FastWeightApplicationMode.FiLM:
                // For FiLM, interpret fast weights as alternating (gamma, beta)
                modifiedParams = ApplyFiLM(currentParams, fastWeights);
                break;
        }

        InterfaceGuard.Parameterizable(model).SetParameters(modifiedParams);
    }

    /// <summary>
    /// Normalizes fast weights to prevent explosion.
    /// </summary>
    /// <summary>
    /// Even entries p * (1 + gamma), odd entries p + beta, read as [n / 2, 2] (gamma, beta) pairs.
    /// </summary>
    private Vector<T> ApplyFiLM(Vector<T> parameters, Vector<T> fastWeights)
    {
        int n = parameters.Length;
        if (n == 0) return new Vector<T>(0);

        int pairs = (n + 1) / 2;
        var p = n == 2 * pairs ? parameters : Vector<T>.Concatenate(parameters, new Vector<T>(1));
        var f = n == 2 * pairs ? fastWeights.GetSubVector(0, n) : Vector<T>.Concatenate(fastWeights.GetSubVector(0, n), new Vector<T>(1));
        var pTable = Tensor<T>.FromVector(p, new[] { pairs, 2 });
        var fTable = Tensor<T>.FromVector(f, new[] { pairs, 2 });

        // Gamma (scaling)
        var scaled = Engine.TensorMultiply(
            ParameterModulation.Columns(Engine, pTable, 0, 1),
            Engine.TensorAddScalar(ParameterModulation.Columns(Engine, fTable, 0, 1), NumOps.One));

        // Beta (shift)
        var shifted = Engine.TensorAdd(ParameterModulation.Columns(Engine, pTable, 1, 1), ParameterModulation.Columns(Engine, fTable, 1, 1));

        var merged = Engine.Reshape(Engine.TensorConcatenate(new[] { scaled, shifted }, 1), new[] { 2 * pairs }).ToVector();
        return merged.Length == n ? merged : merged.GetSubVector(0, n);
    }

    private Vector<T> NormalizeFastWeights(Vector<T> weights)
    {
        // Compute L2 norm
        T normSquared = NumOps.Zero;
        normSquared = NumOps.Add(normSquared, Engine.DotProduct(weights, weights));

        double norm = Math.Sqrt(Math.Max(NumOps.ToDouble(normSquared), 1e-8));
        double maxNorm = _cnapOptions.FastWeightScale * Math.Sqrt(weights.Length);

        if (norm > maxNorm)
        {
            T scaleFactor = NumOps.FromDouble(maxNorm / norm);
            return (Vector<T>)Engine.Multiply(weights, scaleFactor);
        }

        return weights;
    }

    /// <summary>
    /// Computes gradients for the encoder and adaptation networks using finite differences.
    /// </summary>
    private (Vector<T> encoderGradients, Vector<T> adaptationGradients) ComputeNetworkGradients(
        IMetaLearningTask<T, TInput, TOutput> task,
        Vector<T> taskRepresentation,
        Vector<T> fastWeights,
        IFullModel<T, TInput, TOutput> taskModel,
        T currentLoss)
    {
        // Use finite differences for gradient computation
        double epsilon = 1e-5;
        T epsT = NumOps.FromDouble(epsilon);

        // Compute encoder gradients with scale factor for unbiased estimation
        var encoderGradients = new Vector<T>(_encoderWeights.Length);
        if (_encoderWeights.Length > 0)
        {
            var encSpan = _encoderWeights.AsWritableSpan();
            Vector<T> encPerturbed;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                encPerturbed = Engine.TensorAddScalar(Tensor<T>.FromVector(_encoderWeights), epsT).ToVector();
            }
            var encPerturbedSpan = encPerturbed.AsSpan();
            var encGradSpan = encoderGradients.AsWritableSpan();
            int encoderSampleCount = Math.Min(_encoderWeights.Length, 100);
            double encoderScaleFactor = (double)_encoderWeights.Length / encoderSampleCount;
            for (int i = 0; i < encoderSampleCount; i++)
            {
                int idx = encoderSampleCount > 0 ? (i * _encoderWeights.Length / encoderSampleCount) : i;

                // Perturb encoder weight
                T original = encSpan[idx];
                encSpan[idx] = encPerturbedSpan[idx];

                // Recompute with perturbed encoder
                var perturbedRep = EncodeTask(task.SupportInput, task.SupportOutput);
                var perturbedWeights = GenerateFastWeights(perturbedRep);
                var perturbedModel = CloneModel();
                ApplyFastWeights(perturbedModel, perturbedWeights);
                T perturbedLoss = TaskQueryLoss(perturbedModel, task);

                // Compute gradient with scale factor
                encGradSpan[idx] = FiniteDifference(perturbedLoss, currentLoss, epsilon, encoderScaleFactor);

                // Restore
                encSpan[idx] = original;
            }
        }

        // Compute adaptation network gradients with scale factor for unbiased estimation
        var adaptationGradients = new Vector<T>(_adaptationNetworkWeights.Length);
        if (_adaptationNetworkWeights.Length > 0)
        {
            var adaptSpan = _adaptationNetworkWeights.AsWritableSpan();
            Vector<T> adaptPerturbed;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                adaptPerturbed = Engine.TensorAddScalar(Tensor<T>.FromVector(_adaptationNetworkWeights), epsT).ToVector();
            }
            var adaptPerturbedSpan = adaptPerturbed.AsSpan();
            var adaptGradSpan = adaptationGradients.AsWritableSpan();
            int adaptSampleCount = Math.Min(_adaptationNetworkWeights.Length, 100);
            double adaptScaleFactor = (double)_adaptationNetworkWeights.Length / adaptSampleCount;
            for (int i = 0; i < adaptSampleCount; i++)
            {
                int idx = adaptSampleCount > 0 ? (i * _adaptationNetworkWeights.Length / adaptSampleCount) : i;

                // Perturb adaptation weight
                T original = adaptSpan[idx];
                adaptSpan[idx] = adaptPerturbedSpan[idx];

                // Recompute with perturbed adaptation network
                var perturbedWeights = GenerateFastWeights(taskRepresentation);
                var perturbedModel = CloneModel();
                ApplyFastWeights(perturbedModel, perturbedWeights);
                T perturbedLoss = TaskQueryLoss(perturbedModel, task);

                // Compute gradient with scale factor
                adaptGradSpan[idx] = FiniteDifference(perturbedLoss, currentLoss, epsilon, adaptScaleFactor);

                // Restore
                adaptSpan[idx] = original;
            }
        }

        return (encoderGradients, adaptationGradients);
    }

    /// <summary>
    /// Computes gradients for the base model parameters.
    /// </summary>
    /// <summary>((perturbed - current) / epsilon) * scale.</summary>
    private T FiniteDifference(T perturbedLoss, T currentLoss, double epsilon, double scale)
        => NumOps.Multiply(
            NumOps.Divide(NumOps.Subtract(perturbedLoss, currentLoss), NumOps.FromDouble(epsilon)),
            NumOps.FromDouble(scale));

    private Vector<T>? ComputeBaseModelGradients(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        Vector<T>? accumulatedGradients = null;

        foreach (var task in taskBatch.Tasks)
        {
            var taskModel = CloneModel();
            var taskRep = EncodeTask(task.SupportInput, task.SupportOutput);
            var fastWeights = GenerateFastWeights(taskRep);
            ApplyFastWeights(taskModel, fastWeights);

            // Compute gradients on query set, through the class-mean head for a classification task
            var head = BuildClassMeanHead(taskModel, task);
            var gradients = head is null
                ? ComputeGradients(taskModel, task.QueryInput, task.QueryOutput)
                : ClassMeanEpisodeGradients(taskModel, task, head);

            if (accumulatedGradients == null)
            {
                accumulatedGradients = gradients;
            }
            else
            {
                accumulatedGradients = (Vector<T>)Engine.Add(accumulatedGradients, gradients);
            }
        }

        if (accumulatedGradients != null)
        {
            T batchSize = NumOps.FromDouble(taskBatch.BatchSize);
            accumulatedGradients = (Vector<T>)Engine.Divide(accumulatedGradients, batchSize);
        }

        return accumulatedGradients;
    }

    /// <summary>
    /// The base-model gradient of a classification task's query loss, with the class means differentiated too: the
    /// support and query inputs run as one stacked batch, and the loss rebuilds the means from the support rows on the
    /// tape (<see cref="CNAPClassMeanHead{T}.EpisodeProbabilities"/>). The query loss <see cref="TaskQueryLoss"/>
    /// reports depends on the parameters through both, so a gradient of the queries against frozen means is not its
    /// gradient.
    /// </summary>
    private Vector<T> ClassMeanEpisodeGradients(
        IFullModel<T, TInput, TOutput> taskModel, IMetaLearningTask<T, TInput, TOutput> task, CNAPClassMeanHead<T> head)
    {
        Tensor<T> supportOneHot, queryOneHot;
        int supportRows, queryRows;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            supportRows = ClassifierOutputs<T>.AsRows(taskModel.Predict(task.SupportInput)).Shape[0];
            queryRows = ClassifierOutputs<T>.AsRows(taskModel.Predict(task.QueryInput)).Shape[0];
        }

        if (!CNAPClassMeanHead<T>.TryOneHot(task.SupportOutput, supportRows, head.Classes, out supportOneHot))
            throw new ArgumentException("The support labels are not class labels.", nameof(task));
        if (!CNAPClassMeanHead<T>.TryOneHot(task.QueryOutput, queryRows, head.Classes, out queryOneHot))
            throw new ArgumentException(
                $"The query labels are not class labels for {queryRows} examples over the support set's {head.Classes} classes.",
                nameof(task));

        var stackedInput = ClassifierOutputs<T>.StackRows(task.SupportInput, task.QueryInput);
        var stackedTarget = ClassifierOutputs<T>.ToOutput<TOutput>(new Tensor<T>(new[] { supportRows + queryRows, 1 }));
        var episodeLoss = new EmbeddingClassificationLoss<T>(
            features => CNAPClassMeanHead<T>.EpisodeProbabilities(features, supportOneHot, supportRows),
            LossFunction,
            queryOneHot);
        return ComputeGradients(taskModel, stackedInput, stackedTarget, episodeLoss);
    }

    /// <summary>
    /// Applies learned encoder transformation to the representation.
    /// </summary>
    private Vector<T> ApplyEncoderTransform(Vector<T> input)
    {
        // Element-wise multiply with cyclic weights, then SIMD tanh
        if (input.Length == 0) return new Vector<T>(0);
        var preActivation = ParameterModulation.Apply(Engine, input, _encoderWeights);

        return VectorTanh(preActivation);
    }

    /// <summary>
    /// Estimates the input/output dimension for the encoder.
    /// </summary>
    private int EstimateInputOutputDimension()
    {
        // Use model parameter count as a proxy
        return Math.Max(128, ParamModel.GetParameters().Length / 10);
    }

    /// <summary>
    /// Initializes weights using Xavier/He initialization.
    /// </summary>
    private Vector<T> InitializeWeights(int size)
    {
        if (size <= 0)
        {
            return new Vector<T>(0);
        }

        double scale = Math.Sqrt(2.0 / size);
        var raw = new double[size];

        for (int i = 0; i < size; i++)
        {
            // Xavier initialization
            raw[i] = (RandomGenerator.NextDouble() * 2.0 - 1.0) * scale;
        }

        return new Tensor<double>(raw, new[] { size }).Cast<T>().ToVector();
    }

    /// <summary>
    /// Resizes fast weights to match model parameter count.
    /// </summary>
    private Vector<T> ResizeFastWeights(Vector<T> fastWeights, int targetSize)
    {
        if (targetSize == 0) return new Vector<T>(0);

        // Interpolate or repeat: entry i reads floor(i * |w| / targetSize). The products stay far below 2^53,
        // so the double quotient floors to the integer quotient exactly.
        var positions = Engine.TensorFloor(Engine.TensorDivideScalar(
            Engine.TensorMultiplyScalar(Engine.TensorArange<double>(0, targetSize, 1), (double)fastWeights.Length),
            (double)targetSize));
        return Engine.TensorTake(Tensor<T>.FromVector(fastWeights), positions.Cast<int>()).ToVector();
    }

    /// <summary>
    /// Computes mean of first n elements of a vector.
    /// </summary>
    private T ComputeMeanPartial(Vector<T> vec, int n)
    {
        if (n <= 0) return NumOps.Zero;

        T sum = Engine.Sum(vec.Length == n ? vec : vec.GetSubVector(0, n));
        return NumOps.Divide(sum, NumOps.FromDouble(n));
    }
}
