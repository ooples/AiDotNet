using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Models;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Data.Structures;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// Implementation of BOIL (Body Only update in Inner Loop) meta-learning algorithm.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <typeparam name="TInput">The input data type (e.g., Matrix&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <typeparam name="TOutput">The output data type (e.g., Vector&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <remarks>
/// <para>
/// BOIL (Oh et al., ICLR 2021) is ANIL's mirror image: each task adapts only the body - the meta-model, which
/// embeds every example - while the head (the final linear classifier) stays frozen in the inner loop.
/// "MAML usually sets alpha = alpha_b = alpha_h (!= 0), ANIL sets alpha_b = 0 and alpha_h != 0, and BOIL sets
/// alpha_b != 0 and alpha_h = 0" (Sec. 3.2); the outer loop meta-updates body and head together. The frozen head
/// forces representation change: to solve a new task the body must move the features, not the head the
/// decision boundary.
/// </para>
/// <para>
/// <b>Per example, exact.</b> The body embeds each row into a FeatureDimension-wide representation and the head
/// scores each row. The inner loop steps the body on the support loss through the frozen head; the outer loop
/// differentiates the query loss through every inner step - body Hessian-vector products, and the head's cross
/// term through each step's support gradient - taken as central differences of gradients, two evaluations per
/// step. UseFirstOrder drops the second-order terms.
/// </para>
/// <para>
/// <b>Beyond the paper, off by default.</b> <see cref="BOILOptions{T,TInput,TOutput}.BodyAdaptationFraction"/>
/// adapts only the top fraction of the body's layers - BOIL's own analysis finds representation change in the
/// high-level body and reuse in the low and middle layers. <see cref="BOILOptions{T,TInput,TOutput}.UseLayerwiseLearningRates"/>
/// meta-learns one inner learning rate per body layer and per inner step, MAML++'s LSLR (Antoniou et al. 2019),
/// on the same exact meta-gradient.
/// </para>
/// <para>
/// <b>For Beginners:</b> BOIL keeps the "decision maker" (the head) fixed while it adapts to a new task and
/// re-tunes the "feature extractor" (the body) instead, so each task teaches the model new ways of looking at
/// its inputs.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("BOIL: Towards Representation Change for Few-shot Learning",
    "https://arxiv.org/abs/2008.08882",
    Year = 2021,
    Authors = "Jaehoon Oh, Hyungjun Yoo, ChangHwan Kim, Se-Young Yun")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class BOILAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{
    private readonly BOILOptions<T, TInput, TOutput> _boilOptions;

    /// <summary>The head's weights W, <c>[NumClasses x FeatureDimension]</c> row-major: frozen per task, meta-learned.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _headWeights;

    /// <summary>The head's bias b, <c>[NumClasses]</c>.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _headBias;

    /// <summary>
    /// Learned inner learning rates, one per body layer and inner step (<c>[AdaptationSteps x layers]</c>); empty
    /// when UseLayerwiseLearningRates is off.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _layerStepRates;

    /// <summary>The body's layers as contiguous ranges of its flat parameter vector.</summary>
    private readonly (int Offset, int Count)[] _layers;

    /// <summary>Which of <see cref="_layers"/> the inner loop adapts: the top BodyAdaptationFraction of them.</summary>
    private readonly bool[] _adaptedLayers;

    /// <summary>
    /// The layer each body parameter belongs to, built once from <see cref="_layers"/> (which never changes) so
    /// the per-step rate expansion does not rebuild a parameter-sized index. It is an integer lookup derived
    /// entirely from the model's layer layout, rebuilt by every constructor, so it is scratch: not trained,
    /// not counted and not saved.
    /// </summary>
    [Scratch]
    private readonly Tensor<int> _layerIndex;

    /// <summary>
    /// Initializes a new instance of the BOILAlgorithm class.
    /// </summary>
    /// <param name="options">BOIL configuration options containing the model and all hyperparameters.</param>
    /// <exception cref="ArgumentNullException">Thrown when options is null.</exception>
    /// <exception cref="ArgumentException">Thrown when a size or the adaptation fraction is out of range.</exception>
    /// <example>
    /// <code>
    /// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(inputFeatures: 4, outputSize: 2);
    /// var myNeuralNetwork = new NeuralNetwork&lt;double&gt;(architecture);
    /// // Create BOIL with minimal configuration
    /// var options = new BOILOptions&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(myNeuralNetwork);
    /// var boil = new BOILAlgorithm&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(options);
    ///
    /// // Create BOIL with custom configuration
    /// var options2 = new BOILOptions&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(myNeuralNetwork)
    /// {
    ///     AdaptationSteps = 5,
    ///     InnerLearningRate = 0.01,
    ///     NumClasses = 5,
    ///     BodyAdaptationFraction = 0.5
    /// };
    /// var boil2 = new BOILAlgorithm&lt;double, Tensor&lt;double&gt;, Tensor&lt;double&gt;&gt;(options2);
    /// </code>
    /// </example>
    public BOILAlgorithm(BOILOptions<T, TInput, TOutput> options)
        : base(
            options?.MetaModel ?? throw new ArgumentNullException(nameof(options), "MetaModel must be set in options."),
            options.LossFunction ?? new CrossEntropyWithLogitsLoss<T>(),
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _boilOptions = options;
        if (options.NumClasses <= 0)
            throw new ArgumentException("NumClasses must be positive.", nameof(options));
        if (options.FeatureDimension <= 0)
            throw new ArgumentException("FeatureDimension must be positive.", nameof(options));
        if (options.BodyAdaptationFraction <= 0 || options.BodyAdaptationFraction > 1)
            throw new ArgumentException("BodyAdaptationFraction must lie in (0, 1].", nameof(options));

        _headWeights = InitializeHeadWeights();
        _headBias = new Vector<T>(options.NumClasses);
        _layers = BodyLayers(options.MetaModel, InterfaceGuard.Parameterizable(options.MetaModel).GetParameters().Length);
        _adaptedLayers = TopLayers(_layers.Length, options.BodyAdaptationFraction);
        _layerIndex = LayerIndex();
        _layerStepRates = options.UseLayerwiseLearningRates ? InitialLayerStepRates() : new Vector<T>(0);
    }

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.BOIL;

    /// <summary>
    /// Performs one meta-training step: body-only adaptation per task, then one update of the body, the head and
    /// (when learned) the per-layer rates from the query losses.
    /// </summary>
    /// <param name="taskBatch">A batch of tasks to meta-train on, each containing support and query sets.</param>
    /// <returns>The average query loss across the batch, after adaptation.</returns>
    /// <exception cref="ArgumentException">Thrown when the task batch is null or empty.</exception>
    /// <remarks>
    /// This used to treat each task's whole batch as one example, estimate body gradients by one-sided finite
    /// differences on at most 100 sampled parameters scaled up to stand for the rest, estimate head gradients the
    /// same way, and compute its "second-order" gradient by re-running the whole adaptation once per sampled
    /// parameter. Its layer-wise rates assumed the first half of the flat parameter vector was the early layers.
    /// </remarks>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        if (taskBatch == null || taskBatch.BatchSize == 0)
        {
            throw new ArgumentException("Task batch cannot be null or empty.", nameof(taskBatch));
        }

        var metaBody = ParamModel.GetParameters();
        Vector<T>? bodyGradient = null, weightGradient = null, biasGradient = null, rateGradient = null;
        T totalLoss = NumOps.Zero;
        try
        {
            foreach (var task in taskBatch.Tasks)
            {
                var (loss, body, weights, bias, rates) = TaskMetaGradient(task, metaBody);
                totalLoss = NumOps.Add(totalLoss, loss);
                bodyGradient = Accumulate(bodyGradient, body);
                weightGradient = Accumulate(weightGradient, weights);
                biasGradient = Accumulate(biasGradient, bias);
                rateGradient = Accumulate(rateGradient, rates);
            }
        }
        finally
        {
            ParamModel.SetParameters(metaBody);
        }

        T batchSize = NumOps.FromDouble(taskBatch.BatchSize);
        bodyGradient = Scale(bodyGradient ?? new Vector<T>(metaBody.Length), batchSize);
        weightGradient = Scale(weightGradient ?? new Vector<T>(_headWeights.Length), batchSize);
        biasGradient = Scale(biasGradient ?? new Vector<T>(_headBias.Length), batchSize);
        rateGradient = Scale(rateGradient ?? new Vector<T>(_layerStepRates.Length), batchSize);

        if (_boilOptions.GradientClipThreshold.HasValue && _boilOptions.GradientClipThreshold.Value > 0)
        {
            double threshold = _boilOptions.GradientClipThreshold.Value;
            bodyGradient = ClipGradients(bodyGradient, threshold);
            weightGradient = ClipGradients(weightGradient, threshold);
            biasGradient = ClipGradients(biasGradient, threshold);
            if (rateGradient.Length > 0) rateGradient = ClipGradients(rateGradient, threshold);
        }

        double beta = _boilOptions.OuterLearningRate;
        var updated = ApplyOuterGradients(beta, (metaBody, bodyGradient), (_headWeights, weightGradient),
            (_headBias, biasGradient), (_layerStepRates, rateGradient));
        ParamModel.SetParameters(updated[0]);
        _headWeights = updated[1];
        _headBias = updated[2];
        _layerStepRates = updated[3];

        return NumOps.Divide(totalLoss, batchSize);
    }

    /// <summary>
    /// One task's query loss after body-only adaptation, and the exact gradient of that loss with respect to the
    /// body's initialisation, the head, and the per-layer per-step rates.
    /// </summary>
    private (T Loss, Vector<T> Body, Vector<T> Weights, Vector<T> Bias, Vector<T> Rates) TaskMetaGradient(
        IMetaLearningTask<T, TInput, TOutput> task, Vector<T> metaBody)
    {
        var supportLabels = ClassifierOutputs<T>.Labels(task.SupportOutput, _boilOptions.NumClasses);
        var queryLabels = ClassifierOutputs<T>.Labels(task.QueryOutput, _boilOptions.NumClasses);

        var (adapted, trace) = AdaptBody(metaBody, task.SupportInput, task.SupportOutput, record: true);

        var (loss, weights, bias) = HeadLossAndGradient(Embed(adapted, task.QueryInput), queryLabels, _headWeights, _headBias);
        var lambda = BodyGradient(adapted, task.QueryInput, task.QueryOutput, regularize: false);
        var rates = new Vector<T>(_layerStepRates.Length);
        int layerCount = _layers.Length;
        var rateRows = _layerStepRates.Length > 0 && layerCount > 0 ? new Vector<T>?[_layerStepRates.Length / layerCount] : null;
        var layerIndex = rateRows is not null ? _layerIndex : null;

        // Walk the inner loop back. body_{k+1} = body_k - A_k o g_k with g_k the support gradient; the adjoint lambda
        // of body_{k+1} gives each learned rate -sum_layer(g_k o lambda), sends -d/dhead (g_k . A_k o lambda) to the
        // head, and (I - H_k A_k) lambda back to body_k.
        for (int k = trace.Count - 1; k >= 0; k--)
        {
            var (stepBody, stepGradient) = trace[k];
            if (rateRows is not null && layerIndex is not null)
            {
                rateRows[k] = LayerRateGradient(stepGradient, lambda, layerIndex);
            }

            if (_boilOptions.UseFirstOrder) continue;

            var direction = Hadamard(RateVector(k), lambda);
            double eps = DifferenceStep(stepBody, direction);
            if (eps == 0) continue;

            var plus = Shift(stepBody, direction, eps);
            var minus = Shift(stepBody, direction, -eps);

            var (_, headPlusWeights, headPlusBias) = HeadLossAndGradient(
                Embed(plus, task.SupportInput), supportLabels, _headWeights, _headBias);
            var (_, headMinusWeights, headMinusBias) = HeadLossAndGradient(
                Embed(minus, task.SupportInput), supportLabels, _headWeights, _headBias);
            weights = Combine(weights, headPlusWeights, headMinusWeights, -1.0 / (2 * eps));
            bias = Combine(bias, headPlusBias, headMinusBias, -1.0 / (2 * eps));

            var bodyPlus = BodyGradient(plus, task.SupportInput, task.SupportOutput, regularize: true);
            var bodyMinus = BodyGradient(minus, task.SupportInput, task.SupportOutput, regularize: true);
            lambda = Combine(lambda, bodyPlus, bodyMinus, -1.0 / (2 * eps));
        }

        if (rateRows is not null)
        {
            // Steps the trace did not reach keep a zero rate gradient.
            var rows = new List<Vector<T>>(rateRows.Length);
            foreach (var row in rateRows) rows.Add(row ?? new Vector<T>(layerCount));
            rates = Vector<T>.Concatenate(rows);
        }

        return (loss, lambda, weights, bias, rates);
    }

    /// <summary>
    /// One step's learned-rate gradient, -sum over each adapted layer of g_k o lambda (zero for layers the inner loop
    /// leaves alone), as a per-layer vector.
    /// </summary>
    private Vector<T> LayerRateGradient(Vector<T> stepGradient, Vector<T> lambda, Tensor<int> layerIndex)
    {
        var products = Tensor<T>.FromVector(Engine.Multiply(stepGradient, lambda));
        var layerSums = Engine.ScatterAdd(products, layerIndex, 0, _layers.Length).ToVector();
        return Engine.Negate(Engine.Multiply(layerSums, AdaptedLayerMask()));
    }

    /// <summary>The layer each body parameter belongs to; the layers tile the parameter vector in order.</summary>
    private Tensor<int> LayerIndex()
    {
        int length = _layers.Length == 0 ? 0 : _layers[_layers.Length - 1].Offset + _layers[_layers.Length - 1].Count;
        var index = new int[length];
        for (int l = 0; l < _layers.Length; l++)
        {
            var (offset, count) = _layers[l];
            for (int i = offset; i < offset + count; i++) index[i] = l;
        }

        return new Tensor<int>(index, new[] { length });
    }

    /// <summary>1 for each layer the inner loop adapts, 0 otherwise.</summary>
    private Vector<T> AdaptedLayerMask()
    {
        var ones = Tensor<T>.FromVector(Engine.Fill(_layers.Length, NumOps.One));
        return Engine.TensorWhere(_adaptedLayers, ones, Engine.TensorZerosLike(ones)).ToVector();
    }

    /// <summary>
    /// Adapts the meta-learned model to a new task by only updating the body.
    /// </summary>
    /// <param name="task">The new task containing support set examples for adaptation.</param>
    /// <returns>A model with its own copy of the adapted body and the frozen head.</returns>
    /// <exception cref="ArgumentNullException">Thrown when task is null.</exception>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null)
        {
            throw new ArgumentNullException(nameof(task));
        }

        var metaBody = ParamModel.GetParameters();
        try
        {
            var (adapted, _) = AdaptBody(metaBody, task.SupportInput, task.SupportOutput, record: false);
            return new BOILModel<T, TInput, TOutput>(
                MetaModel, adapted, CloneVector(_headWeights), CloneVector(_headBias), _boilOptions);
        }
        finally
        {
            ParamModel.SetParameters(metaBody);
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The configured loss on <c>[rows, NumClasses]</c> scores against one class index per example; the base's
    /// version flattened both to vectors, which for cross-entropy scores the whole batch as ONE distribution.
    /// </remarks>
    protected override T ComputeLossFromOutput(TOutput predictions, TOutput expectedOutput)
    {
        var labels = ClassifierOutputs<T>.Labels(expectedOutput, _boilOptions.NumClasses);
        var scores = ClassifierOutputs<T>.ScoreRows(predictions, labels.Length);
        using var noGrad = new NoGradScope<T>();
        return LossFunction.ComputeTapeLoss(scores, labels)[0];
    }

    #region Test hooks

    /// <summary>One task's query loss and exact meta-gradient from the current state, for gradient checks.</summary>
    internal (T Loss, Vector<T> Body, Vector<T> Weights, Vector<T> Bias, Vector<T> Rates) TaskMetaGradientForTesting(
        IMetaLearningTask<T, TInput, TOutput> task)
    {
        var metaBody = ParamModel.GetParameters();
        try
        {
            return TaskMetaGradient(task, metaBody);
        }
        finally
        {
            ParamModel.SetParameters(metaBody);
        }
    }

    /// <summary>One task's query loss after adaptation from the current state.</summary>
    internal T TaskLossForTesting(IMetaLearningTask<T, TInput, TOutput> task)
    {
        var metaBody = ParamModel.GetParameters();
        try
        {
            var (adapted, _) = AdaptBody(metaBody, task.SupportInput, task.SupportOutput, record: false);
            return HeadLossAndGradient(
                Embed(adapted, task.QueryInput),
                ClassifierOutputs<T>.Labels(task.QueryOutput, _boilOptions.NumClasses),
                _headWeights, _headBias).Loss;
        }
        finally
        {
            ParamModel.SetParameters(metaBody);
        }
    }

    /// <summary>Gets or sets a copy of the head's weights (for tests).</summary>
    internal Vector<T> HeadWeightsForTesting { get => CloneVector(_headWeights); set => _headWeights = CloneVector(value); }

    /// <summary>Gets or sets a copy of the head's bias (for tests).</summary>
    internal Vector<T> HeadBiasForTesting { get => CloneVector(_headBias); set => _headBias = CloneVector(value); }

    /// <summary>Gets or sets a copy of the learned per-layer per-step rates (for tests).</summary>
    internal Vector<T> LayerStepRatesForTesting { get => CloneVector(_layerStepRates); set => _layerStepRates = CloneVector(value); }

    #endregion

    #region Body

    /// <summary>
    /// Body-only inner loop: SGD on the support loss through the frozen head, from <paramref name="start"/>. With
    /// <paramref name="record"/> it keeps each step's starting body and support gradient for the reverse pass.
    /// </summary>
    private (Vector<T> Body, List<(Vector<T> Body, Vector<T> Gradient)> Trace) AdaptBody(
        Vector<T> start, TInput supportInput, TOutput supportLabels, bool record)
    {
        var body = CloneVector(start);
        var trace = new List<(Vector<T> Body, Vector<T> Gradient)>(record ? _boilOptions.AdaptationSteps : 0);
        for (int k = 0; k < _boilOptions.AdaptationSteps; k++)
        {
            var gradient = BodyGradient(body, supportInput, supportLabels, regularize: true);
            if (record) trace.Add((body, gradient));
            body = Subtract(body, Hadamard(RateVector(k), gradient));
        }

        return (body, trace);
    }

    /// <summary>
    /// The body's gradient of the configured loss through the head at the given body parameters, plus the body's
    /// L2 penalty when asked. The head is composed into the loss the body differentiates.
    /// </summary>
    private Vector<T> BodyGradient(Vector<T> body, TInput input, TOutput labels, bool regularize)
    {
        ParamModel.SetParameters(body);
        var weights = WeightsTensor(_headWeights);
        var bias = Tensor<T>.FromVector(_headBias);
        var composed = new EmbeddingClassificationLoss<T>(
            embeddings => EmbeddingClassificationLoss<T>.LinearHead(CheckWidth(embeddings), weights, bias), LossFunction);
        var gradient = ComputeGradients(MetaModel, input, labels, composed);

        if (regularize && _boilOptions.BodyL2Regularization > 0)
        {
            T strength = NumOps.FromDouble(_boilOptions.BodyL2Regularization);
            gradient = Engine.Add(gradient, Engine.Multiply(body, strength));
        }

        return gradient;
    }

    /// <summary>The body's per-example embeddings at the given body parameters, <c>[rows, FeatureDimension]</c>.</summary>
    private Tensor<T> Embed(Vector<T> body, TInput input)
    {
        ParamModel.SetParameters(body);
        Tensor<T> embeddings;
        using (new NoGradScope<T>())
        {
            embeddings = ClassifierOutputs<T>.AsRows(MetaModel.Predict(input));
        }

        return CheckWidth(embeddings);
    }

    /// <summary>
    /// The embeddings, once they are known to be as wide as the head reads. Checked wherever the head meets them - the
    /// composed loss reaches the head before any plain forward pass does.
    /// </summary>
    /// <exception cref="InvalidOperationException">The body's per-example width is not FeatureDimension.</exception>
    private Tensor<T> CheckWidth(Tensor<T> embeddings)
    {
        int width = embeddings.Shape.Length == 2 ? embeddings.Shape[1] : -1;
        if (width != _boilOptions.FeatureDimension)
        {
            throw new InvalidOperationException(
                $"The body emits {width}-wide embeddings per example but FeatureDimension is "
                + $"{_boilOptions.FeatureDimension}. FeatureDimension is the width of the representation the head "
                + "reads - the body's per-example output width.");
        }

        return embeddings;
    }

    /// <summary>
    /// The per-parameter inner learning rate at step <paramref name="step"/>: the layer's learned rate (or the
    /// shared inner rate) inside adapted layers, zero in layers the inner loop leaves alone.
    /// </summary>
    private Vector<T> RateVector(int step)
    {
        if (_layers.Length == 0) return new Vector<T>(0);

        // Each layer's rate (zero outside adapted layers), spread over that layer's parameters.
        var layerRates = _layerStepRates.Length > 0
            ? _layerStepRates.GetSubVector(step * _layers.Length, _layers.Length)
            : Engine.Fill(_layers.Length, NumOps.FromDouble(_boilOptions.InnerLearningRate));
        var masked = Tensor<T>.FromVector(Engine.Multiply(layerRates, AdaptedLayerMask()));
        return Engine.TensorIndexSelect(masked, _layerIndex, 0).ToVector();
    }

    /// <summary>
    /// The body's layers as ranges of its flat parameter vector: the trainable layers an ILayeredModel reports
    /// when they tile the vector exactly, otherwise the whole body as one layer.
    /// </summary>
    private static (int Offset, int Count)[] BodyLayers(IFullModel<T, TInput, TOutput> body, int length)
    {
        if (body is ILayeredModel<T> layered)
        {
            var layers = layered.GetAllLayerInfo()
                .Where(info => info.IsTrainable && info.ParameterCount > 0)
                .OrderBy(info => info.ParameterOffset)
                .Select(info => (Offset: info.ParameterOffset, Count: (int)info.ParameterCount))
                .ToArray();

            int next = 0;
            bool tiles = layers.Length > 0;
            foreach (var (offset, count) in layers)
            {
                if (offset != next) { tiles = false; break; }
                next += count;
            }

            if (tiles && next == length) return layers;
        }

        return new[] { (0, length) };
    }

    /// <summary>The top <paramref name="fraction"/> of <paramref name="layerCount"/> layers, at least one.</summary>
    private static bool[] TopLayers(int layerCount, double fraction)
    {
        var adapted = new bool[layerCount];
        int top = Math.Max(1, (int)Math.Ceiling(fraction * layerCount - 1e-9));
        for (int l = layerCount - top; l < layerCount; l++) adapted[l] = true;
        return adapted;
    }

    /// <summary>
    /// Initial per-layer per-step rates: the inner learning rate, scaled by EarlyLayerLrMultiplier in the lower half
    /// of the layers. From there the outer loop learns them.
    /// </summary>
    private Vector<T> InitialLayerStepRates()
    {
        int steps = _boilOptions.AdaptationSteps;
        int layers = _layers.Length;
        if (steps <= 0 || layers == 0) return new Vector<T>(Math.Max(steps, 0) * layers);

        // Every step uses the same per-layer rates: the lower half of the layers (with more than one) scaled.
        int early = layers > 1 ? layers / 2 : 0;
        T rate = NumOps.FromDouble(_boilOptions.InnerLearningRate);
        T earlyRate = NumOps.FromDouble(_boilOptions.InnerLearningRate * _boilOptions.EarlyLayerLrMultiplier);
        var row = early > 0
            ? Vector<T>.Concatenate(Engine.Fill(early, earlyRate), Engine.Fill(layers - early, rate))
            : Engine.Fill(layers, rate);
        return ParameterModulation.Cycle(Engine, row, steps * layers);
    }

    #endregion

    #region Head

    private Tensor<T> WeightsTensor(Vector<T> weights)
        => Tensor<T>.FromVector(weights).Reshape(_boilOptions.NumClasses, _boilOptions.FeatureDimension);

    /// <summary>The configured loss of the head on fixed embeddings, and its exact gradient with respect to W and b.</summary>
    private (T Loss, Vector<T> Weights, Vector<T> Bias) HeadLossAndGradient(
        Tensor<T> embeddings, Tensor<T> labels, Vector<T> weights, Vector<T> bias)
    {
        Tensor<T> logits;
        using (new NoGradScope<T>())
        {
            logits = EmbeddingClassificationLoss<T>.LinearHead(embeddings, WeightsTensor(weights), Tensor<T>.FromVector(bias));
        }

        var (loss, logitGradient) = LossFunctionExtensions.ComputeLossAndGradient(LossFunction, logits, labels);

        int rows = embeddings.Shape[0];
        int classes = _boilOptions.NumClasses;
        int width = _boilOptions.FeatureDimension;

        // dL/dW = G^T H and dL/db = column sums of G, with G = dL/dlogits [rows, classes] and H [rows, width].
        var g = Engine.Reshape(logitGradient, new[] { rows, classes });
        var weightGradient = Engine.TensorMatMul(
            Engine.TensorTranspose(g), Engine.Reshape(embeddings, new[] { rows, width })).ToVector();
        var biasGradient = Engine.ReduceSum(g, new[] { 0 }, false).ToVector();

        return (loss, weightGradient, biasGradient);
    }

    /// <summary>Initial head weights, uniform in <c>[-s, s]</c> with <c>s = sqrt(2 / FeatureDimension)</c>.</summary>
    private Vector<T> InitializeHeadWeights()
    {
        int size = _boilOptions.FeatureDimension * _boilOptions.NumClasses;
        double scale = Math.Sqrt(2.0 / _boilOptions.FeatureDimension);
        var raw = new double[size];
        for (int i = 0; i < size; i++)
        {
            raw[i] = (RandomGenerator.NextDouble() * 2.0 - 1.0) * scale;
        }

        return new Tensor<double>(raw, new[] { size }).Cast<T>().ToVector();
    }

    #endregion

    #region Vector arithmetic

    /// <summary>The central-difference step along a direction: small relative to the point, zero with no direction.</summary>
    private static double DifferenceStep(Vector<T> point, Vector<T> direction)
    {
        var engine = AiDotNetEngine.Current;

        var wideDirection = direction.AsTensor().Cast<double>().ToVector();
        var widePoint = point.AsTensor().Cast<double>().ToVector();
        double directionNorm = Math.Sqrt(engine.DotProduct(wideDirection, wideDirection));
        double pointNorm = engine.DotProduct(widePoint, widePoint);
        return directionNorm == 0 ? 0 : 1e-5 * (1.0 + Math.Sqrt(pointNorm)) / directionNorm;
    }

    private static Vector<T> Hadamard(Vector<T> a, Vector<T> b)
    {
        return AiDotNetEngine.Current.Multiply(a, b);
    }

    private static Vector<T> Subtract(Vector<T> a, Vector<T> b)
    {
        return AiDotNetEngine.Current.Subtract(a, b);
    }

    private static Vector<T> Shift(Vector<T> values, Vector<T> direction, double step)
    {
        var engine = AiDotNetEngine.Current;
        return engine.Add(values, engine.Multiply(direction, NumOps.FromDouble(step)));
    }

    /// <summary><c>baseline + scale * (plus - minus)</c>.</summary>
    private static Vector<T> Combine(Vector<T> baseline, Vector<T> plus, Vector<T> minus, double scale)
    {
        var engine = AiDotNetEngine.Current;
        return engine.Add(baseline, engine.Multiply(engine.Subtract(plus, minus), NumOps.FromDouble(scale)));
    }

    private Vector<T> Accumulate(Vector<T>? sum, Vector<T> values)
    {
        if (sum is null) return CloneVector(values);
        return Engine.Add(sum, values);
    }

    private static Vector<T> Scale(Vector<T> values, T divisor)
    {
        return AiDotNetEngine.Current.Divide(values, divisor);
    }

    /// <summary>Clones a vector.</summary>
    /// <remarks>An instance member: the coverage suite reaches it by reflection over instance methods.</remarks>
    private Vector<T> CloneVector(Vector<T> source)
    {
        return source.Clone();
    }

    #endregion
}
