using AiDotNet.Tensors.Engines.Autodiff;
using System.Linq;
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
/// Implementation of VERSA (Versatile and Efficient Few-shot Learning) for few-shot learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// VERSA uses an amortization network that takes aggregated support set features and produces
/// task-specific classifier parameters in a single forward pass. No inner-loop optimization
/// is required, making adaptation extremely fast.
/// </para>
/// <para><b>For Beginners:</b> VERSA works like a "classifier factory":
///
/// **How it works:**
/// 1. Feed support examples through the feature extractor to get features
/// 2. Aggregate features per class (e.g., compute class means)
/// 3. Feed aggregated features through the amortization network
/// 4. The amortization network outputs classifier weights (instantly!)
/// 5. Use those weights to classify query examples
///
/// **Analogy:**
/// Imagine a car factory that can produce custom cars:
/// - You describe what you want (support examples)
/// - The factory immediately produces a car matching your specs (classifier)
/// - No iterative refinement needed - it's a single manufacturing step
///
/// **Compared to other methods:**
/// - MAML: "Let me practice on these examples for 5 rounds" (iterative)
/// - R2-D2: "Let me solve a math equation" (closed-form but still per-task)
/// - VERSA: "I've been trained to instantly know what classifier you need" (amortized)
///
/// **Key benefit:** Amortization generalizes across tasks, so VERSA doesn't need to
/// solve each task from scratch - it recognizes patterns in support sets.
/// </para>
/// <para><b>Algorithm - VERSA:</b>
/// <code>
/// # Components
/// f_theta = feature_extractor         # Shared backbone
/// g_phi = amortization_network        # Produces classifier weights from support features
///
/// # Meta-training
/// for each meta-iteration:
///     for each task T_i in batch:
///         # 1. Extract features
///         z_s = f_theta(support_x)        # Support features
///         z_q = f_theta(query_x)          # Query features
///
///         # 2. Aggregate per class
///         c_k = mean(z_s[class == k])     # Class prototypes from features
///
///         # 3. Amortize: produce classifier weights
///         W = g_phi(concat(c_1, ..., c_K)) # [d, num_classes]
///
///         # 4. Classify query examples
///         predictions = z_q @ W
///         meta_loss_i = loss(predictions, query_y)
///
///     # Update both backbone and amortization network
///     theta = theta - beta * grad(meta_loss, theta)
///     phi = phi - beta * grad(meta_loss, phi)
/// </code>
/// </para>
/// <para>
/// Reference: Gordon, J., Bronskill, J., Bauer, M., Nowozin, S., &amp; Turner, R. E. (2019).
/// Meta-Learning Probabilistic Inference for Prediction. ICLR 2019.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Meta-Learning Probabilistic Inference for Prediction",
    "https://arxiv.org/abs/1805.09921",
    Year = 2019,
    Authors = "Gordon, J., Bronskill, J., Bauer, M., Nowozin, S., & Turner, R. E.")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class VERSAAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly VERSAOptions<T, TInput, TOutput> _versaOptions;

    /// <summary>
    /// Amortization network parameters that produce classifier weights from support features.
    /// </summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T> _amortizationParams = new Vector<T>(0);

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.VERSA;

    /// <summary>
    /// Initializes a new VERSA meta-learner.
    /// </summary>
    /// <param name="options">Configuration options for VERSA.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a new VERSA meta-learner with:
    /// - A feature extractor (MetaModel) for converting inputs to features
    /// - An amortization network (initialized here) for producing classifiers
    /// Both are jointly trained during meta-training.
    /// </para>
    /// </remarks>
    public VERSAAlgorithm(VERSAOptions<T, TInput, TOutput> options)
        : base(
            options.MetaModel,
            options.LossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossFunction(NeuralNetworkTaskType.MultiClassClassification),
            options,
            options.DataLoader,
            options.MetaOptimizer,
            options.InnerOptimizer,
            optimizerUse: MetaLearnerOptimizerUse.Outer)
    {
        _versaOptions = options;
    }

    /// <summary>The number of weight samples the probabilistic predictive averages over (Gordon et al. 2019 use L = 10).</summary>
    private const int PredictiveSamples = 10;

    /// <summary>The amortization network's layout for the current embedding width.</summary>
    [AiDotNet.Attributes.Scratch]
    private HeadLayout? _layout;

    /// <summary>The settings the layout was built with.</summary>
    [AiDotNet.Attributes.Scratch]
    private VersaSettings _settings;

    /// <summary>
    /// Builds the amortization network for embedding width <c>d</c>: an attention-pooling vector <c>[d, 1]</c> when
    /// <see cref="VERSAOptions{T, TInput, TOutput}.AggregationMethod"/> is <c>"attention"</c>, then an MLP
    /// <c>d -> AmortizationHiddenDim</c> (<c>AmortizationNumLayers - 1</c> hidden layers, at least one) emitting each
    /// class's weight vector and bias <c>(d + 1)</c>, or their means and log variances <c>2 (d + 1)</c> when
    /// probabilistic.
    /// </summary>
    private protected override void AllocateHead(int[] layout)
    {
        int width = layout[0];
        string aggregation = (_versaOptions.AggregationMethod ?? "mean").Trim().ToLowerInvariant();
        if (aggregation != "mean" && aggregation != "sum" && aggregation != "attention")
            throw new ArgumentException($"Unknown VERSA aggregation method '{_versaOptions.AggregationMethod}'; use mean, sum or attention.");
        bool probabilistic = _versaOptions.UseProbabilistic;
        int hiddenLayers = Math.Max(1, _versaOptions.AmortizationNumLayers - 1);
        var head = new HeadLayout();
        int first = 0;
        if (aggregation == "attention")
        {
            head.Add(width, 1);
            first = 1;
        }

        HeadOps<T>.AddMlp(head, width, Math.Max(1, _versaOptions.AmortizationHiddenDim), (probabilistic ? 2 : 1) * (width + 1), hiddenLayers);
        _layout = head;
        _settings = new VersaSettings(aggregation, probabilistic, hiddenLayers, first, _versaOptions.AmortizationDropout);
        _amortizationParams = head.Initialize<T>(RandomGenerator);
    }

    /// <summary>
    /// Meta-trains the embedding network and the amortization network together: each episode's classifier is generated
    /// from its support set, the queries are scored by it, and the query loss reaches both (with dropout on the
    /// amortization network's hidden layers).
    /// </summary>
    public override T MetaTrain(TaskBatch<T, TInput, TOutput> taskBatch)
    {
        EnsureEmbeddingHead(taskBatch);
        var layout = _layout ?? throw new InvalidOperationException("The amortization network was not allocated.");
        var settings = _settings;
        var seeds = RandomHelper.CreateSeededRandom(RandomGenerator.Next());
        var (loss, head) = MetaTrainThroughHead(
            taskBatch, _versaOptions.OuterLearningRate, new[] { _amortizationParams },
            p =>
            {
                // One seed per task, so every evaluation of the task's head draws the same dropout masks and noise.
                int seed = seeds.Next();
                return (support, query) => Head(support, query, layout.Split(p[0]), settings, seed, training: true);
            });
        _amortizationParams = head[0];
        return loss;
    }

    /// <summary>
    /// Adapts with no gradient steps, as VERSA does: a copy of the trained amortization network generates the
    /// classifier from the support set (no dropout), and the adapted model scores queries with it, one column per
    /// support class.
    /// </summary>
    public override IModel<TInput, TOutput, ModelMetadata<T>> Adapt(IMetaLearningTask<T, TInput, TOutput> task)
    {
        if (task == null) throw new ArgumentNullException(nameof(task));
        EnsureHeadLayout(EmbeddingWidth(task.SupportInput));
        var weights = (_layout ?? throw new InvalidOperationException("The amortization network was not allocated."))
            .Split(Tensor<T>.FromVector(_amortizationParams.Clone()));
        var settings = _settings;
        int seed = RandomGenerator.Next();
        return new FewShotHeadModel<T, TInput, TOutput>(MetaModel, task.SupportInput, task.SupportOutput,
            (support, query) => Head(support, query, weights, settings, seed, training: false));
    }

    /// <summary>
    /// The amortized classifier (Gordon et al. 2019). Each class's support features are pooled (mean, sum, or a learned
    /// attention-weighted mean); the amortization network maps the pooled vector to the class's weights <c>w_c</c> and
    /// bias <c>b_c</c>. Deterministic: logits <c>q . w_c + b_c</c>. Probabilistic: the network gives a Gaussian over
    /// <c>(w_c, b_c)</c>; with the local reparameterization the logit is Gaussian with mean <c>q . mu_w + mu_b</c> and
    /// variance <c>q^2 . s2_w + s2_b</c>, and the logits are <c>log mean_l softmax(a_l)</c> over
    /// <see cref="PredictiveSamples"/> draws.
    /// </summary>
    private static Tensor<T> Head(
        FewShotSupport<T> support, Tensor<T> query, Tensor<T>[] p, VersaSettings settings, int seed, bool training)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var random = RandomHelper.CreateSeededRandom(seed);
        int width = support.Embeddings.Shape[1];
        var pooled = Pool(support, p, settings);
        var h = pooled;
        int index = settings.First;
        for (int l = 0; l < settings.HiddenLayers; l++)
        {
            h = HeadOps<T>.Relu(HeadOps<T>.Linear(h, p[index], p[index + 1]));
            if (training && settings.Dropout > 0) h = engine.TensorMultiply(h, DropoutMask(h.Shape[0], h.Shape[1], settings.Dropout, random));
            index += 2;
        }

        var generated = HeadOps<T>.Linear(h, p[index], p[index + 1]);
        int classes = generated.Shape[0];
        var meanWeights = engine.TensorSlice(generated, new[] { 0, 0 }, new[] { classes, width });
        var meanBias = engine.TensorSlice(generated, new[] { 0, width }, new[] { classes, 1 });
        var mean = engine.TensorAdd(
            engine.TensorMatMul(query, engine.TensorTranspose(meanWeights)),
            engine.TensorBroadcastTo(engine.TensorTranspose(meanBias), new[] { query.Shape[0], classes }));
        if (!settings.Probabilistic) return mean;

        var varWeights = engine.TensorExp(engine.TensorSlice(generated, new[] { 0, width + 1 }, new[] { classes, width }));
        var varBias = engine.TensorExp(engine.TensorSlice(generated, new[] { 0, 2 * width + 1 }, new[] { classes, 1 }));
        var variance = engine.TensorAdd(
            engine.TensorMatMul(engine.TensorMultiply(query, query), engine.TensorTranspose(varWeights)),
            engine.TensorBroadcastTo(engine.TensorTranspose(varBias), new[] { query.Shape[0], classes }));
        var std = engine.TensorSqrt(engine.TensorAddScalar(variance, ops.FromDouble(1e-12)));
        Tensor<T>? total = null;
        for (int sample = 0; sample < PredictiveSamples; sample++)
        {
            var noise = Gaussian(query.Shape[0], classes, random);
            var probabilities = engine.Softmax(engine.TensorAdd(mean, engine.TensorMultiply(std, noise)), axis: 1);
            total = total is null ? probabilities : engine.TensorAdd(total, probabilities);
        }

        var average = engine.TensorMultiplyScalar(total ?? mean, ops.FromDouble(1.0 / PredictiveSamples));
        return engine.TensorLog(engine.TensorClampMin(average, ops.FromDouble(1e-12)));
    }

    /// <summary>Each class's pooled support features, <c>[classes, d]</c>.</summary>
    private static Tensor<T> Pool(FewShotSupport<T> support, Tensor<T>[] p, VersaSettings settings)
    {
        var engine = AiDotNetEngine.Current;
        var membership = support.Episode.Membership;
        switch (settings.Aggregation)
        {
            case "sum":
                return engine.TensorMatMul(membership, support.Embeddings);
            case "attention":
            {
                // softmax over each class's own rows of the score e_i . a, shifted by a constant for stability.
                var scores = engine.TensorMatMul(support.Embeddings, p[0]);
                var max = engine.StopGradient(engine.ReduceMax(scores, new[] { 0 }, keepDims: true, out _));
                var weights = engine.TensorExp(engine.TensorSubtract(scores, engine.TensorBroadcastTo(max, scores._shape)));
                var numerator = engine.TensorMatMul(membership, engine.TensorMultiply(support.Embeddings, engine.TensorBroadcastTo(weights, support.Embeddings._shape)));
                var denominator = engine.TensorMatMul(membership, weights);
                return engine.TensorDivide(numerator, engine.TensorBroadcastTo(denominator, numerator._shape));
            }
            default:
                return support.Prototypes();
        }
    }

    /// <summary>An inverted-dropout mask: each entry is 0 with probability <paramref name="rate"/>, else <c>1 / (1 - rate)</c>.</summary>
    private static Tensor<T> DropoutMask(int rows, int cols, double rate, Random random)
    {
        var mask = new double[rows * cols];
        double keep = 1.0 / (1.0 - rate);
        for (int i = 0; i < mask.Length; i++) mask[i] = random.NextDouble() < rate ? 0.0 : keep;
        return new Tensor<double>(mask, new[] { rows, cols }).Cast<T>();
    }

    /// <summary>Standard normal noise <c>[rows, cols]</c> (Box-Muller).</summary>
    private static Tensor<T> Gaussian(int rows, int cols, Random random)
    {
        var noise = new double[rows * cols];
        for (int i = 0; i < noise.Length; i++)
        {
            double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
            noise[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }

        return new Tensor<double>(noise, new[] { rows, cols }).Cast<T>();
    }

    /// <summary>The amortization network's configuration, captured when its layout is built.</summary>
    private readonly struct VersaSettings
    {
        internal VersaSettings(string aggregation, bool probabilistic, int hiddenLayers, int first, double dropout)
        {
            Aggregation = aggregation;
            Probabilistic = probabilistic;
            HiddenLayers = hiddenLayers;
            First = first;
            Dropout = dropout;
        }

        internal string Aggregation { get; }

        internal bool Probabilistic { get; }

        internal int HiddenLayers { get; }

        internal int First { get; }

        internal double Dropout { get; }
    }
}
