using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation.Strategies;

/// <summary>
/// Hybrid distillation strategy that combines multiple distillation strategies with configurable weights.
/// </summary>
/// <typeparam name="T">The numeric type for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <para><b>For Production Use:</b> This strategy allows you to combine multiple distillation approaches
/// (response-based, feature-based, attention-based, etc.) in a single training run. Each strategy
/// contributes to the total loss based on its configured weight.</para>
///
/// <para><b>Example Use Case:</b>
/// For transformer distillation, combine:
/// - 40% Response-based (output matching)
/// - 30% Attention-based (attention pattern matching)
/// - 30% Feature-based (intermediate layer matching)
/// This gives you comprehensive knowledge transfer at multiple levels.</para>
///
/// <para><b>Benefits:</b>
/// - Leverages multiple knowledge transfer mechanisms simultaneously
/// - Weights can be tuned based on validation performance
/// - More robust than single-strategy distillation
/// - Commonly used in SOTA models like TinyBERT, MobileBERT</para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Compression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Distilling the Knowledge in a Neural Network",
    "https://arxiv.org/abs/1503.02531",
    Year = 2015,
    Authors = "Geoffrey Hinton, Oriol Vinyals, Jeff Dean")]
[ComponentType(ComponentType.DistillationStrategy)]
[PipelineStage(PipelineStage.Training)]
public class HybridDistillationStrategy<T> : DistillationStrategyBase<T>
{
    private readonly (IDistillationStrategy<T> Strategy, double Weight)[] _strategies;
    private readonly bool _allSupportTensorExecution;
    private readonly bool _allSupportCompiledPlan;

    /// <summary>
    /// Initializes a new instance of the HybridDistillationStrategy class.
    /// </summary>
    /// <param name="strategies">Array of (strategy, weight) tuples. Weights should sum to 1.0.</param>
    /// <param name="temperature">Temperature for strategies that don't specify their own.</param>
    /// <param name="alpha">Alpha for strategies that don't specify their own.</param>
    /// <exception cref="ArgumentException">Thrown if weights don't sum to approximately 1.0 or strategies is empty.</exception>
    /// <remarks>
    /// <para>Example:
    /// <code>
    /// var hybrid = new HybridDistillationStrategy&lt;double&gt;(
    ///     new[] {
    ///         (new DistillationLoss&lt;double&gt;(3.0, 0.3), 0.4),        // 40% response
    ///         (new AttentionDistillationStrategy&lt;double&gt;(...), 0.3),  // 30% attention
    ///         (new FeatureDistillationStrategy&lt;double&gt;(...), 0.3)     // 30% features
    ///     }
    /// );
    /// </code>
    /// </para>
    /// </remarks>
    public HybridDistillationStrategy(
        (IDistillationStrategy<T> Strategy, double Weight)[] strategies,
        double temperature = 3.0,
        double alpha = 0.3)
        : base(temperature, alpha)
    {
        if (strategies == null || strategies.Length == 0)
            throw new ArgumentException("At least one strategy must be provided", nameof(strategies));

        var snapshot = ((IDistillationStrategy<T> Strategy, double Weight)[])strategies.Clone();
        double weightSum = 0.0;
        for (int i = 0; i < snapshot.Length; i++)
        {
            var (strategy, weight) = snapshot[i];
            if (strategy is null)
                throw new ArgumentNullException(nameof(strategies), $"Strategy at index {i} cannot be null.");
            // Prompt-in-the-loop distillation scores nothing on the student's output: its loss is the prompt loop the
            // trainer attaches for a top-level strategy, which a hybrid's child never gets, so the child would train nothing.
            if (strategy is PromptInTheLoopDistillationStrategy<T>)
                throw new ArgumentException(
                    $"Strategy at index {i} is a PromptInTheLoopDistillationStrategy, whose loss is computed in the prompt "
                    + "loop the trainer runs only for a top-level strategy. Configure it as KnowledgeDistillationOptions.Strategy "
                    + "itself, not as a hybrid's child.", nameof(strategies));
            if (weight < 0 || weight > 1 || double.IsNaN(weight))
                throw new ArgumentException($"Weights must be between 0 and 1, got {weight}", nameof(strategies));
            weightSum += weight;
        }

        if (Math.Abs(weightSum - 1.0) > 1e-6)
            throw new ArgumentException($"Strategy weights must sum to 1.0, got {weightSum}", nameof(strategies));

        // A private snapshot: the cached capabilities below describe these children, so a caller's later write to its
        // array must not swap a child under them.
        _strategies = snapshot;
        bool allTensor = true;
        bool allCompiled = true;
        for (int i = 0; i < _strategies.Length; i++)
        {
            if (_strategies[i].Strategy is ITensorDistillationStrategy<T> tensorStrategy && tensorStrategy.SupportsTensorExecution)
            {
                if (!tensorStrategy.SupportsCompiledTrainingPlan)
                    allCompiled = false;
            }
            else
            {
                allTensor = false;
                allCompiled = false;
            }
        }
        _allSupportTensorExecution = allTensor;
        _allSupportCompiledPlan = allCompiled;
    }

    /// <inheritdoc />
    /// <remarks>
    /// Only this type's own tensor objective is known to match its matrix <c>ComputeLoss</c>/<c>ComputeGradient</c>. A
    /// derived strategy that overrides those would otherwise be trained against this type's objective instead, so a
    /// subclass opts in by overriding this property once its tensor path matches its matrix overrides.
    /// </remarks>
    public override bool SupportsTensorExecution => _allSupportTensorExecution && GetType() == typeof(HybridDistillationStrategy<T>);

    /// <inheritdoc />
    public override bool SupportsCompiledTrainingPlan => SupportsTensorExecution && _allSupportCompiledPlan;

    /// <inheritdoc />
    public override Tensor<T> ComputeLossTensor(
        Tensor<T> studentBatchOutput,
        Tensor<T> teacherBatchOutput,
        Tensor<T>? trueLabelsBatch = null,
        Tensor<int>? trueLabelIndices = null)
    {
        if (!SupportsTensorExecution)
        {
            return base.ComputeLossTensor(studentBatchOutput, teacherBatchOutput, trueLabelsBatch, trueLabelIndices);
        }

        Tensor<T>? totalLoss = null;
        for (int i = 0; i < _strategies.Length; i++)
        {
            if (_strategies[i].Weight == 0.0)
                continue;
            var tensorSub = (ITensorDistillationStrategy<T>)_strategies[i].Strategy;
            var subLoss = tensorSub.ComputeLossTensor(studentBatchOutput, teacherBatchOutput, trueLabelsBatch, trueLabelIndices);
            var weighted = ScaleTensorLoss(subLoss, _strategies[i].Weight);
            totalLoss = totalLoss is null ? weighted : Engine.TensorAdd(totalLoss, weighted);
        }

        return totalLoss ?? new Tensor<T>(Array.Empty<int>());
    }

    private Tensor<T> ScaleTensorLoss(Tensor<T> loss, double weight)
        => weight == 1.0 ? loss : Engine.TensorMultiplyScalar(loss, NumOps.FromDouble(weight));

    /// <summary>
    /// Computes combined loss from all strategies.
    /// </summary>
    public override T ComputeLoss(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
    {
        ValidateOutputDimensions(studentBatchOutput, teacherBatchOutput);
        ValidateLabelDimensions(studentBatchOutput, trueLabelsBatch);

        T totalLoss = NumOps.Zero;

        foreach (var (strategy, weight) in _strategies)
        {
            T strategyLoss = strategy.ComputeLoss(studentBatchOutput, teacherBatchOutput, trueLabelsBatch);
            T weightedLoss = NumOps.Multiply(strategyLoss, NumOps.FromDouble(weight));
            totalLoss = NumOps.Add(totalLoss, weightedLoss);
        }

        return totalLoss;
    }

    /// <summary>
    /// Computes combined gradient from all strategies.
    /// </summary>
    public override Matrix<T> ComputeGradient(Matrix<T> studentBatchOutput, Matrix<T> teacherBatchOutput, Matrix<T>? trueLabelsBatch = null)
    {
        ValidateOutputDimensions(studentBatchOutput, teacherBatchOutput);
        ValidateLabelDimensions(studentBatchOutput, trueLabelsBatch);

        int batchSize = studentBatchOutput.Rows;
        int outputDim = studentBatchOutput.Columns;
        var totalGradient = new Matrix<T>(batchSize, outputDim);

        // Initialize to zero
        for (int r = 0; r < batchSize; r++)
        {
            for (int c = 0; c < outputDim; c++)
            {
                totalGradient[r, c] = NumOps.Zero;
            }
        }

        foreach (var (strategy, weight) in _strategies)
        {
            var strategyGradient = strategy.ComputeGradient(studentBatchOutput, teacherBatchOutput, trueLabelsBatch);

            for (int r = 0; r < batchSize; r++)
            {
                for (int c = 0; c < outputDim; c++)
                {
                    T weightedGrad = NumOps.Multiply(strategyGradient[r, c], NumOps.FromDouble(weight));
                    totalGradient[r, c] = NumOps.Add(totalGradient[r, c], weightedGrad);
                }
            }
        }

        return totalGradient;
    }

    /// <summary>
    /// Gets the individual strategies and their weights.
    /// </summary>
    /// <returns>A copy: the hybrid's configuration is fixed at construction.</returns>
    public (IDistillationStrategy<T> Strategy, double Weight)[] GetStrategies()
        => ((IDistillationStrategy<T> Strategy, double Weight)[])_strategies.Clone();
}
