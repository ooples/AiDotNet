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
/// Implementation of Meta-Collaborative Learning for cross-domain few-shot learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// Meta-Collaborative Learning maintains a set of domain-specific gradient momentum buffers
/// and uses gradient alignment (cosine similarity) between tasks to modulate cross-task
/// knowledge transfer. Tasks with well-aligned gradients reinforce each other's updates;
/// conflicting gradients are dampened via a PCGrad-inspired projection.
/// </para>
/// <para><b>Algorithm:</b>
/// <code>
/// Domain buffers: {m_1, ..., m_K} (one per domain slot)
///
/// For each meta-batch:
///   1. Compute per-task gradients g_τ
///   2. Assign each task to nearest domain slot by gradient cosine similarity
///   3. Update domain buffers: m_k ← β*m_k + (1-β)*mean(g_τ ∈ domain k)
///   4. Collaborative gradient for task τ:
///      g'_τ = g_τ + w_align * Σ_k sim(g_τ, m_k) * m_k  (positive alignment)
///      If sim(g_τ, m_k) &lt; 0: project out conflicting component (PCGrad)
///   5. Inner loop uses g'_τ, outer loop aggregates normally
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Gradient Surgery for Multi-Task Learning",
    "https://arxiv.org/abs/2001.06782",
    Year = 2020,
    Authors = "Tianhe Yu, Saurabh Kumar, Abhishek Gupta, Sergey Levine, Karol Hausman, Chelsea Finn")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class MetaCollaborativeAlgorithm<T, TInput, TOutput> : MetaLearnerBase<T, TInput, TOutput>
{

    private readonly MetaCollaborativeOptions<T, TInput, TOutput> _algoOptions;
    // Not readonly: re-derived from the meta-model when a restore installs one of another width (RebuildForMetaModel).
    private int _paramDim;

    /// <summary>Domain-specific gradient momentum buffers.</summary>
    [Buffer]
    // Not readonly: re-derived from the meta-model when a restore installs one of another width (RebuildForMetaModel).
    private Vector<T>[] _domainBuffers;

    /// <inheritdoc/>
    public override MetaLearningAlgorithmType AlgorithmType => MetaLearningAlgorithmType.MetaCollaborative;

    public MetaCollaborativeAlgorithm(MetaCollaborativeOptions<T, TInput, TOutput> options)
        : base((options ?? throw new ArgumentNullException(nameof(options))).MetaModel,
               options.LossFunction ?? ClassificationLossFor(options.MetaModel),
               options, options.DataLoader, options.MetaOptimizer, options.InnerOptimizer)
    {
        if (options.NumDomainSlots <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "NumDomainSlots must be positive.");

        _algoOptions = options;
        SizeForMetaModel();
    }

    /// <summary>Sizes the per-domain gradient buffers to the meta-model's parameter count.</summary>
    [System.Diagnostics.CodeAnalysis.MemberNotNull(nameof(_domainBuffers))]
    private void SizeForMetaModel()
    {
        _paramDim = ParamModel.GetParameters().Length;

        _domainBuffers = new Vector<T>[_algoOptions.NumDomainSlots];
        for (int k = 0; k < _algoOptions.NumDomainSlots; k++)
            _domainBuffers[k] = new Vector<T>(_paramDim);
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
        var initParams = ParamModel.GetParameters();
        var tasks = taskBatch.Tasks;

        // Compute initial gradients for all tasks
        var taskGrads = new List<Vector<T>>();
        foreach (var task in tasks)
        {
            ParamModel.SetParameters(initParams);
            taskGrads.Add(ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput)));
        }

        // Assign tasks to domain slots and update buffers
        var assignments = AssignToDomains(taskGrads);
        UpdateDomainBuffers(taskGrads, assignments);

        // Inner loop with collaborative gradients
        for (int tIdx = 0; tIdx < tasks.Length; tIdx++)
        {
            var task = tasks[tIdx];
            var adaptedParams = initParams.Clone();

            for (int step = 0; step < _algoOptions.AdaptationSteps; step++)
            {
                ParamModel.SetParameters(adaptedParams);
                var grad = ClipGradients(ComputeGradients(MetaModel, task.SupportInput, task.SupportOutput));

                // Apply collaborative modulation
                var collabGrad = ComputeCollaborativeGradient(grad, tIdx);
                adaptedParams = ApplyInnerGradients(adaptedParams, collabGrad, _algoOptions.InnerLearningRate, step == 0);
            }

            ParamModel.SetParameters(adaptedParams);
            var queryLoss = ComputeLossFromOutput(MetaModel.Predict(task.QueryInput), task.QueryOutput);
            losses.Add(queryLoss);
            metaGradients.Add(ClipGradients(ComputeGradients(MetaModel, task.QueryInput, task.QueryOutput)));
        }

        // Outer loop
        ApplyOuterUpdate(initParams, metaGradients, _algoOptions.OuterLearningRate);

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

            // Use domain buffers for collaborative adaptation
            var collabGrad = ComputeCollaborativeGradientFromBuffers(grad);
            adaptedParams = ApplyInnerGradients(adaptedParams, collabGrad, _algoOptions.InnerLearningRate, step == 0);
        }

        ParamModel.SetParameters(initParams);
        return new AdaptedMetaModel<T, TInput, TOutput>(MetaModel, adaptedParams);
    }

    /// <summary>
    /// Assigns each task to the domain slot with highest gradient cosine similarity.
    /// </summary>
    private int[] AssignToDomains(List<Vector<T>> taskGrads)
    {
        var assignments = new int[taskGrads.Count];
        bool buffersInitialized = false;
        for (int k = 0; k < _algoOptions.NumDomainSlots; k++)
        {
            if (L2NormSquared(_domainBuffers[k]) > 1e-10) { buffersInitialized = true; break; }
        }

        for (int t = 0; t < taskGrads.Count; t++)
        {
            if (!buffersInitialized)
            {
                assignments[t] = t % _algoOptions.NumDomainSlots;
                continue;
            }

            double bestSim = double.NegativeInfinity;
            int bestSlot = 0;
            for (int k = 0; k < _algoOptions.NumDomainSlots; k++)
            {
                double sim = CosineSimilarity(taskGrads[t], _domainBuffers[k]);
                if (sim > bestSim) { bestSim = sim; bestSlot = k; }
            }
            assignments[t] = bestSlot;
        }
        return assignments;
    }

    /// <summary>
    /// Updates domain buffers with EMA of assigned task gradients.
    /// </summary>
    private void UpdateDomainBuffers(List<Vector<T>> taskGrads, int[] assignments)
    {
        double beta = _algoOptions.GradientMomentum;
        var counts = new int[_algoOptions.NumDomainSlots];
        var sums = new Vector<T>[_algoOptions.NumDomainSlots];
        for (int k = 0; k < _algoOptions.NumDomainSlots; k++)
            sums[k] = new Vector<T>(_paramDim);

        for (int t = 0; t < taskGrads.Count; t++)
        {
            int k = assignments[t];
            counts[k]++;
            sums[k] = Engine.Add(sums[k], Fit(taskGrads[t]));
        }

        // buffer_k = beta * buffer_k + (1 - beta) * mean of the slot's task gradients, written in place
        T betaT = NumOps.FromDouble(beta);
        double oneMinusBeta = 1.0 - beta;
        for (int k = 0; k < _algoOptions.NumDomainSlots; k++)
        {
            if (counts[k] > 0)
            {
                UpdateSingleDomainBuffer(k, sums[k], counts[k], betaT, oneMinusBeta);
            }
        }
    }

    private void UpdateSingleDomainBuffer(int slot, Vector<T> sum, int count, T betaT, double oneMinusBeta)
    {
        var updated = Engine.Add(
            Engine.Multiply(_domainBuffers[slot], betaT),
            Engine.Multiply(sum, NumOps.FromDouble(oneMinusBeta / count)));
        updated.CopyTo(_domainBuffers[slot].AsWritableSpan());
    }

    /// <summary>The first paramDim entries of a vector.</summary>
    private Vector<T> Fit(Vector<T> vector)
        => vector.Length == _paramDim ? vector : vector.GetSubVector(0, _paramDim);

    /// <summary>
    /// Computes collaborative gradient: adds aligned domain signals, projects out conflicting ones.
    /// </summary>
    private Vector<T> ComputeCollaborativeGradient(Vector<T> taskGrad, int _taskIdx)
    {
        var result = Fit(taskGrad).Clone();

        for (int k = 0; k < _algoOptions.NumDomainSlots; k++)
        {
            var buffer = _domainBuffers[k];
            double sim = CosineSimilarity(taskGrad, buffer);
            if (sim > 0)
            {
                // Positive alignment: add domain buffer signal
                result = Engine.Add(result, Engine.Multiply(buffer, NumOps.FromDouble(_algoOptions.AlignmentWeight * sim)));
            }
            else if (sim < -0.1)
            {
                // PCGrad: project out conflicting component
                double bufNorm = L2NormSquared(buffer);
                if (bufNorm > 1e-10)
                {
                    T proj = NumOps.Divide(Engine.DotProduct(result, buffer), Engine.DotProduct(buffer, buffer));
                    result = Engine.Subtract(result, Engine.Multiply(buffer, proj));
                }
            }
        }

        return result;
    }

    private Vector<T> ComputeCollaborativeGradientFromBuffers(Vector<T> grad)
    {
        return ComputeCollaborativeGradient(grad, -1);
    }
}
