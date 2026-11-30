using System;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet;

public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>
    /// Builds the per-batch training step for a streaming run configured with
    /// <see cref="ConfigureKnowledgeDistillation"/>, or returns <c>null</c> when distillation is not configured.
    /// </summary>
    /// <exception cref="NotSupportedException">The student does not expose its gradient.</exception>
    private Func<TInput[], TOutput[], T>? CreateStreamingDistillationStep()
    {
        if (_configuredDistillationStrategy is not null && _knowledgeDistillationOptions is null)
        {
            _knowledgeDistillationOptions = new KnowledgeDistillationOptions<T, TInput, TOutput>
            {
                Strategy = _configuredDistillationStrategy,
            };
        }

        var kd = _knowledgeDistillationOptions;
        if (kd is null)
        {
            return null;
        }

        var model = _model ?? throw new InvalidOperationException("Streaming training requires a configured model.");
        if (model is not IGradientComputable<T, TInput, TOutput> student)
        {
            throw new NotSupportedException(
                $"ConfigureKnowledgeDistillation requires a gradient-computable student, but model " +
                $"'{model.GetType().Name}' does not implement IGradientComputable<T, TInput, TOutput>. " +
                "Use a neural-network student, or drive distillation manually post-build via " +
                "AiModelResult.KnowledgeDistillationOptions.");
        }

        var (teacherForward, scopedTeacherForward, teacherUsesCompiledPlan) = ResolveTeacherForward(kd);
        DistillationLossAdapter<T>? lossAdapterSlot = null;
        DistillationLossAdapter<T> AdapterForClasses(int outputClasses)
            => lossAdapterSlot ??= new DistillationLossAdapter<T>(
                DistillationStrategyFactory<T>.ResolveStrategyForOutputWidth(
                    kd.Strategy, kd.Temperature, kd.Alpha,
                    outputClasses: outputClasses,
                    kd.SparseTopK, kd.SparseTopKMinimumClasses));

        var numOps = MathHelper.GetNumericOperations<T>();
        double effectiveLr = _optimizer?.GetOptions()?.InitialLearningRate ?? kd.LearningRate;
        T learningRate = numOps.FromDouble(effectiveLr);
        int maxSubBatchSize = Math.Max(1, kd.BatchSize);

        var nnStudent = student as NeuralNetworks.NeuralNetworkBase<T>;
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? tensorGradOptimizer =
            (object?)_optimizer as IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>;
        if (nnStudent is not null && _optimizer is null)
        {
            tensorGradOptimizer = new Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                nnStudent,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = effectiveLr,
                    UseAMSGrad = false,
                });
        }

        var typedGradOptimizer = _optimizer as IGradientBasedOptimizer<T, TInput, TOutput>;
        bool allowSparsePreExtraction = kd.FreezeTeacher && nnStudent is not null && tensorGradOptimizer is not null;
        bool teacherWarmedUp = false;

        return (inputs, targets) =>
        {
            if (inputs.Length == 0)
            {
                return numOps.Zero;
            }

            T lossSum = numOps.Zero;
            int lossBatches = 0;

            for (int start = 0; start < inputs.Length; start += maxSubBatchSize)
            {
                int count = Math.Min(maxSubBatchSize, inputs.Length - start);
                var sampleInputs = new Tensor<T>[count];
                var sampleTargets = new Tensor<T>[count];
                for (int j = 0; j < count; j++)
                {
                    if (inputs[start + j] is not Tensor<T> si || targets[start + j] is not Tensor<T> st)
                    {
                        throw new NotSupportedException(
                            "Knowledge distillation requires tensor-shaped training data (Tensor<T> inputs and " +
                            $"targets); this build supplied {typeof(TInput).Name}/{typeof(TOutput).Name}.");
                    }
                    sampleInputs[j] = si;
                    sampleTargets[j] = st;
                }

                Tensor<T> inputBatch = TryStackTensorBatch(sampleInputs, out var stackedInputs) && stackedInputs is not null
                    ? stackedInputs
                    : sampleInputs[0];
                Tensor<T>? targetBatch = TryStackTensorBatch(sampleTargets, out var stackedTargets) && stackedTargets is not null
                    ? stackedTargets
                    : (count == 1 ? sampleTargets[0] : null);

                var (effectiveTeacherOutput, lossAdapter, disposeEffectiveTarget, disposableTopIndices) = ExecuteTeacherForDistillationBatch(
                    teacherForward,
                    scopedTeacherForward,
                    teacherUsesCompiledPlan,
                    AdapterForClasses,
                    inputBatch,
                    kd.FreezeTeacher,
                    allowSparsePreExtraction,
                    ref teacherWarmedUp);

                try
                {
                    lossAdapter.CurrentTrueLabel = null;
                    lossAdapter.CurrentTrueLabelIndices = null;
                    lossAdapter.CurrentTrueLabelBatch = targetBatch;

                    if (nnStudent is not null && tensorGradOptimizer is not null)
                    {
                        T stepLoss = nnStudent.TrainDistillationBatch(
                            inputBatch,
                            effectiveTeacherOutput,
                            lossAdapter,
                            tensorGradOptimizer);
                        lossSum = AddLossScalars(lossSum, stepLoss);
                        lossBatches++;
                    }
                    else
                    {
                        var typedInput = (TInput)(object)inputBatch;
                        if (model.Predict(typedInput) is Tensor<T> predictedBatch)
                        {
                            lossSum = AddLossScalars(lossSum, lossAdapter.CalculateBatchLoss(predictedBatch, effectiveTeacherOutput));
                            lossBatches++;
                        }

                        var gradients = student.ComputeGradients(typedInput, (TOutput)(object)effectiveTeacherOutput, lossAdapter);
                        if (typedGradOptimizer is not null)
                        {
                            typedGradOptimizer.ApplyGradients(gradients, model);
                        }
                        else
                        {
                            student.ApplyGradients(gradients, learningRate);
                        }
                    }
                }
                finally
                {
                    if (disposableTopIndices is not null)
                    {
                        lossAdapter.ClearPreExtractedSparseTeacherTargets();
                        disposableTopIndices.Dispose();
                    }

                    if (disposeEffectiveTarget && !ReferenceEquals(effectiveTeacherOutput, inputBatch))
                    {
                        effectiveTeacherOutput.Dispose();
                    }
                }
            }

            return lossBatches > 0 ? numOps.Divide(lossSum, numOps.FromDouble(lossBatches)) : numOps.Zero;
        };
    }

    /// <summary>
    /// Executes the teacher forward pass (under <see cref="NoGradScope{T}"/> when frozen) and, when sparse Top-K
    /// distillation is active, extracts compact <c>(topProbs, topIndices)</c> immediately so full-vocabulary
    /// teacher logits are recycled before student forward+backward executes.
    /// </summary>
    private static (
        Tensor<T> EffectiveTeacherTarget,
        DistillationLossAdapter<T> Adapter,
        bool DisposeEffectiveTarget,
        Tensor<int>? DisposableTopIndices)
        ExecuteTeacherForDistillationBatch(
        Func<Tensor<T>, Tensor<T>> teacherForward,
        Action<Tensor<T>, Action<Tensor<T>>>? scopedTeacherForward,
        bool teacherUsesCompiledPlan,
        Func<int, DistillationLossAdapter<T>> adapterFactory,
        Tensor<T> inputBatch,
        bool freezeTeacher,
        bool allowSparsePreExtraction,
        ref bool teacherWarmedUp)
    {
        if (!freezeTeacher)
        {
            var unFrozenLogits = BroadcastSingleSampleTeacherIfNeeded(inputBatch, teacherForward(inputBatch));
            int classes = unFrozenLogits.Shape.Length > 0
                ? unFrozenLogits.Shape[unFrozenLogits.Shape.Length - 1]
                : unFrozenLogits.Length;
            var adapter = adapterFactory(classes);
            adapter.ClearPreExtractedSparseTeacherTargets();
            return (unFrozenLogits, adapter, false, null);
        }

        using var noGrad = new NoGradScope<T>();
        if (teacherUsesCompiledPlan && scopedTeacherForward is not null)
        {
            Tensor<T>? scopedTarget = null;
            DistillationLossAdapter<T>? scopedAdapter = null;
            bool disposeScopedTarget = false;
            Tensor<int>? scopedTopIndices = null;

            try
            {
                scopedTeacherForward(inputBatch, rawLogits =>
                {
                    var shapedLogits = BroadcastSingleSampleTeacherIfNeeded(inputBatch, rawLogits);
                    int classes = shapedLogits.Shape.Length > 0
                        ? shapedLogits.Shape[shapedLogits.Shape.Length - 1]
                        : shapedLogits.Length;
                    var adp = adapterFactory(classes);
                    scopedAdapter = adp;
                    if (allowSparsePreExtraction
                        && adp.Strategy is SparseTopKTailBucketDistillationStrategy<T> { SupportsTensorExecution: true } sparse
                        && sparse.TopK < classes)
                    {
                        var (topProbs, topIndices) = sparse.ExtractTopKTargetsTensor(shapedLogits);
                        if (!ReferenceEquals(shapedLogits, rawLogits)
                            && !ReferenceEquals(shapedLogits, inputBatch)
                            && !ReferenceEquals(shapedLogits, topProbs))
                        {
                            shapedLogits.Dispose();
                        }

                        try
                        {
                            adp.SetPreExtractedSparseTeacherTargets(topIndices, classes);
                        }
                        catch
                        {
                            topIndices.Dispose();
                            topProbs.Dispose();
                            throw;
                        }

                        scopedTarget = topProbs;
                        disposeScopedTarget = true;
                        scopedTopIndices = topIndices;
                        return;
                    }

                    adp.ClearPreExtractedSparseTeacherTargets();
                    if (ReferenceEquals(shapedLogits, rawLogits))
                    {
                        scopedTarget = Inference.CompiledNeuralPredictor<T>.ClonePlanOutput(rawLogits);
                        disposeScopedTarget = true;
                    }
                    else
                    {
                        scopedTarget = shapedLogits;
                        disposeScopedTarget = !ReferenceEquals(shapedLogits, inputBatch);
                    }
                });
            }
            catch
            {
                scopedTopIndices?.Dispose();
                if (disposeScopedTarget && scopedTarget is not null && !ReferenceEquals(scopedTarget, inputBatch))
                {
                    scopedTarget.Dispose();
                }

                throw;
            }

            teacherWarmedUp = true;
            if (scopedTarget is not null && scopedAdapter is not null)
            {
                return (scopedTarget, scopedAdapter, disposeScopedTarget, scopedTopIndices);
            }
        }

        if (!teacherWarmedUp || teacherUsesCompiledPlan)
        {
            bool ownsCompiledLogits = teacherUsesCompiledPlan;
            var directLogits = BroadcastSingleSampleTeacherIfNeeded(inputBatch, teacherForward(inputBatch));
            teacherWarmedUp = true;
            int directClasses = directLogits.Shape.Length > 0
                ? directLogits.Shape[directLogits.Shape.Length - 1]
                : directLogits.Length;
            var directAdapter = adapterFactory(directClasses);
            if (allowSparsePreExtraction
                && directAdapter.Strategy is SparseTopKTailBucketDistillationStrategy<T> { SupportsTensorExecution: true } directSparse
                && directSparse.TopK < directClasses)
            {
                var (topProbs, topIndices) = directSparse.ExtractTopKTargetsTensor(directLogits);
                if (ownsCompiledLogits && !ReferenceEquals(directLogits, inputBatch) && !ReferenceEquals(directLogits, topProbs))
                {
                    directLogits.Dispose();
                }

                directAdapter.SetPreExtractedSparseTeacherTargets(topIndices, directClasses);
                return (topProbs, directAdapter, true, topIndices);
            }

            directAdapter.ClearPreExtractedSparseTeacherTargets();
            return (directLogits, directAdapter, ownsCompiledLogits && !ReferenceEquals(directLogits, inputBatch), null);
        }

        using var teacherScope = TensorScope.Begin();
        var teacherLogits = BroadcastSingleSampleTeacherIfNeeded(inputBatch, teacherForward(inputBatch));
        int outClasses = teacherLogits.Shape.Length > 0
            ? teacherLogits.Shape[teacherLogits.Shape.Length - 1]
            : teacherLogits.Length;
        var resolvedAdapter = adapterFactory(outClasses);
        if (allowSparsePreExtraction
            && resolvedAdapter.Strategy is SparseTopKTailBucketDistillationStrategy<T> { SupportsTensorExecution: true } sparseStrategy
            && sparseStrategy.TopK < outClasses)
        {
            var (topProbs, topIndices) = sparseStrategy.ExtractTopKTargetsTensor(teacherLogits);
            teacherScope.Keep(topProbs);
            teacherScope.Keep(topIndices);
            resolvedAdapter.SetPreExtractedSparseTeacherTargets(topIndices, outClasses);
            return (topProbs, resolvedAdapter, true, topIndices);
        }

        teacherScope.Keep(teacherLogits);
        resolvedAdapter.ClearPreExtractedSparseTeacherTargets();
        return (teacherLogits, resolvedAdapter, false, null);
    }

    private static Tensor<T> BroadcastSingleSampleTeacherIfNeeded(Tensor<T> inputBatch, Tensor<T> teacherLogits)
    {
        if (inputBatch.Rank < 2 || inputBatch.Shape[0] <= 1)
        {
            return teacherLogits;
        }

        int batchSize = inputBatch.Shape[0];
        if (teacherLogits.Rank >= 2 && teacherLogits.Shape[0] == 1)
        {
            int[] targetShape = teacherLogits.Shape.ToArray();
            targetShape[0] = batchSize;
            var broadcasted = AiDotNetEngine.Current.TensorBroadcastTo(teacherLogits, targetShape);
            return broadcasted.IsContiguous ? broadcasted : broadcasted.Contiguous();
        }

        if (teacherLogits.Rank == 1 && inputBatch.Rank == 2)
        {
            var reshaped = AiDotNetEngine.Current.Reshape(teacherLogits, new[] { 1, teacherLogits.Length });
            var broadcasted = AiDotNetEngine.Current.TensorBroadcastTo(reshaped, new[] { batchSize, teacherLogits.Length });
            return broadcasted.IsContiguous ? broadcasted : broadcasted.Contiguous();
        }

        return teacherLogits;
    }
}
