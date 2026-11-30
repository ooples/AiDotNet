using AiDotNet.ActivationFunctions;
using AiDotNet.DistributedTraining;
using AiDotNet.LossFunctions;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks;

public abstract partial class NeuralNetworkBase<T>
{
    private void TrainRankInvariantStep(
        IReadOnlyList<(Tensor<T> Input, Tensor<T> Target)> examples,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        var coordinator = _distributedCoordinator;
        bool supported = LossFunction?.GetType() == typeof(MeanSquaredErrorLoss<T>)
            && _mixedPrecisionContext is null && _creditRule is null
            && AiDotNet.Tensors.Engines.AiDotNetEngine.DeterministicMode
            && optimizer is AdamOptimizer<T, Tensor<T>, Tensor<T>> { SupportsRankInvariantUpdate: true }
            && !Layers.Any(layer => layer.GetType() != typeof(InputLayer<T>) &&
                (layer.GetType() != typeof(DenseLayer<T>) || layer is not DenseLayer<T> dense ||
                 !IsRankInvariantActivation(dense.ScalarActivation) || !IsRankInvariantActivation(dense.VectorActivation)));
        if (!(coordinator?.AllRanks(supported) ?? supported))
            throw new NotSupportedException("RankInvariantGradients requires deterministic FP32 dense ReLU/identity layers, MSE and standard Adam. A GPU must support FP64 square root and division.");
        var loss = LossFunction as MeanSquaredErrorLoss<T>
            ?? throw new InvalidOperationException("The agreed rank-invariant MSE objective is unavailable.");

        var batch = PrepareAccumulatedMicroBatches(examples, normalizeAndPrepareInputs: true, leadingAxisIsBatch: true);
        if (batch.Count > 0 && HasLazyUninitializedLayers()) WarmupLazyLayersForInput(batch[0].Input);
        var parameters = CollectTrainableParameters();
        coordinator?.EnsureInitialParametersSynchronized(parameters, InvalidateLayerWeightCaches);

        // The distributed streaming loader cuts each global batch into contiguous rank slices.
        // Carry the running sum across each boundary. Summing a rank locally from zero and then
        // all-reducing those rounded partials would change the tree when the rank count changes.
        int length = parameters.Sum(p => p.Length);
        // The trailer carries the loss numerator and the current owner's integer count. Individual
        // octets are exactly representable in FP32 even when the global count exceeds 2^24.
        var numerator = new float[checked(length + 1 + sizeof(long))];
        long localElements = 0;
        long totalElements = 0;
        bool wasTraining = IsTrainingMode;
        var denseLayers = Layers.OfType<DenseLayer<T>>().ToArray();
        if (!wasTraining) SetTrainingMode(true);
        try
        {
            foreach (var dense in denseLayers) dense.UseRankInvariantContractions = true;
            int world = coordinator?.WorldSize ?? 1;
            for (int owner = 0; owner < world; owner++)
            {
                Exception? failure = null;
                if ((coordinator?.Rank ?? 0) == owner)
                {
                    try
                    {
                        foreach (var example in batch)
                        {
                            using var tape = new GradientTape<T>();
                            var (objective, target) = ComputeAccumulationMicroBatchObjective(example.Input, example.Target, loss);
                            long elements = DistributedTapeCoordinator<T>.CountValidElements(target, loss);
                            if (elements == 0) continue;
                            localElements = checked(localElements + elements);
                            float weight = elements;
                            var grads = ComputeAndFilterGradientsForSelectedParameters(tape, objective, parameters);
                            int offset = 0;
                            foreach (var parameter in parameters)
                            {
                                var values = (float[])(object)grads[parameter].ToArray();
                                for (int i = 0; i < values.Length; i++)
                                    numerator[offset + i] += values[i] * weight;
                                offset += parameter.Length;
                            }
                            numerator[length] += (float)ReadScalarLossAsDouble(objective) * weight;
                        }
                    }
                    catch (Exception ex) { failure = ex; }
                }
                if (coordinator is not null && !coordinator.AllRanks(failure is null))
                    throw new InvalidOperationException($"Rank {owner} could not compute its canonical gradient contribution.", failure);
                if (failure is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(failure).Throw();
                if ((coordinator?.Rank ?? 0) == owner)
                    for (int i = 0; i < sizeof(long); i++)
                        numerator[length + 1 + i] = (localElements >> (8 * i)) & 255;
                if (coordinator is not null) BroadcastRankInvariantNumerator(coordinator.Backend, owner, (T[])(object)numerator);
                long ownerElements = 0;
                for (int i = 0; i < sizeof(long); i++)
                    ownerElements |= (long)numerator[length + 1 + i] << (8 * i);
                totalElements = checked(totalElements + ownerElements);
            }

            if (totalElements == 0) return;
            float divisor = totalElements;
            LastLoss = NumOps.FromDouble(numerator[length] / divisor);
            var gradients = new Dictionary<Tensor<T>, Tensor<T>>(parameters.Count, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
            int start = 0;
            foreach (var parameter in parameters)
            {
                var values = new float[parameter.Length];
                for (int i = 0; i < values.Length; i++) values[i] = numerator[start + i] / divisor;
                gradients.Add(parameter, new Tensor<T>(parameter.Shape.ToArray(), new Vector<T>((T[])(object)values)));
                start += values.Length;
            }
            Training.TapeTrainingStepper<T>.RegularizeAndClip(optimizer, parameters, gradients,
                OptimizerRegularizer(optimizer), MaxGradNormValue > 0
                    ? g => ApplyGradientClipping(g, MaxGradNormValue, CollectLayerOwnedTrainableTensorsForClipping(parameters))
                    : null);
            PublishParameterGradients(gradients);
            MarkTrainMutationStarted();
            var adam = (AdamOptimizer<T, Tensor<T>, Tensor<T>>)optimizer;
            adam.StepRankInvariant(new TapeStepContext<T>(parameters, gradients, LastLoss));
            InvalidateResidentGpuBuffersForHostStep(parameters);
            InvalidateWeightCachesAfterSuccessfulWeightUpdate();
            StepSchedulerIfSupported(optimizer);
        }
        finally
        {
            foreach (var dense in denseLayers) dense.UseRankInvariantContractions = false;
            if (!wasTraining) SetTrainingMode(false);
        }
    }

    private static bool IsRankInvariantActivation(object? activation)
        => activation is null || activation.GetType() == typeof(ReLUActivation<T>) || activation.GetType() == typeof(IdentityActivation<T>);

    private static void BroadcastRankInvariantNumerator(ICommunicationBackend<T> backend, int owner, T[] numerator)
    {
        // Keep each transport frame bounded for large dense networks and fixed-size SHM slots.
        const int chunkLength = 16 * 1024;
        for (int offset = 0; offset < numerator.Length; offset += chunkLength)
        {
            int count = Math.Min(chunkLength, numerator.Length - offset);
            var block = new Vector<T>(count);
            if (backend.Rank == owner) numerator.AsSpan(offset, count).CopyTo(block.AsWritableSpan());
            var received = backend.Broadcast(block, owner);
            received.AsSpan().CopyTo(numerator.AsSpan(offset, count));
        }
    }
}
