using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet;

public partial class AiModelBuilder<T, TInput, TOutput>
{
    // Fits a synthetic-data generator to the whole table. Nothing is held back: a generator has no target to be scored on,
    // and rows left out would be missing from what it learns.
    private async Task<AiModelResult<T, TInput, TOutput>> BuildSyntheticDataGeneratorAsync(
        IFitsTable<T> generator, CancellationToken cancellationToken)
    {
        string name = generator.GetType().Name.Split('`')[0];
        if (generator is not IFullModel<T, TInput, TOutput> model)
        {
            throw new InvalidOperationException(
                $"{name} is not a model of this builder's types ({typeof(TInput).Name} to {typeof(TOutput).Name}).");
        }

        RejectConfigurationUnsupportedByGenerators(name);
        RejectBuildTimeAdversarialTraining(RobustnessBuildPath.SelfSupervised);
        if (_dataLoader is null)
        {
            throw new InvalidOperationException(
                $"{name} learns from a table. Call Build(table), or configure a data loader that holds one.");
        }
        var stream = _dataLoader as IStreamingDataLoader<T, TInput, TOutput>;
        var loader = _dataLoader as IInputOutputDataLoader<T, TInput, TOutput>;
        if (loader is null && (stream is null || !generator.ReadsStreams))
        {
            throw new NotSupportedException(
                $"{name} needs the whole table in memory, and {_dataLoader.GetType().Name.Split('`')[0]} hands it out in batches. "
                + "Call Build(table), or use TabDDPMGenerator, which reads a streaming loader's table in several passes.");
        }

        var profilerSession = CreateProfilerSession();
        using var profilerScope = profilerSession?.Scope(nameof(BuildSyntheticDataGeneratorAsync));
        ApplyGpuConfiguration();
        ApplyMemoryConfiguration();

        if (!_dataLoader.IsLoaded) await _dataLoader.LoadAsync(cancellationToken).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();

        if (loader is null)
        {
            if (stream is null) throw new InvalidOperationException("The data loader hands out no rows.");
            ThrowIfStreamingTrainingConfigured($"the build of a {name}, which trains itself with its own options");
            generator.FitStream(new StreamedTable<T>(stream.SampleCount, seed => StreamedRows(stream, seed, name)), cancellationToken);
            return CreateOwnObjectiveResult(
                new OptimizationResult<T, TInput, TOutput> { BestSolution = model },
                preprocessingInfo: null, quantizationInfo: null, profilerSession);
        }

        var table = AsTable(loader.Features)
            ?? throw new NotSupportedException(
                $"{name} needs a table: a Matrix, or a Tensor of shape [rows, columns].");
        if (!IsSameTable(loader.Features, loader.Labels, table))
        {
            throw new InvalidOperationException(
                $"{name} has no separate target: it learns all columns together. Add the target as a column of the table and call "
                + "Build(table).");
        }

        generator.FitTable(table, cancellationToken);

        return CreateOwnObjectiveResult(
            new OptimizationResult<T, TInput, TOutput> { BestSolution = model },
            preprocessingInfo: null, quantizationInfo: null, profilerSession);
    }

    // Each sample of the loader is one row of the table, and its own target.
    private static IEnumerable<Vector<T>> StreamedRows(IStreamingDataLoader<T, TInput, TOutput> stream, int? seed, string generator)
    {
        foreach (var (inputs, outputs) in stream.GetBatches(shuffle: seed is not null, dropLast: false, seed: seed))
        {
            for (int i = 0; i < inputs.Length; i++)
            {
                var row = AsRow(inputs[i])
                    ?? throw new NotSupportedException($"{generator} needs one row of the table per sample: a tensor of shape [columns].");
                if (!ReferenceEquals(inputs[i], outputs[i])
                    && !(AsRow(outputs[i]) is { } target && target.Length == row.Length && target.AsSpan().SequenceEqual(row.AsSpan())))
                {
                    throw new InvalidOperationException(
                        $"{generator} has no separate target: it learns all columns together. Add the target as a column of the "
                        + "table and hand out each row as its own target.");
                }

                yield return row;
            }
        }
    }

    private static Vector<T>? AsRow(object? values) => values switch
    {
        Vector<T> vector => vector,
        Tensor<T> { Rank: 1 } tensor => tensor.ToVector(),
        Tensor<T> { Rank: 2 } tensor when tensor.Shape[0] == 1 => tensor.ToVector(),
        Matrix<T> { Rows: 1 } matrix => matrix.GetRow(0),
        _ => null,
    };

    private static Matrix<T>? AsTable(object? values) => values switch
    {
        Matrix<T> matrix => matrix,
        Tensor<T> { Rank: 2 } tensor => tensor.ToMatrix(),
        _ => null,
    };

    private static bool IsSameTable(object? features, object? labels, Matrix<T> table)
    {
        if (ReferenceEquals(features, labels)) return true;
        return AsTable(labels) is { } other
            && other.Rows == table.Rows && other.Columns == table.Columns
            && other.AsSpan().SequenceEqual(table.AsSpan());
    }

    // A generator trains inside its own Fit, with the optimizer, losses and epochs of its paper. A setting that belongs to the
    // builder's training loop would be dropped without a sign of it, so it is refused.
    private void RejectConfigurationUnsupportedByGenerators(string generator)
    {
        var refused = new List<string>();
        if (_optimizer is not null) refused.Add(nameof(ConfigureOptimizer));
        if (_configuredLossFunction is not null) refused.Add(nameof(ConfigureLossFunction));
        if (_configuredLearningRateScheduler is not null) refused.Add(nameof(ConfigureLearningRateScheduler));
        if (_configuredStoppingCriterion is not null) refused.Add(nameof(ConfigureStoppingCriterion));
        if (_regularization is not null) refused.Add(nameof(ConfigureRegularization));
        if (_creditRule is not null) refused.Add(nameof(ConfigureCreditRule));
        if (_mixedPrecisionConfig is not null) refused.Add(nameof(ConfigureMixedPrecision));
        if (_trainingCallbacks.Count > 0) refused.Add(nameof(ConfigureTrainingCallback));
        if (_trainingMonitor is not null) refused.Add(nameof(ConfigureTrainingMonitor));
        if (_checkpointManager is not null) refused.Add(nameof(ConfigureCheckpointManager));
        if (_preprocessingPipeline is not null) refused.Add(nameof(ConfigurePreprocessing));
        if (_targetPipeline is not null) refused.Add(nameof(ConfigureTargetScaling));
        if (_postprocessingPipeline is not null) refused.Add(nameof(ConfigurePostprocessing));
        if (_dataPreparationPipeline is { Count: > 0 }) refused.Add(nameof(ConfigureDataPreparation));
        if (_augmentationConfig is not null) refused.Add(nameof(ConfigureAugmentation));
        if (_configuredDataSplitter is not null) refused.Add(nameof(ConfigureDataSplitter));
        if (_crossValidator is not null) refused.Add(nameof(ConfigureCrossValidation));
        if (_hyperparameterOptimizer is not null) refused.Add(nameof(ConfigureHyperparameterOptimizer));
        if (_autoMLModel is not null || _autoMLOptions is not null) refused.Add(nameof(ConfigureAutoML));
        if (_federatedLearningOptions is not null) refused.Add(nameof(ConfigureFederatedLearning));
        if (_distributedBackend is not null || _distributedConfiguration is not null)
            refused.Add(nameof(ConfigureDistributedTraining));
        if (_knowledgeDistillationOptions is not null) refused.Add(nameof(ConfigureKnowledgeDistillation));
        if (_configuredDistillationStrategy is not null) refused.Add(nameof(ConfigureDistillationStrategy));
        if (_continualLearningEnabled) refused.Add(nameof(ConfigureContinualLearning));
        if (_selfSupervisedLearningPretrainAction is not null || _selfSupervisedLearningConfig is not null)
            refused.Add(nameof(ConfigureSelfSupervisedLearning));
        if (_curriculumLearningOptions is not null) refused.Add(nameof(ConfigureCurriculumLearning));
        if (_configuredActiveLearningStrategy is not null) refused.Add(nameof(ConfigureActiveLearning));
        if (_fineTuningConfiguration is not null) refused.Add(nameof(ConfigureFineTuning));
        if (_trainingPipelineConfiguration is not null) refused.Add(nameof(ConfigureTrainingPipeline));
        if (_loraConfiguration is not null) refused.Add(nameof(ConfigureLoRA));
        if (_quantizer is not null) refused.Add(nameof(ConfigureQuantization));
        if (_uncertaintyQuantificationOptions is not null) refused.Add(nameof(ConfigureUncertaintyQuantification));
        if (refused.Count == 0) return;

        throw new NotSupportedException(
            $"{generator} trains itself on the whole table, so this build would ignore {string.Join(", ", refused)}. Remove the "
            + "call(s); the generator's own options set its epochs, batch size and learning rates.");
    }
}
