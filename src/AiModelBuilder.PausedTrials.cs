using AiDotNet.CrossValidators;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;

namespace AiDotNet;

// The training of trials that a search may promote, kept in the folder of HyperparameterSearchOptions.ResumeFolder.
public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>A trial that was trained before the search was interrupted.</summary>
    private sealed class SavedTrial
    {
        public SavedTrial(int number, string? notKept)
        {
            Number = number;
            NotKept = notKept;
        }

        public int Number { get; }

        /// <summary>Why the folder does not hold its training, when that is known.</summary>
        public string? NotKept { get; }
    }

    /// <summary>Models of one trial; a model that equals one before it is only pointed at.</summary>
    private sealed class ModelWriter
    {
        private readonly List<string> _hashes = new();

        public void Write(BinaryWriter writer, IFullModel<T, TInput, TOutput> model, object optimizer)
        {
            byte[] content;
            using (ModelPersistenceGuard.InternalOperation()) content = model.Serialize();
            string hash = SettingsDescription<T>.HashOf(content);
            int known = _hashes.IndexOf(hash);
            writer.Write(known);
            if (known < 0)
            {
                _hashes.Add(hash);
                writer.Write(content.Length);
                writer.Write(content);
            }

            TrainingState<T>.Save(writer, model, optimizer);
        }
    }

    private sealed class ModelReader
    {
        private readonly List<byte[]> _contents = new();

        /// <summary>Loads the next model into <paramref name="model"/>, by the rules every saved model is loaded with.</summary>
        public void Read(BinaryReader reader, IFullModel<T, TInput, TOutput> model)
        {
            int known = reader.ReadInt32();
            if (known < 0)
            {
                known = _contents.Count;
                _contents.Add(reader.ReadBytes(reader.ReadInt32()));
            }

            using (ModelPersistenceGuard.InternalOperation()) model.Deserialize(_contents[known]);
            TrainingState<T>.Load(reader, model);
        }
    }

    // A network is its weights and settings. What other models keep of their training can be the rows themselves.
    private static void RequireSavable(IFullModel<T, TInput, TOutput> model, bool includeTrainingData)
    {
        if (model is NeuralNetworkBase<T> || includeTrainingData) return;
        throw new NotSupportedException(
            $"a saved {model.GetType().Name} may contain training rows, and " +
            $"{nameof(Models.Options.HyperparameterSearchOptions<T, TInput, TOutput>.IncludeTrainingData)} is off");
    }

    private static void SaveTrial(BinaryWriter writer, TrialCheckpoint trial, bool includeTrainingData)
    {
        RequireSavable(trial.Model, includeTrainingData);
        if (trial.Optimizer is not OptimizerBase<T, TInput, TOutput> optimizer)
        {
            throw new NotSupportedException($"{trial.Optimizer.GetType().Name} cannot save its state");
        }

        writer.Write(trial.Epochs);
        writer.Write(trial.ConfiguredEpochs);
        writer.Write(trial.Stopped);
        trial.Best.Save(writer);
        var models = new ModelWriter();
        models.Write(writer, trial.Model, optimizer);
        using (ModelPersistenceGuard.InternalOperation())
        {
            optimizer.SaveRun(writer, (to, model) => models.Write(to, model, optimizer));
        }
    }

    /// <summary>Restores a trial into the model and optimizer that its settings build, which are in place already.</summary>
    private TrialCheckpoint LoadTrial(
        BinaryReader reader, IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> installed, SearchData data)
    {
        int epochs = reader.ReadInt32();
        int configured = reader.ReadInt32();
        bool stopped = reader.ReadBoolean();
        var best = BestEpoch.Load(reader);
        var models = new ModelReader();
        models.Read(reader, model);
        installed = OptimizerOf(model, installed);
        if (installed is not OptimizerBase<T, TInput, TOutput> optimizer)
        {
            throw new InvalidDataException($"{installed.GetType().Name} cannot load its state.");
        }

        using (ModelPersistenceGuard.InternalOperation()) optimizer.LoadRun(reader, models.Read, data.Split);
        return new TrialCheckpoint(model, optimizer, Untested(best.Best(model, epochs)), epochs, configured, stopped, best);
    }

    // A network that brings its own optimizer may have made a new one while it was loaded.
    private IOptimizer<T, TInput, TOutput> OptimizerOf(
        IFullModel<T, TInput, TOutput> model, IOptimizer<T, TInput, TOutput> installed)
    {
        if (_trainsWithModelOptimizer && model is NeuralNetworkBase<T> { TrainingOptimizer: not null } network
            && network.ResolveTrainingOptimizer() is IOptimizer<T, TInput, TOutput> own && !ReferenceEquals(own, installed)
            && own.GetType() == installed.GetType())
        {
            installed = PrepareTrialOptimizer(own, model);
            if (_optimizer is not null) _optimizer = installed;
        }

        installed.SetModel(model);
        return installed;
    }

    private static void SaveFolds(
        BinaryWriter writer, FoldRuns<T, TInput, TOutput> folds, bool includeTrainingData)
    {
        writer.Write(folds.Validations.Count);
        foreach (var validation in folds.Validations)
        {
            writer.Write(validation.Count);
            foreach (var fold in validation)
            {
                RequireSavable(fold.Model, includeTrainingData);
                WriteRows(writer, fold.TrainingRows);
                WriteRows(writer, fold.ValidationRows);
                writer.Write(fold.Prepared is null ? string.Empty : PreparedRows(fold.Prepared));
                writer.Write(fold.Finished is not null);
                var models = new ModelWriter();
                models.Write(writer, fold.Model, fold.Optimizer);
                using (ModelPersistenceGuard.InternalOperation())
                {
                    fold.Optimizer.SaveRun(writer, (to, model) => models.Write(to, model, fold.Optimizer));
                }
            }
        }

        static void WriteRows(BinaryWriter writer, int[] rows)
        {
            writer.Write(rows.Length);
            foreach (int row in rows) writer.Write(row);
        }
    }

    /// <summary>Restores the folds of a trial into copies of the model that its settings build.</summary>
    private FoldRuns<T, TInput, TOutput> LoadFolds(
        BinaryReader reader, IFullModel<T, TInput, TOutput> model,
        Func<IFullModel<T, TInput, TOutput>, OptimizerBase<T, TInput, TOutput>> createOptimizer, SearchData data)
    {
        var prepare = FoldPreparation();
        var folds = new FoldRuns<T, TInput, TOutput>();
        for (int validations = reader.ReadInt32(); validations > 0; validations--)
        {
            var validation = new List<FoldRun<T, TInput, TOutput>>();
            folds.Validations.Add(validation);
            for (int count = reader.ReadInt32(); count > 0; count--)
            {
                int[] trainingRows = ReadRows(reader);
                int[] validationRows = ReadRows(reader);
                string preparedRows = reader.ReadString();
                bool finished = reader.ReadBoolean();
                var foldModel = model.DeepCopy();
                var models = new ModelReader();
                models.Read(reader, foldModel);
                var fold = new FoldRun<T, TInput, TOutput>(trainingRows, validationRows, foldModel, createOptimizer(foldModel))
                {
                    HasEnded = finished,
                };

                // The transforms are fitted again, on the same rows. One that draws random numbers gives other rows.
                var input = CrossValidatorBase<T, TInput, TOutput>.OptimizerInput(
                    data.FoldFeatures, data.FoldTargets, trainingRows,
                    (features, targets) => preparedRows.Length == 0
                        ? new PreparedFold<T, TInput, TOutput>(features, targets)
                        : prepare is null
                            ? throw new InvalidDataException("the transforms of its folds are gone")
                            : fold.Prepared = prepare(features, targets),
                    out var prepared);
                if (preparedRows.Length > 0 && PreparedRows(prepared) != preparedRows)
                {
                    throw new InvalidDataException("the transforms gave other training rows this time");
                }

                using (ModelPersistenceGuard.InternalOperation()) fold.Optimizer.LoadRun(reader, models.Read, input);
                validation.Add(fold);
            }
        }

        return folds;

        static int[] ReadRows(BinaryReader reader)
        {
            var rows = new int[reader.ReadInt32()];
            for (int i = 0; i < rows.Length; i++) rows[i] = reader.ReadInt32();
            return rows;
        }
    }

    /// <summary>
    /// Keeps a trial's training next to its score, so that a promotion after an interruption goes on with it. Says so
    /// when that is not possible.
    /// </summary>
    private void KeepTraining(SearchJournal? journal, Action<BinaryWriter> save)
    {
        if (journal?.SaveTraining(save) is not { } reason || !_trainingNotKept.Add(reason)) return;
        Console.WriteLine(
            $"[AiDotNet] The training of trials is not kept in the search's folder: {reason}. A trial that is promoted after " +
            "an interruption starts again from the beginning.");
    }

    private readonly HashSet<string> _trainingNotKept = new(StringComparer.Ordinal);

    private static string PreparedRows(PreparedFold<T, TInput, TOutput> fold)
    {
        var rows = new SettingsDescription<T>();
        rows.Add("features", fold.TrainingFeatures);
        rows.Add("targets", fold.TrainingTargets);
        return string.Join(" ", rows.Values.Values);
    }
}
