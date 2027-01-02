using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Data.Loaders;
using AiDotNet.Inference;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Trains a model, saves it, loads it, copies it and asks for one row alone: every way must give the same answers.
/// </summary>
/// <remarks>
/// <para>
/// Answers after a reload or a copy must be identical to the last bit: the weights are the same, so a difference means
/// something was not stored or another code path ran. A listed failure says how bad it is: <c>Rounding</c> (last digits),
/// <c>Different</c> (other answers) or <c>Error</c> (no answer). One row alone may differ by rounding only, because matrix
/// kernels round differently for different batch sizes in every library.
/// </para>
/// <para>
/// A prediction that falls back from the compiled plan without the model declaring it is a gap of its own kind, listed
/// once per model with the predictor's reason. The answers are compared all the same.
/// </para>
/// <para>
/// The load in a new process takes two test runs that share the directory named by <see cref="DirectoryVariable"/>: the
/// first one saves each model with its answers, the second one, with <see cref="PhaseVariable"/> set to <c>load</c>, only
/// loads them (tools/PaperFidelity/Invoke-PaperFidelitySlice.ps1). Without the variables a test checks everything else.
/// </para>
/// </remarks>
internal static class ModelLifecycleGate
{
    internal const string DirectoryVariable = "AIDOTNET_LIFECYCLE_DIRECTORY";
    internal const string PhaseVariable = "AIDOTNET_LIFECYCLE_PHASE";

    private const string NoAnswers = "the model returned no values, so nothing can be compared";

    private static readonly string[] FallbackWarnings = { "JIT fallback for ", "JIT disabled for ", ProgramTierDisabled };
    private const string ProgramTierDisabled = "Program tier disabled for ";
    private const string PredictsUncompiled = "Predictions run uncompiled";

    // How CompiledNeuralPredictor reports a model that chooses its next step while predicting, which no plan can repeat.
    private const string UncompiledOnPurpose = "runs uncompiled on purpose";

    // How a comparison starts its text; the list of known gaps names the kind.
    private const string RoundingOnly = "only rounding: ";
    private const string AnswersDiffer = "other answers: ";

    private static readonly Regex UncompiledReason = new(@"graph capture is not supported .*?\]? \((\w+)\)\. |: (\w+Exception): ",
        RegexOptions.CultureInvariant | RegexOptions.Singleline);

    /// <summary>Whether this run only loads what an earlier run saved.</summary>
    internal static bool LoadOnly => Environment.GetEnvironmentVariable(PhaseVariable) == "load";

    /// <summary>Checks a model on rows through AiModelBuilder and AiModelResult.</summary>
    /// <param name="fixture">The concrete test class.</param>
    /// <param name="testMethod">The calling test.</param>
    /// <param name="create">Builds the untrained model, always the same one.</param>
    /// <param name="loader">The training rows.</param>
    /// <param name="probe">Rows to predict, the same in every process.</param>
    /// <param name="rowsAreIndependent">Whether a row's answer must not depend on the rows beside it.</param>
    internal static Task CheckRowsAsync<T, TOutput>(Type fixture, string testMethod,
        Func<IFullModel<T, Matrix<T>, TOutput>> create, IDataLoader<T> loader, Matrix<T> probe, bool rowsAreIndependent)
    {
        Matrix<T> Row(int row)
        {
            var single = new Matrix<T>(1, probe.Columns);
            for (int column = 0; column < probe.Columns; column++) single[0, column] = probe[row, column];
            return single;
        }

        Func<int, Matrix<T>>? singleRow = rowsAreIndependent ? Row : null;
        Task<AiModelResult<T, Matrix<T>, TOutput>> Build(IFullModel<T, Matrix<T>, TOutput> model)
            => new AiModelBuilder<T, Matrix<T>, TOutput>().ConfigureDataLoader(loader).ConfigureModel(model).BuildAsync();

        return CheckThroughBuilderAsync(fixture, testMethod, string.Empty, create, Build, probe, probe.Rows, singleRow, checkSeed: true);
    }

    /// <summary>Checks a network through AiModelBuilder and AiModelResult, trained with its own optimizer for a few passes.</summary>
    internal static Task CheckNetworkThroughBuilderAsync<T>(Type fixture, string testMethod, Func<NeuralNetworkBase<T>> create,
        Tensor<T> inputs, Tensor<T> targets)
    {
        // The default number of passes is a setting of its own (TrainingDefaultsGate); here only the path matters. A copy and a
        // loaded network have an optimizer of their own, so each network that is trained gets the limit.
        static void LimitTraining(IFullModel<T, Tensor<T>, Tensor<T>> model)
        {
            if (model is NeuralNetworkBase<T> network && network.ResolveTrainingOptimizer() is IOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
                optimizer.GetOptions().MaxIterations = 2;
        }

        IFullModel<T, Tensor<T>, Tensor<T>> Create()
        {
            var network = create();
            LimitTraining(network);
            return network;
        }

        var loader = DataLoaders.FromTensors(inputs, targets);
        Task<AiModelResult<T, Tensor<T>, Tensor<T>>> Build(IFullModel<T, Tensor<T>, Tensor<T>> model)
            => new AiModelBuilder<T, Tensor<T>, Tensor<T>>().ConfigureDataLoader(loader).ConfigureModel(model).BuildAsync();

        return CheckThroughBuilderAsync(fixture, testMethod, "Builder.", Create, Build, inputs,
            inputs.Shape[0], singleRow: null, LimitTraining);
    }

    /// <summary>Checks a sample-objective network through AiModelBuilder.BuildAsync(samples) and AiModelResult.</summary>
    internal static Task CheckSampleObjectiveModelThroughBuilderAsync<T, TSample>(Type fixture, string testMethod,
        Func<NeuralNetworkBase<T>> create, IReadOnlyList<TSample> samples, Tensor<T> probe)
    {
        var options = new SampleObjectiveTrainingOptions
        {
            Epochs = 2,
            EarlyStoppingPatience = 0,
        };

        Task<AiModelResult<T, Tensor<T>, Tensor<T>>> Build(IFullModel<T, Tensor<T>, Tensor<T>> model)
            => new AiModelBuilder<T, Tensor<T>, Tensor<T>>()
                .ConfigureModel(model)
                .ConfigureSampleObjectiveTraining(options)
                .BuildAsync(samples);

        return CheckThroughBuilderAsync(fixture, testMethod, "Builder.",
            () => (IFullModel<T, Tensor<T>, Tensor<T>>)create(), Build, probe, rows: 1, singleRow: null);
    }

    private static async Task CheckThroughBuilderAsync<T, TInput, TOutput>(Type fixture, string testMethod, string prefix,
        Func<IFullModel<T, TInput, TOutput>> create,
        Func<IFullModel<T, TInput, TOutput>, Task<AiModelResult<T, TInput, TOutput>>> build,
        TInput probe, int rows, Func<int, TInput>? singleRow,
        Action<IFullModel<T, TInput, TOutput>>? beforeTraining = null, bool checkSeed = false)
    {
        Run run;
        AiModelResult<T, TInput, TOutput>? result = null;
        var answers = Array.Empty<double>();
        double[]? startAnswers = null;
        byte[]? untrained = null;
        double[]? startWeights = null;
        IFullModel<T, TInput, TOutput>? configured = null;
        bool loadOnly = LoadOnly;
        try
        {
            // Preserve the independent baseline and creation order. After the
            // first fit only its weight, answer and serialized snapshots are compared.
            using var first = create();
            run = new Run(fixture, testMethod, first.GetType(), typeof(T), prefix);
            if (!loadOnly)
            {
                configured = create();
                await run.AttemptAsync("Train", async () =>
                {
                    startWeights = Weights(first);
                    if (startWeights is null || startWeights.Length == 0)
                        startAnswers = AnswersOrNull<T, TInput, TOutput>(first, probe);
                    try { untrained = first.Serialize(); }
                    catch (InvalidOperationException) { /* A model without a state yet refuses to be saved. */ }

                    result = await build(configured);
                    answers = Values<T, TOutput>(result.Predict(probe));
                    return answers.Length == 0 ? NoAnswers : null;
                });
            }
        }
        catch
        {
            result?.Dispose();
            configured?.Dispose();
            throw;
        }
        using var trainingModel = configured;
        if (loadOnly)
        {
            run.CompareWithSavedAnswers<T>(path =>
            {
                using var loaded = AiModelResult<T, TInput, TOutput>.LoadModel(path, _ => create());
                return Values<T, TOutput>(loaded.Predict(probe));
            });
            run.Enforce();
            return;
        }

        using var trained = result;
        if (trained is null || run.HasFailed)
        {
            run.Enforce();
            return;
        }

        run.Attempt("TrainingChangesTheModel", () =>
        {
            if (trained.Model is not { } model) return "the result holds no model";
            return CheckTrainingChangesModel(model, probe, startWeights, startAnswers, untrained);
        });
        // The comparison captured these snapshots. Release all before saving and reloading.
        startWeights = null;
        startAnswers = null;
        untrained = null;
        run.Attempt("Reload", () => run.InSavedFile(path =>
        {
            trained.SaveModel(path);
            using var loaded = AiModelResult<T, TInput, TOutput>.LoadModel(path, _ => create());
            return run.Difference<T>(answers, Values<T, TOutput>(loaded.Predict(probe)), 0);
        }));
        run.Attempt("SavingLeavesTheModelAlone", () => run.Difference<T>(answers, Values<T, TOutput>(trained.Predict(probe)), 0));
        run.Attempt("ResultClone", () => CheckResultClone(trained, probe, answers));
        run.Attempt("Copy", () =>
        {
            if (trained.Model is not { } model) return "the result holds no model";
            var original = Values<T, TOutput>(model.Predict(probe));
            using var copy = model.DeepCopy();
            return run.Difference<T>(original, Values<T, TOutput>(copy.Predict(probe)), 0);
        });
        const int seed = 20;
        static ModelOptions? OptionsOf(IFullModel<T, TInput, TOutput>? model) => (model as IConfigurableModel<T>)?.GetOptions();
        if (checkSeed && OptionsOf(trained.Model) is { } original)
        {
            run.Attempt("Seed", () => run.InSavedFile(path =>
            {
                if (trained.Model is not { } model) return "the result holds no model";
                int? configured = original.Seed;
                try
                {
                    original.Seed = seed;
                    trained.SaveModel(path);
                    using var copy = model.DeepCopy();
                    int? copied = OptionsOf(copy)?.Seed;
                    using var reloaded = AiModelResult<T, TInput, TOutput>.LoadModel(path, _ => create());
                    int? loaded = OptionsOf(reloaded.Model)?.Seed;
                    return copied == seed && loaded == seed ? null
                        : $"the seed {seed} is {copied?.ToString() ?? "gone"} in a copy and {loaded?.ToString() ?? "gone"} in a loaded model";
                }
                finally { original.Seed = configured; }
            }));
        }

        await run.AttemptAsync("TrainAfterLoad", async () =>
        {
            if (trained.Model is not { } model) return "the result holds no model";
            double[] fromLoaded = Array.Empty<double>(), fromCopy = Array.Empty<double>();
            async Task<double[]> TrainAgain(IFullModel<T, TInput, TOutput> start)
            {
                beforeTraining?.Invoke(start);
                // Without a seed every fit draws a new one, so two models trained again differ whatever was loaded.
                // Whether a configured seed survives is the step above.
                if (checkSeed && OptionsOf(start) is { Seed: null } unseeded) unseeded.Seed = seed;
                using var again = await build(start);
                return Values<T, TOutput>(again.Predict(probe));
            }

            string path = Path.Combine(Path.GetTempPath(), "aidotnet-lifecycle-" + Guid.NewGuid().ToString("N") + ".bin");
            try
            {
                trained.SaveModel(path);
                using var reloaded = AiModelResult<T, TInput, TOutput>.LoadModel(path, _ => create());
                if (reloaded.Model is not { } loaded) return "the loaded result holds no model";
                fromLoaded = await TrainAgain(loaded);
                using var copy = model.DeepCopy();
                fromCopy = await TrainAgain(copy);
            }
            finally { File.Delete(path); }

            if (run.Difference<T>(fromCopy, fromLoaded, 0) is { } difference) return "a loaded model trains differently from a copy: " + difference;
            return run.Difference<T>(answers, Values<T, TOutput>(trained.Predict(probe)), 0) is { } changed
                ? "training a copy changed the original: " + changed : null;
        });
        if (singleRow is not null)
        {
            run.Attempt("OneRowAlone", () =>
            {
                double tolerance = typeof(T) == typeof(float) ? 1e-5 : 1e-10;
                int width = answers.Length / rows;
                foreach (int row in new[] { 0, rows - 1 })
                {
                    var alone = Values<T, TOutput>(trained.Predict(singleRow(row)));
                    if (run.Difference<T>(answers.Skip(row * width).Take(width).ToArray(), alone, tolerance) is { } difference)
                        return $"row {row}: {difference}";
                }

                return null;
            });
        }

        run.KeepForNewProcess(answers);
        run.Enforce();
    }

    /// <summary>Checks a trained network through the predictor that AiModelResult answers with.</summary>
    internal static void CheckNetwork<T>(Type fixture, string testMethod, NeuralNetworkBase<T> trained,
        Func<NeuralNetworkBase<T>> create, IReadOnlyList<Tensor<T>> probes)
    {
        var run = new Run(fixture, testMethod, trained.GetType(), typeof(T));
        double[] Answers(NeuralNetworkBase<T> network)
        {
            network.SetTrainingMode(false);
            var predictor = new CompiledNeuralPredictor<T>(network, JitCompilationConfig.Default);
            return probes.SelectMany(probe => Values<T, Tensor<T>>(predictor.Predict(new[] { probe })[0])).ToArray();
        }

        double[] LoadedAnswers(string path)
        {
            using var loaded = create();
            loaded.LoadModel(path);
            return Answers(loaded);
        }

        if (LoadOnly)
        {
            run.CompareWithSavedAnswers<T>(LoadedAnswers);
            run.Enforce();
            return;
        }

        var answers = Array.Empty<double>();
        run.Attempt("Predict", () =>
        {
            answers = Answers(trained);
            return answers.Length == 0 ? NoAnswers : null;
        });
        if (answers.Length > 0)
        {
            run.Attempt("Reload", () => run.InSavedFile(path =>
            {
                trained.SaveModel(path);
                return run.Difference<T>(answers, LoadedAnswers(path), 0);
            }));
            run.Attempt("Copy", () =>
            {
                using var copy = (NeuralNetworkBase<T>)trained.DeepCopy();
                return run.Difference<T>(answers, Answers(copy), 0);
            });
            run.KeepForNewProcess(answers);
        }

        run.Enforce();
    }

    /// <summary>Checks the complete result, including fitted preprocessing, and the original after releasing the clone.</summary>
    internal static string? CheckResultClone<T, TInput, TOutput>(AiModelResult<T, TInput, TOutput> trained,
        TInput probe, double[] answers)
    {
        var copy = trained.Clone();
        if (ReferenceEquals(copy, trained) || ReferenceEquals(copy, trained.Model))
            return "cloning returned the original result or its model";

        bool survival = trained.Model is SurvivalModelBase<T>;
        using (copy)
        {
            if (copy is not AiModelResult<T, TInput, TOutput> clone) return "cloning did not return a full result";
            if (clone.Model is null || ReferenceEquals(clone.Model, trained.Model)) return "the clone has no independent model";
            if (Difference<T>(answers, Values<T, TOutput>(clone.Predict(probe)), 0, survival) is { } difference)
                return "the cloned result differs: " + difference;
        }

        return Difference<T>(answers, Values<T, TOutput>(trained.Predict(probe)), 0, survival) is { } changed
            ? "cloning or disposing the clone changed the original: " + changed : null;
    }

    /// <summary>
    /// Checks that training changed the model: its parameter vector when it has one, otherwise its answers on
    /// <paramref name="probe"/>, and in every case its serialized state.
    /// </summary>
    internal static string? CheckTrainingChangesModel<T, TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model, TInput probe,
        double[]? startWeights, double[]? startAnswers, byte[]? untrained)
    {
        var weights = Weights(model);
        bool hasParameterVector = (startWeights is { Length: > 0 }) || (weights is { Length: > 0 });
        if (hasParameterVector)
        {
            if (startWeights is { Length: > 0 } && weights is { Length: > 0 } && weights.SequenceEqual(startWeights))
                return "training changed no weight";
        }
        else
        {
            var afterAnswers = AnswersOrNull<T, TInput, TOutput>(model, probe);
            if (afterAnswers is null || afterAnswers.Length == 0) return NoAnswers;
            bool survival = model is SurvivalModelBase<T>;
            if (Difference<T>(afterAnswers, afterAnswers, 0, survival) is { } invalid) return invalid;
            if (startAnswers is { Length: > 0 } && Difference<T>(startAnswers, afterAnswers, 0, survival) is null)
                return "training changed no answer";
        }

        // A model that refused to be saved before training has gained a state when it can be saved now; one that
        // still refuses throws here, and the step fails.
        var state = model.Serialize();
        return untrained is not null && state.SequenceEqual(untrained) ? "the trained model is byte for byte the untrained one" : null;
    }

    /// <summary>The answers, or null for an untrained model that refuses to predict.</summary>
    internal static double[]? AnswersOrNull<T, TInput, TOutput>(IFullModel<T, TInput, TOutput> model, TInput probe)
    {
        try { return Values<T, TOutput>(model.Predict(probe)); }
        catch (Exception error) when (error is InvalidOperationException or NotSupportedException or ArgumentException) { return null; }
    }

    /// <summary>The weights, or null for a model that has none or none yet.</summary>
    private static double[]? Weights<T, TInput, TOutput>(IFullModel<T, TInput, TOutput> model)
    {
        try { return model.GetParameters().ToArray().Select(value => Convert.ToDouble(value, CultureInfo.InvariantCulture)).ToArray(); }
        catch (Exception error) when (error is InvalidOperationException or NotSupportedException) { return null; }
    }

    private static double[] Values<T, TOutput>(TOutput output) => output switch
    {
        Vector<T> vector => vector.ToArray().Select(value => Convert.ToDouble(value, CultureInfo.InvariantCulture)).ToArray(),
        Tensor<T> tensor => tensor.ToArray().Select(value => Convert.ToDouble(value, CultureInfo.InvariantCulture)).ToArray(),
        Matrix<T> matrix => Enumerable.Range(0, matrix.Rows).SelectMany(row => Enumerable.Range(0, matrix.Columns)
            .Select(column => Convert.ToDouble(matrix[row, column], CultureInfo.InvariantCulture))).ToArray(),
        _ => throw new NotSupportedException($"Answers of type {typeof(TOutput).Name} cannot be compared."),
    };

    /// <summary>What two sets of answers differ in, or null when they agree.</summary>
    /// <param name="infinityIsAnAnswer">A survival model predicts an infinite time for a row that never reaches its median.</param>
    internal static string? Difference<T>(double[] expected, double[] actual, double tolerance, bool infinityIsAnAnswer)
    {
        if (expected.Length == 0 || actual.Length == 0) return NoAnswers;
        // Two equal arrays of NaN are no agreement.
        int broken = expected.Concat(actual).Count(value => double.IsNaN(value) || !infinityIsAnAnswer && double.IsInfinity(value));
        if (broken > 0) return $"{AnswersDiffer}{broken} of {expected.Length + actual.Length} answers are not finite";
        if (expected.Length != actual.Length) return $"{AnswersDiffer}{expected.Length} answers against {actual.Length}";
        int count = 0, worst = 0;
        double largest = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i].Equals(actual[i])) continue;
            double gap = Math.Abs(expected[i] - actual[i]);
            // An infinite answer allows an infinite gap, whatever the other answer is.
            if (!double.IsInfinity(gap) && gap <= tolerance * Math.Max(1.0, Math.Abs(expected[i]))) continue;
            count++;
            if (double.IsNaN(gap)) gap = double.PositiveInfinity;
            if (gap <= largest) continue;
            largest = gap;
            worst = i;
        }

        if (count == 0) return null;
        // No measured model lies near the limit: rounding stays below 3e-5 of the largest answer, other answers start at 2e-4.
        double limit = (typeof(T) == typeof(float) ? 1e-4 : 1e-9) * expected.Concat(actual).Where(value => !double.IsInfinity(value)).Select(Math.Abs).DefaultIfEmpty().Max();
        return string.Format(CultureInfo.InvariantCulture, "{0}{1} of {2} answers differ, by up to {3:E2} (answer {4}: {5:R} against {6:R})",
            largest <= limit ? RoundingOnly : AnswersDiffer, count, expected.Length, largest, worst, expected[worst], actual[worst]);
    }

    /// <summary>One model's steps and what failed in them.</summary>
    private sealed class Run
    {
        private readonly Type _fixture;
        private readonly string _testMethod;
        private readonly Type _modelType;
        private readonly string _model;
        private readonly string _precision;
        private readonly Dictionary<string, string> _failures = new(StringComparer.Ordinal);
        private readonly HashSet<string> _attempted = new(StringComparer.Ordinal);
        private readonly bool _throughBuilder;
        private string? _uncompiled;

        internal Run(Type fixture, string testMethod, Type modelType, Type precision, string prefix = "")
        {
            _fixture = fixture;
            _testMethod = testMethod;
            _modelType = modelType;
            _model = PaperFidelityResultLog.ModelKey(modelType);
            _precision = prefix + precision.Name;
            _throughBuilder = prefix.Length > 0;
        }

        internal string? Difference<T>(double[] expected, double[] actual, double tolerance)
            => ModelLifecycleGate.Difference<T>(expected, actual, tolerance, typeof(SurvivalModelBase<T>).IsAssignableFrom(_modelType));

        internal bool HasFailed => _failures.Count > 0;

        internal void Attempt(string step, Func<string?> action) => AttemptAsync(step, () => Task.FromResult(action())).GetAwaiter().GetResult();

        internal async Task AttemptAsync(string step, Func<Task<string?>> action)
        {
            string name = _precision + "." + step;
            _attempted.Add(name);
            string? failure, kind = null;
            using (var fallbacks = new FallbackListener(_modelType))
            {
                try { failure = await action(); }
                // Any exception is this step's result; the test reports it by name.
                catch (Exception error)
                {
                    failure = $"{error.GetType().Name}: {error.Message}";
                    kind = ".Error";
                }

                _uncompiled ??= fallbacks.First;
                // Recorded, but no failure: whether the model is fast enough is the speed point's question.
                if (fallbacks.OnPurpose is { } reason && _attempted.Add(_precision + ".Compiled"))
                    PaperFidelityResultLog.Record(PaperFidelityCheck.Lifecycle, _fixture, _model, _precision + ".Compiled", "NotMeasured", reason, _testMethod);
            }

            if (failure is not null)
            {
                kind ??= failure.Contains(RoundingOnly) ? ".Rounding" : failure.Contains(AnswersDiffer) ? ".Different" : string.Empty;
                _failures[name + kind] = failure;
            }

            PaperFidelityResultLog.Record(PaperFidelityCheck.Lifecycle, _fixture, _model, name,
                failure is null ? "Matches" : "Failed", failure, _testMethod);
        }

        /// <summary>
        /// Saves and loads in the file the new process will load, so a large model is written once. Without a new process, or
        /// when the step fails, the file does not stay.
        /// </summary>
        internal string? InSavedFile(Func<string, string?> use)
        {
            string? shared = SharedFile();
            string path = shared ?? Path.Combine(Path.GetTempPath(), "aidotnet-lifecycle-" + Guid.NewGuid().ToString("N") + ".bin");
            bool keep = false;
            try
            {
                string? failure = use(path);
                keep = shared is not null && failure is null;
                return failure;
            }
            finally
            {
                if (!keep) File.Delete(path);
            }
        }

        private string? SharedFile()
        {
            string? directory = Environment.GetEnvironmentVariable(DirectoryVariable);
            if (string.IsNullOrWhiteSpace(directory)) return null;
            Directory.CreateDirectory(directory);
            string name = (_fixture.FullName ?? _fixture.Name) + "." + _precision;
            return Path.Combine(directory, string.Concat(name.Select(c => char.IsLetterOrDigit(c) || c == '.' ? c : '-')) + ".model");
        }

        /// <summary>Stores the answers beside the model that the Reload step saved; a model that failed that step left no file.</summary>
        internal void KeepForNewProcess(double[] answers)
        {
            if (SharedFile() is not { } path || !File.Exists(path)) return;
            File.WriteAllLines(path + ".answers", answers.Select(value => value.ToString("R", CultureInfo.InvariantCulture)));
        }

        internal void CompareWithSavedAnswers<T>(Func<string, double[]> load)
        {
            if (SharedFile() is not { } path)
                throw new InvalidOperationException($"{PhaseVariable}=load needs {DirectoryVariable}.");
            if (!File.Exists(path + ".answers")) return;
            var expected = File.ReadAllLines(path + ".answers").Select(line => double.Parse(line, CultureInfo.InvariantCulture)).ToArray();
            // Invoke-PaperFidelitySlice.ps1 requires this mark for every saved model.
            File.WriteAllText(path + ".loaded", string.Empty);
            Attempt("NewProcess", () => Difference<T>(expected, load(path), 0));
        }

        internal void Enforce()
        {
            var gaps = new Dictionary<string, string>(StringComparer.Ordinal);
            if (_uncompiled is { } warning)
            {
                string entry = _precision + "." + Reason(warning);
                // The network check predicts with the same predictor; what it lists already is not listed again.
                string checkedAlone = $"{ModelGateRecords.UncompiledGate}|{_model}|{_precision.Substring(_precision.LastIndexOf('.') + 1)}.";
                if (!_throughBuilder || !ModelGateRecords.Known.Any(known => known.StartsWith(checkedAlone, StringComparison.Ordinal)))
                    gaps[entry] = warning;
                PaperFidelityResultLog.Record(PaperFidelityCheck.Uncompiled, _fixture, _model, entry, "Failed", warning, _testMethod);
            }

            // A run that failed may have ended before it predicted, so it cannot tell that a fallback is gone.
            ModelGateRecords.Enforce(_model,
                (ModelGateRecords.LifecycleGate, _failures, entry => _attempted.Contains(entry) || _attempted.Contains(entry.Substring(0, entry.LastIndexOf('.')))),
                (ModelGateRecords.UncompiledGate, gaps, entry => !HasFailed && _attempted.Count > 0 && entry.StartsWith(_precision + ".", StringComparison.Ordinal)));
        }

        private static string Reason(string warning)
        {
            if (warning.Contains("not value-stable")) return "InputValuesCaptured";
            if (warning.Contains("answers differently")) return "AnswersDifferently";
            var match = UncompiledReason.Match(warning);
            return !match.Success ? "Unknown" : match.Groups[1].Success ? match.Groups[1].Value : match.Groups[2].Value;
        }
    }

    /// <summary>Hears the warnings with which the compiled predictor announces that it answers uncompiled.</summary>
    internal sealed class FallbackListener : TraceListener
    {
        private readonly string _model;
        private readonly StringBuilder _line = new();
        private readonly object _gate = new();

        internal FallbackListener(Type model)
        {
            _model = model.FullName ?? model.Name;
            Trace.Listeners.Add(this);
        }

        internal string? First { get; private set; }

        internal string? OnPurpose { get; private set; }

        public override bool IsThreadSafe => true;

        public override void TraceEvent(TraceEventCache? eventCache, string source, TraceEventType eventType, int id, string? message)
            => Hear(message);

        public override void TraceEvent(TraceEventCache? eventCache, string source, TraceEventType eventType, int id, string? format, params object?[]? args)
            => Hear(args is null || format is null ? format : string.Format(CultureInfo.InvariantCulture, format, args));

        public override void Write(string? message)
        {
            lock (_gate) _line.Append(message);
        }

        public override void WriteLine(string? message)
        {
            string line;
            lock (_gate)
            {
                line = _line.Append(message).ToString();
                _line.Clear();
            }

            Hear(line);
        }

        private void Hear(string? message)
        {
            if (message is null || !message.Contains(_model)) return;
            if (!FallbackWarnings.Any(warning => message.Contains(warning + _model))) return;
            // A program that failed leaves the answer to the other compiled plan, which reports for itself when it cannot.
            if (message.Contains(ProgramTierDisabled) && !message.Contains(PredictsUncompiled)) return;
            lock (_gate)
            {
                if (message.Contains(UncompiledOnPurpose)) OnPurpose ??= message;
                else First ??= message;
            }
        }

        protected override void Dispose(bool disposing)
        {
            Trace.Listeners.Remove(this);
            base.Dispose(disposing);
        }
    }
}
