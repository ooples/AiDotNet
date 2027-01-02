using System.Globalization;
using System.Text;
using AiDotNet.DistributedTraining;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using Newtonsoft.Json;

namespace AiDotNet;

/// <content>
/// Hyperparameter search on several processes: process 0 chooses the values of each trial and all processes train it together.
/// </content>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    private const int NextTrial = 1;
    private const int SearchFinished = 2;

    /// <summary>
    /// Runs the configured search. With several processes only process 0 searches; the others train the trials it sends.
    /// </summary>
    private HyperparameterOptimizationResult<T> RunSearch(
        IHyperparameterOptimizer<T, TInput, TOutput> search,
        HyperparameterSearchSpace space,
        FailureSharingBackend<T>? processes,
        Func<Dictionary<string, object>, T> trial)
    {
        if (processes is null)
        {
            Exception? lastSingleFailure = null;
            try
            {
                return search.Optimize(
                    values =>
                    {
                        try
                        {
                            return trial(values);
                        }
                        catch (Exception ex)
                        {
                            lastSingleFailure = ex;
                            throw;
                        }
                    },
                    space,
                    _hyperparameterTrials);
            }
            catch (Exception ex) when (lastSingleFailure is not null && ex is not OperationCanceledException)
            {
                throw new InvalidOperationException(
                    $"The hyperparameter search failed: {ex.Message} The last failed trial: {lastSingleFailure.Message}",
                    lastSingleFailure);
            }
        }

        var started = DateTime.UtcNow;
        var trials = new List<HyperparameterTrial<T>>();
        Exception? lastFailure = null;
        T RunTogether(Func<Dictionary<string, object>> receive)
        {
            var record = new HyperparameterTrial<T>(trials.Count);
            trials.Add(record);
            try
            {
                record.Parameters = receive();

                // Process 0's score counts: models that each process fits by itself can differ.
                T score = processes.Broadcast(new Vector<T>(new[] { trial(record.Parameters) }), root: 0)[0];
                processes.Check();
                record.Complete(score);
                return score;
            }
            catch (Exception ex)
            {
                // The trial fails on every process, and all of them go on with the next one.
                processes.ReportFailure(ex);
                processes.Resume();
                record.Fail();
                lastFailure = ex;
                throw;
            }
        }

        if (processes.Rank == 0)
        {
            HyperparameterOptimizationResult<T> result;
            try
            {
                result = search.Optimize(
                    values =>
                    {
                        CollectiveValues<T>.BroadcastInt(processes, NextTrial);
                        return RunTogether(() =>
                        {
                            BroadcastByteArray(processes, WriteTrialValues(values), root: 0);
                            return values;
                        });
                    },
                    space,
                    _hyperparameterTrials);
            }
            catch (Exception ex) when (lastFailure is not null)
            {
                throw new InvalidOperationException(
                    $"The hyperparameter search failed: {ex.Message} The last failed trial: {lastFailure.Message}", lastFailure);
            }

            int best = WinningEvaluationIndex(result, trials);
            CollectiveValues<T>.BroadcastInt(processes, SearchFinished);
            CollectiveValues<T>.BroadcastInt(processes, best);
            return result;
        }

        while (CollectiveValues<T>.BroadcastInt(processes, 0) == NextTrial)
        {
            try
            {
                RunTogether(() => ReadTrialValues(BroadcastByteArray(processes, null, root: 0)));
            }
            catch (Exception ex)
            {
                // Process 0 decides what a failed trial means and goes on with the next one.
                System.Diagnostics.Trace.TraceWarning($"[AiDotNet] Search trial {trials.Count - 1} failed: {ex.Message}");
            }
        }

        var winner = trials[CollectiveValues<T>.BroadcastInt(processes, 0)];
        var ended = DateTime.UtcNow;
        return new HyperparameterOptimizationResult<T>
        {
            BestTrial = winner,
            AllTrials = trials,
            BestParameters = winner.Parameters,
            BestObjectiveValue = winner.ObjectiveValue,
            SearchSpace = space,
            TotalTrials = trials.Count,
            CompletedTrials = trials.Count(ran => ran.Status == TrialStatus.Complete),
            FailedTrials = trials.Count(ran => ran.Status == TrialStatus.Failed),
            StartTime = started,
            EndTime = ended,
            TotalTime = ended - started,
        };
    }

    /// <summary>Maps the search's winning trial to the evaluation order seen by all processes.</summary>
    internal static int WinningEvaluationIndex(HyperparameterOptimizationResult<T> result, List<HyperparameterTrial<T>> evaluations)
    {
        var winner = result.BestTrial ?? throw new InvalidOperationException("The search returned no winning trial.");
        // Standard searches pass the trial's dictionary to the objective. If a search copies or reuses
        // dictionaries, use the winning trial's position among all attempts, including failed attempts.
        int ordinal = result.AllTrials.FindIndex(t => t.TrialId == winner.TrialId);
        if (ordinal < 0) ordinal = winner.TrialNumber;
        bool Matches(HyperparameterTrial<T> ran) => ran.Status == TrialStatus.Complete
            && Equals(ran.ObjectiveValue, winner.ObjectiveValue)
            && WriteTrialValues(ran.Parameters).SequenceEqual(WriteTrialValues(winner.Parameters));
        int identity = evaluations.FindIndex(ran => ReferenceEquals(ran.Parameters, winner.Parameters) && Matches(ran));
        if (identity >= 0 && evaluations.FindLastIndex(ran => ReferenceEquals(ran.Parameters, winner.Parameters)) == identity)
            return identity;
        if (ordinal >= 0 && ordinal < evaluations.Count && Matches(evaluations[ordinal])) return ordinal;
        throw new InvalidOperationException("The winning trial does not identify a completed evaluation.");
    }

    /// <summary>The error a trial is judged by: on the validation rows, or on the training rows if there are none.</summary>
    /// <exception cref="InvalidOperationException">There is no error to judge by, which fails the trial.</exception>
    private T TrialError(
        OptimizationResult<T, TInput, TOutput> result,
        TInput? xValidation, TOutput? yValidation, TInput xTraining, TOutput yTraining, int featureCount)
    {
        bool validates = xValidation is not null && yValidation is not null && HasRows(xValidation);

        // Survival models have no MSE: judge them by 1 minus the concordance index.
        var survivalScores = result.ValidationResult?.SurvivalStats?.ConcordanceIndex is not null
            ? result.ValidationResult.SurvivalStats
            : result.TrainingResult?.SurvivalStats;
        if (survivalScores is not null)
            return AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>().FromDouble(survivalScores.Loss);

        var statistics = (validates ? result.ValidationResult : result.TrainingResult)?.ErrorStats;

        // Statistics that were never computed have no errors listed and read as an error of 0.
        if (statistics is { ErrorList.Count: > 0 }) return statistics.MSE;
        if (result.BestSolution is { } trained)
        {
            var measured = validates && xValidation is not null && yValidation is not null
                ? BuildDirectBranchDatasetResult(trained, xValidation, yValidation, featureCount)
                : BuildDirectBranchDatasetResult(trained, xTraining, yTraining, featureCount);
            if (measured?.ErrorStats is { ErrorList.Count: > 0 } computed) return computed.MSE;
        }

        throw new InvalidOperationException("The trial's training returned no error to judge it by.");
    }

    private static byte[] WriteTrialValues(Dictionary<string, object> values)
    {
        var entries = values.OrderBy(entry => entry.Key, StringComparer.Ordinal)
            .Select(entry => new[] { entry.Key, TypeOf(entry), Text(entry.Value) });
        return Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(entries.ToArray()));

        static string TypeOf(KeyValuePair<string, object> entry)
            => entry.Value is IConvertible and not DBNull
                ? entry.Value.GetType().AssemblyQualifiedName ?? string.Empty
                : throw new NotSupportedException(
                    $"The value of '{entry.Key}' cannot be sent to the other processes. Use numbers, text, booleans or enums.");

        static string Text(object value) => value switch
        {
            double number => number.ToString("R", CultureInfo.InvariantCulture),
            float number => number.ToString("R", CultureInfo.InvariantCulture),
            Enum name => name.ToString(),
            _ => Convert.ToString(value, CultureInfo.InvariantCulture) ?? string.Empty,
        };
    }

    private static Dictionary<string, object> ReadTrialValues(byte[] sent)
    {
        var entries = JsonConvert.DeserializeObject<string[][]>(Encoding.UTF8.GetString(sent))
            ?? throw new InvalidOperationException("Process 0 sent no trial values.");
        return entries.ToDictionary(entry => entry[0], entry =>
        {
            var type = Type.GetType(entry[1], throwOnError: false)
                ?? throw new InvalidOperationException($"This process does not know the type of the value '{entry[0]}'.");
            if (!type.IsEnum && !typeof(IConvertible).IsAssignableFrom(type))
            {
                throw new InvalidOperationException($"The value '{entry[0]}' is not a number, text, boolean or enum.");
            }

            return type.IsEnum ? Enum.Parse(type, entry[2]) : Convert.ChangeType(entry[2], type, CultureInfo.InvariantCulture);
        });
    }
}
