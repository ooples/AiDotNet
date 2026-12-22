using System;
using System.Collections.Generic;
using System.Reflection;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Optimizers;

public abstract partial class GradientBasedOptimizerBase<T, TInput, TOutput>
{
    // torch.optim keeps state["step"] per parameter and advances it only when that parameter has a gradient, so bias
    // correction (and every other formula of the step count) sees the number of updates the parameter really took.
    // An optimizer here has one counter field. This part of the base class keeps, per parameter, how many of the
    // counted steps the parameter missed, and runs StepCore with the counter set to the parameter's own count. The
    // field itself always holds the optimizer's global step between steps.

    /// <summary>The steps one parameter missed, and the step that last updated it.</summary>
    private sealed class ParameterStepCount
    {
        public int Missed;
        public long UpdatedAt;
    }

    private readonly Dictionary<Tensor<T>, ParameterStepCount> _parameterStepCounts =
        new(TensorReferenceComparer<Tensor<T>>.Instance);

    // Missed steps restored from a checkpoint by parameter index, until a step names the parameters.
    private Dictionary<int, int>? _pendingMissedSteps;

    // The steps missed by a parameter that has not been updated yet. A fresh optimizer starts at 0 and every accepted
    // step adds one, so a parameter first seen at step n starts from count 0. A checkpoint without per-parameter counts
    // also starts at 0, which gives every parameter the saved global step.
    private int _missedByUnseenParameter;

    // The counter after the last step. Another value means the counter was reset without Reset(), so the counts are
    // stale; null means the counter was just restored and its value is taken as it is.
    private int? _stepCounterAfterLastStep;

    // Identifies the logical step that marks parameters as updated; 0 marks none.
    private long _stepStamp;

    private bool _steppingParameterGroup;
    private int _missedByActiveParameters;
    private IReadOnlyList<Tensor<T>>? _groupedStepParameters;
    private int? _streamingStepTarget;

    /// <summary>
    /// Whether this optimizer's formulas use the step count of each parameter, as torch.optim's do. An optimizer whose
    /// reference implementation counts steps once for all parameters, that keeps the counts itself, or whose counter
    /// enters no formula returns false. Optimizers without a counter field are unaffected.
    /// </summary>
    private protected virtual bool CountsStepsPerParameter => true;

    /// <summary>
    /// The optimizer's global step for <paramref name="counter"/>, the counter field read inside
    /// <see cref="StepCore"/>. Anything that follows the training schedule and not a parameter's own history uses this.
    /// </summary>
    private protected int GlobalStep(int counter) => counter + _missedByActiveParameters;

    /// <summary>
    /// All parameters of the running step. <see cref="StepCore"/> receives only some of them when they have different
    /// step counts; anything laid out over the whole list (AdamW's masks) uses this.
    /// </summary>
    private protected IReadOnlyList<Tensor<T>> AllStepParameters(TapeStepContext<T> context)
        => _groupedStepParameters ?? context.Parameters;

    /// <summary>Runs <see cref="StepCore"/> with the counter at each parameter's own step count.</summary>
    private void StepWithParameterCounts(TapeStepContext<T> context)
    {
        var fields = CountsStepsPerParameter ? GetStepCounterFields() : Array.Empty<FieldInfo>();
        if (fields.Length == 0)
        {
            StepCore(context);
            return;
        }

        var counter = fields[0];
        int step = ReadCounter(counter);
        DropStaleStepCounts(step);
        PrepareTapeState(context);
        if (!_inIncrementalStreamingStep) _stepStamp++;

        var updated = new List<(Tensor<T> Parameter, ParameterStepCount Count)>(context.Parameters.Count);
        int missed = 0;
        bool mixed = false;
        for (int i = 0; i < context.Parameters.Count; i++)
        {
            var parameter = context.Parameters[i];
            if (parameter is null || !ReceivesGradient(context, parameter)) continue;
            if (!_parameterStepCounts.TryGetValue(parameter, out var count))
                _parameterStepCounts[parameter] = count = new ParameterStepCount { Missed = _missedByUnseenParameter };
            if (updated.Count == 0) missed = count.Missed;
            else mixed |= count.Missed != missed;
            updated.Add((parameter, count));
        }

        try
        {
            if (mixed) StepParameterGroups(context, updated, counter, step);
            else RunStepCoreAt(context, counter, step, missed);
        }
        finally
        {
            int after = ReadCounter(counter);
            _stepCounterAfterLastStep = after;
            // An optimizer that rejects the step (non-finite gradients) leaves its counter, and then no count changes.
            if (after != step)
            {
                foreach (var (_, count) in updated) count.UpdatedAt = _stepStamp;
                if (_inIncrementalStreamingStep) _streamingStepTarget = after;
                else CountMissedSteps();
            }
        }
    }

    // The parameters have different step counts: one StepCore call per count. Everything a step does once over all
    // gradients is done here first; the groups share the gradient dictionary, so an anomaly guard sees every gradient
    // and rejects all groups or none.
    private void StepParameterGroups(
        TapeStepContext<T> context, List<(Tensor<T> Parameter, ParameterStepCount Count)> updated, FieldInfo counter, int step)
    {
        if (ClipsGradientsInStepCore && !GradientsClippedAhead && GradientOptions.EnableGradientClipping)
        {
            SparseEmbeddingOptimizerHelpers.MaterializeSparseIntoGradientsDict(context, Engine);
            ApplyConfiguredTapeGradientClipping(context);
        }
        GradientsClippedAhead = true;

        var groups = new SortedDictionary<int, List<Tensor<T>>>();
        foreach (var (parameter, count) in updated)
        {
            if (!groups.TryGetValue(count.Missed, out var group)) groups[count.Missed] = group = new List<Tensor<T>>();
            group.Add(parameter);
        }

        _groupedStepParameters = context.Parameters;
        _steppingParameterGroup = true;
        try
        {
            foreach (var group in groups)
            {
                if (!RunStepCoreAt(new TapeStepContext<T>(group.Value, context.Gradients, context.Loss), counter, step, group.Key))
                    break;
            }
        }
        finally
        {
            _steppingParameterGroup = false;
            _groupedStepParameters = null;
        }
    }

    // Returns whether StepCore took the step. The counter ends at the global step again, advanced as StepCore advanced it.
    private bool RunStepCoreAt(TapeStepContext<T> context, FieldInfo counter, int step, int missed)
    {
        int own = step - missed;
        if (missed != 0) counter.SetValue(this, own);
        _missedByActiveParameters = missed;
        try
        {
            StepCore(context);
            return ReadCounter(counter) != own;
        }
        finally
        {
            _missedByActiveParameters = 0;
            if (missed != 0) counter.SetValue(this, ReadCounter(counter) + missed);
        }
    }

    private int ReadCounter(FieldInfo counter) => counter.GetValue(this) is int value ? value : 0;

    private static bool ReceivesGradient(TapeStepContext<T> context, Tensor<T> parameter)
        => (context.Gradients.TryGetValue(parameter, out var gradient) && gradient is not null)
           || SparseEmbeddingOptimizerHelpers.HasSparseEmbeddingGrad(parameter);

    // Closes an accepted step: every known parameter it did not update missed it.
    private void CountMissedSteps()
    {
        _missedByUnseenParameter++;
        foreach (var count in _parameterStepCounts.Values)
            if (count.UpdatedAt != _stepStamp) count.Missed++;
    }

    private void DropStaleStepCounts(int step)
    {
        if (_stepCounterAfterLastStep is { } expected && expected != step) ClearStepCounts();
    }

    private void ClearStepCounts()
    {
        _parameterStepCounts.Clear();
        _pendingMissedSteps = null;
        _missedByUnseenParameter = 0;
        _stepCounterAfterLastStep = null;
    }

    // A logical streaming step delivers its parameters in batches, each through Step. The parameters no batch updated
    // are known only when the logical step ends.
    private void BeginStreamingStepCounts()
    {
        _stepStamp++;
        _streamingStepTarget = null;
    }

    private void EndStreamingStepCounts()
    {
        if (_streamingStepTarget is not { } target) return;
        _streamingStepTarget = null;
        CountMissedSteps();
        // A rejected last batch leaves the counter where the logical step began, although earlier batches were applied.
        var fields = GetStepCounterFields();
        if (fields.Length > 0) fields[0].SetValue(this, target);
        _stepCounterAfterLastStep = target;
    }

    private bool HasPendingMissedSteps => _pendingMissedSteps is { Count: > 0 };

    private void BindPendingMissedSteps(int parameterIndex, Tensor<T> parameter)
    {
        if (_pendingMissedSteps is null || !_pendingMissedSteps.TryGetValue(parameterIndex, out int missed)) return;
        _parameterStepCounts[parameter] = new ParameterStepCount { Missed = missed };
        _pendingMissedSteps.Remove(parameterIndex);
    }

    /// <summary>
    /// The number of the optimizer's <paramref name="step"/> steps that updated <paramref name="parameter"/>.
    /// </summary>
    private int UpdatesOf(Tensor<T> parameter, int step)
    {
        if (!CountsStepsPerParameter) return step;
        DropStaleStepCounts(step);
        return step - MissedStepsOf(parameter);
    }

    private int MissedStepsOf(Tensor<T> parameter)
        => _parameterStepCounts.TryGetValue(parameter, out var count) ? count.Missed : _missedByUnseenParameter;

    /// <summary>
    /// The steps <paramref name="parameter"/> missed, or those restored for index <paramref name="parameterIndex"/> when
    /// no step has bound them yet. A sharded run saves them per canonical parameter.
    /// </summary>
    internal int MissedStepsOf(Tensor<T> parameter, int parameterIndex)
        => _pendingMissedSteps is not null && _pendingMissedSteps.TryGetValue(parameterIndex, out int missed)
            ? missed
            : MissedStepsOf(parameter);

    // Restores counts that are known by parameter index: a checkpoint's, or a compiled plan's.
    private void RestoreStepCounts(Dictionary<int, int> missedByIndex, int missedByUnseen)
    {
        ClearStepCounts();
        _pendingMissedSteps = missedByIndex;
        _missedByUnseenParameter = missedByUnseen;
    }

    private void WriteStepCounts(System.IO.BinaryWriter writer)
    {
        var missedByIndex = new SortedDictionary<int, int>();
        int missedByUnseen = 0;
        var fields = CountsStepsPerParameter ? GetStepCounterFields() : Array.Empty<FieldInfo>();
        // Counts mean something only next to the counter they belong to, and the payload carries only "_tapeStep".
        if (fields.Length > 0 && fields[0].Name == "_tapeStep")
        {
            lock (_tapeStateSync)
            {
                DropStaleStepCounts(ReadCounter(fields[0]));
                missedByUnseen = _missedByUnseenParameter;
                if (_pendingMissedSteps is not null)
                    foreach (var entry in _pendingMissedSteps) missedByIndex[entry.Key] = entry.Value;
                foreach (var entry in _parameterStepCounts)
                    if (_tapeParameterIndices.TryGetValue(entry.Key, out int index)) missedByIndex[index] = entry.Value.Missed;
            }
        }

        writer.Write(missedByUnseen);
        writer.Write(missedByIndex.Count);
        foreach (var entry in missedByIndex)
        {
            writer.Write(entry.Key);
            writer.Write(entry.Value);
        }
    }

    private static (Dictionary<int, int> MissedByIndex, int MissedByUnseen) ReadStepCounts(System.IO.BinaryReader reader, int step)
    {
        int missedByUnseen = reader.ReadInt32();
        int entries = reader.ReadInt32();
        long remaining = reader.BaseStream.Length - reader.BaseStream.Position;
        if (missedByUnseen < 0 || missedByUnseen > step || entries < 0 || entries > remaining / (2 * sizeof(int)))
        {
            throw new InvalidOperationException(
                $"Optimizer checkpoint declares invalid per-parameter step counts ({entries} entries, default {missedByUnseen}).");
        }

        var missedByIndex = new Dictionary<int, int>(entries);
        for (int i = 0; i < entries; i++)
        {
            int index = reader.ReadInt32();
            int missed = reader.ReadInt32();
            if (index < 0 || missed < 0 || missed > step || missedByIndex.ContainsKey(index))
            {
                throw new InvalidOperationException(
                    $"Optimizer checkpoint has an invalid per-parameter step count (parameter {index}, {missed} missed steps).");
            }
            missedByIndex[index] = missed;
        }
        return (missedByIndex, missedByUnseen);
    }
}
