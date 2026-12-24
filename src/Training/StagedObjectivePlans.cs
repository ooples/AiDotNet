using System.Collections.Concurrent;
using System.Runtime.ExceptionServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using OptimizerType = AiDotNet.Tensors.Engines.Compilation.OptimizerType;

namespace AiDotNet.Training;

/// <summary>
/// Loss and gradients of any objective of a staged model's prediction (<see cref="StagedTrainingStep{T}"/>), with the
/// model's forward and backward on a compiled plan and the objective itself on the eager tape.
/// </summary>
/// <remarks>
/// <para>
/// A caller's loss may read every row it is given, so it must never see a padded one, while a plan has one fixed output
/// shape. The plan therefore ends in a node that removes the padding, evaluates the loss on the real rows as the eager
/// step would, and hands the loss's gradient back padded with zeros. Batches with other input counts share one plan, and
/// the caller's loss needs no replay contract.
/// </para>
/// <para>
/// The plans only compute gradients. The update stays with the caller's optimizer, on the path the eager step takes.
/// </para>
/// </remarks>
internal sealed class StagedObjectivePlans<T>
{
    private static long s_lastKey;

    private readonly ClosureObjectiveState<T> _plans = new();
    private readonly long _key = Interlocked.Increment(ref s_lastKey);
    private Tensor<T>[] _parameters = Array.Empty<Tensor<T>>();

    /// <summary>Plans traced and compiled.</summary>
    internal int Compiles => _plans.Compiles;

    /// <summary>Plans currently held, at most <see cref="ClosureObjectiveState{T}.MaxPlans"/>.</summary>
    internal int PlanCount => _plans.PlanCount;

    /// <summary>
    /// Evaluates <paramref name="loss"/> of the staged forward's real rows.
    /// </summary>
    /// <param name="staged">The step's structure. It stops applying to the model once the forward has been traced.</param>
    /// <param name="forward">The model's training forward on the staged input.</param>
    /// <param name="loss">The objective, given the prediction without padding.</param>
    /// <param name="parameters">What the forward trains.</param>
    /// <param name="lossParameters">What the loss may read directly (a penalty on the weights, say).</param>
    /// <returns>The loss, and the gradient of every parameter that has one. The gradients live until the next call.</returns>
    /// <exception cref="ObjectiveFailedException">The loss itself threw.</exception>
    internal (T Loss, List<(Tensor<T> Parameter, Tensor<T> Gradient)> Gradients) Evaluate(
        StagedTrainingStep<T> staged,
        Func<Tensor<T>> forward,
        Func<Tensor<T>, Tensor<T>> loss,
        IReadOnlyList<Tensor<T>> parameters,
        IReadOnlyList<Tensor<T>> lossParameters)
    {
        // The plan keeps its buffers beyond this step, and the enclosing step's tape must not see how it computes.
        using var arena = TensorArena.Suspend();
        using var scope = TensorScope.Suspend();
        using var noTape = GradientTape<T>.RecordOn(null);
        if (!SameParameters(parameters))
        {
            _plans.Clear(keepAlive: null);
            _parameters = parameters.ToArray();
        }

        var host = new HostObjective(staged, loss, lossParameters);
        long key = _key;
        HostObjective.Active[key] = host;
        ClosureObjectiveState<T>.Entry? rebound = null;
        try
        {
            Tensor<T> Objective() => HostObjective.Record(AiDotNetEngine.Current, forward(), key);
            var entry = Select(Objective, out rebound);
            staged.Dispose();
            entry.Plan.Step();
            if (!host.Evaluated) throw new InvalidOperationException("The compiled step did not evaluate its objective.");
            return (host.Loss, Merge(entry.Plan.Gradients, host));
        }
        catch (Exception) when (host.Failure is not null)
        {
            throw new ObjectiveFailedException(host.Failure);
        }
        finally
        {
            HostObjective.Active.TryRemove(key, out _);
            rebound?.RestoreLeaves();
        }
    }

    /// <summary>Drops every plan.</summary>
    internal void Clear() => _plans.Clear(keepAlive: null);

    // The plan whose trace has this step's signature, holding this step's data; compiled from this step when none has.
    private ClosureObjectiveState<T>.Entry Select(Func<Tensor<T>> objective, out ClosureObjectiveState<T>.Entry? rebound)
    {
        rebound = null;
        if (_plans.PlanCount > 0
            && _plans.Probe(objective, _parameters, out var signature, out var leaves, out _) == ClosureGuardResult.Matched
            && signature is not null
            && _plans.Find(signature) is { } cached)
        {
            if (cached.TryRebind(leaves, out _))
            {
                rebound = cached;
                return cached;
            }

            _plans.Remove(cached, keepAlive: null);
        }

        var plan = CompiledTapeTrainingStep<T>.CompileClosurePlan(objective, _parameters, out var guard, out var planLeaves,
            out var shapes, out _, out string? reason);
        if (guard is null)
        {
            plan.Dispose();
            throw new InvalidOperationException("The staged forward cannot be replayed: " + (reason ?? "it could not be signed"));
        }

        // A zero rate: the plan supplies gradients, and the caller's optimizer makes the update.
        plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 0.0, beta1: 0.9, beta2: 0.999, eps: 1e-8, weightDecay: 0);
        var entry = new ClosureObjectiveState<T>.Entry(plan, guard, planLeaves, shapes);
        _plans.Add(entry, keepAlive: null);
        _plans.Compiles++;
        return entry;
    }

    private List<(Tensor<T> Parameter, Tensor<T> Gradient)> Merge(Tensor<T>[] planGradients, HostObjective host)
    {
        var merged = new List<(Tensor<T> Parameter, Tensor<T> Gradient)>(_parameters.Length);
        var direct = host.ParameterGradients;
        for (int i = 0; i < _parameters.Length; i++)
        {
            var gradient = host.ReachedPrediction && i < planGradients.Length ? planGradients[i] : null;
            if (direct.TryGetValue(_parameters[i], out var own))
            {
                gradient = gradient is null ? own : AiDotNetEngine.Current.TensorAdd(gradient, own);
                direct.Remove(_parameters[i]);
            }

            if (gradient is not null) merged.Add((_parameters[i], gradient));
        }

        foreach (var rest in direct) merged.Add((rest.Key, rest.Value));
        return merged;
    }

    private bool SameParameters(IReadOnlyList<Tensor<T>> parameters)
    {
        if (parameters.Count != _parameters.Length) return false;
        for (int i = 0; i < _parameters.Length; i++)
            if (!ReferenceEquals(parameters[i], _parameters[i])) return false;
        return true;
    }

    /// <summary>The caller's loss threw while the plan evaluated it; <see cref="Rethrow"/> throws that exception.</summary>
    internal sealed class ObjectiveFailedException : Exception
    {
        private readonly ExceptionDispatchInfo _failure;

        internal ObjectiveFailedException(ExceptionDispatchInfo failure)
            : base("The training objective failed.", failure.SourceException) => _failure = failure;

        internal void Rethrow() => _failure.Throw();
    }

    /// <summary>One step's objective, found by the plan's last node through a key that never changes.</summary>
    private sealed class HostObjective
    {
        // A plan compares and freezes what its nodes capture. The key is all they capture, so any objective replays.
        internal static readonly ConcurrentDictionary<long, HostObjective> Active = new();

        private readonly StagedTrainingStep<T> _staged;
        private readonly Func<Tensor<T>, Tensor<T>> _loss;
        private readonly IReadOnlyList<Tensor<T>> _parameters;
        private Tensor<T>? _predictionGradient;

        internal HostObjective(StagedTrainingStep<T> staged, Func<Tensor<T>, Tensor<T>> loss, IReadOnlyList<Tensor<T>> parameters)
        {
            _staged = staged;
            _loss = loss;
            _parameters = parameters;
            Loss = MathHelper.GetNumericOperations<T>().Zero;
        }

        internal T Loss { get; private set; }

        internal bool Evaluated { get; private set; }

        internal bool ReachedPrediction => _predictionGradient is not null;

        internal ExceptionDispatchInfo? Failure { get; private set; }

        internal Dictionary<Tensor<T>, Tensor<T>> ParameterGradients { get; } = new(TensorReferenceComparer<Tensor<T>>.Instance);

        internal static Tensor<T> Record(IEngine engine, Tensor<T> prediction, long key)
        {
            var scope = GraphMode.Current
                ?? throw new InvalidOperationException("The objective of a staged step is recorded in a trace.");
            scope.BindEngineIfUnset(engine);
            return RecordNode(scope, prediction, key);
        }

        // Its own method, so that the delegates capture neither the engine nor the scope.
        private static Tensor<T> RecordNode(LazyTensorScope scope, Tensor<T> prediction, long key)
            => scope.RecordVariadic(LazyNodeType.Custom, "HostObjective", new[] { prediction }, new[] { 1 },
                (replay, result) => Find(key).Evaluate(replay, prediction, result), Backward, new object[] { key });

        private static HostObjective Find(long key) => Active.TryGetValue(key, out var host)
            ? host
            : throw new InvalidOperationException("The compiled step has no objective.");

        private void Evaluate(IEngine engine, Tensor<T> prediction, Tensor<T> result)
        {
            int suppressed = NoGradScope<T>.SuspendSuppression();
            try
            {
                using var tape = new GradientTape<T>(TrainingTapeOptions.Step);
                var real = _staged.RemovePadding(prediction);
                var loss = _loss(real)
                    ?? throw new InvalidOperationException("A training objective returned null instead of a scalar loss tensor.");
                var sources = new List<Tensor<T>>(_parameters.Count + 1) { real };
                sources.AddRange(_parameters);
                var gradients = tape.ComputeGradients(loss, sources);
                Loss = loss.Length > 0 ? loss[0] : MathHelper.GetNumericOperations<T>().Zero;
                // Copies: the tape releases its own tensors when it is disposed.
                _predictionGradient = gradients.TryGetValue(real, out var gradient) && gradient is not null
                    ? _staged.PadGradient(gradient, prediction)
                    : null;
                ParameterGradients.Clear();
                foreach (var parameter in _parameters)
                    if (gradients.TryGetValue(parameter, out var direct) && direct is not null)
                        ParameterGradients[parameter] = new Tensor<T>(direct.ToArray(), parameter.Shape.ToArray());
                Evaluated = true;
            }
            catch (Exception ex)
            {
                Failure = ExceptionDispatchInfo.Capture(ex);
                throw;
            }
            finally
            {
                NoGradScope<T>.RestoreSuppression(suppressed);
            }

            using var noGrad = new NoGradScope<T>();
            DirectGpuTensorEngine.CopyResultInto(engine, new Tensor<T>(new[] { Loss }, new[] { 1 }), result);
        }

        private static void Backward(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output, object[] savedState,
            IEngine engine, Dictionary<Tensor<T>, Tensor<T>> gradients)
        {
            // The node is the plan's root, so gradOutput is one.
            var gradient = Find((long)savedState[0])._predictionGradient ?? new Tensor<T>(inputs[0].Shape.ToArray());
            DifferentiableOps.AccumulateGrad(gradients, inputs[0], gradient, engine);
        }
    }
}
