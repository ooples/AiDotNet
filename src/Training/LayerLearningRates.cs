using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Training;

/// <summary>
/// The learning rate of one parameter group as a function of the optimizer's rate: <c>min(rate * Scale, Cap)</c>.
/// </summary>
/// <param name="Scale">The multiple of the optimizer's rate.</param>
/// <param name="Cap">The largest rate, or positive infinity for none.</param>
internal readonly record struct LayerLearningRate(double Scale, double Cap)
{
    /// <summary>The optimizer's own rate.</summary>
    internal static readonly LayerLearningRate Base = new(1.0, double.PositiveInfinity);

    /// <summary>The rate at the optimizer's rate <paramref name="baseRate"/>.</summary>
    internal double At(double baseRate) => Math.Min(baseRate * Scale, Cap);

    /// <summary>The group's rate as a multiple of <paramref name="baseRate"/>.</summary>
    internal double Factor(double baseRate) => baseRate > 0 ? Math.Min(Scale, Cap / baseRate) : Scale;
}

/// <summary>A plan's learning-rate schedule for one parameter group: the optimizer's own schedule at the group's rate.</summary>
internal sealed class LayerLearningRateSchedule : LrSchedule
{
    private readonly LrSchedule _inner;
    private readonly LayerLearningRate _rate;

    internal LayerLearningRateSchedule(LrSchedule inner, LayerLearningRate rate)
    {
        _inner = inner;
        _rate = rate;
    }

    /// <inheritdoc/>
    public override double GetLr(int step) => _rate.At(_inner.GetLr(step));

    /// <summary>
    /// The optimizer's own schedule. The group's scale and cap belong to the model's layers, so a loaded state takes them
    /// from the model it is loaded into (see <see cref="LayerLearningRates{T}.ReapplyTo"/>).
    /// </summary>
    internal override FusedLrScheduleCheckpoint? TryCaptureCheckpoint() => _inner.TryCaptureCheckpoint();
}

/// <summary>
/// The learning rate of every parameter tensor below a set of layers, from the layers' own policies
/// (<see cref="LayerBase{T}.LearningRateScale"/>, <see cref="LayerBase{T}.MaxLearningRate"/> and the per-tensor scales and
/// caps): PyTorch's <c>param_groups</c>.
/// </summary>
/// <typeparam name="T">The numeric type of the parameters.</typeparam>
internal sealed class LayerLearningRates<T>
{
    private readonly Dictionary<Tensor<T>, LayerLearningRate> _rates;

    private LayerLearningRates(Dictionary<Tensor<T>, LayerLearningRate> rates) => _rates = rates;

    /// <summary>The tensors whose rate differs from the optimizer's.</summary>
    internal IReadOnlyDictionary<Tensor<T>, LayerLearningRate> Rates => _rates;

    /// <summary>
    /// Resolves the rate of every tensor, or returns null when the policies cannot be expressed as one rate per tensor.
    /// </summary>
    /// <param name="layers">The network's layers.</param>
    /// <param name="reason">Why the policies cannot be expressed, or null.</param>
    /// <remarks>
    /// The nearest declaring layer sets the rate, as the step's own walk in <c>GradientBasedOptimizerBase</c> does: a child's
    /// scale and cap replace its parent's. A layer's per-tensor scales and caps apply on top of its rate.
    /// </remarks>
    internal static LayerLearningRates<T>? TryResolve(IReadOnlyList<ILayer<T>> layers, out string? reason)
    {
        var rates = new Dictionary<Tensor<T>, LayerLearningRate>(TensorReferenceComparer<Tensor<T>>.Instance);
        var setBy = new Dictionary<Tensor<T>, Node>(TensorReferenceComparer<Tensor<T>>.Instance);
        var pending = new Stack<Node>();
        for (int i = layers.Count - 1; i >= 0; i--) pending.Push(new Node(layers[i], null, LayerLearningRate.Base, false));
        var seen = new HashSet<ILayer<T>>(TensorReferenceComparer<ILayer<T>>.Instance);
        while (pending.Count > 0)
        {
            var node = pending.Pop();
            if (!seen.Add(node.Layer)) continue;
            if (node.Layer is not LayerBase<T> owner)
            {
                if (node.Rate != LayerLearningRate.Base && node.Layer.ParameterCount > 0)
                {
                    reason = $"{node.Layer.GetType().Name} is no LayerBase, so its tensors cannot be matched to its parent's rate";
                    return null;
                }

                continue;
            }

            if (owner.DeclaresLearningRatePolicy && node.BelowSegments)
            {
                reason = $"{owner.GetType().Name} declares a rate below a layer with per-tensor rates";
                return null;
            }

            var rate = owner.LearningRateScale != 1.0 || owner.MaxLearningRate.HasValue
                ? new LayerLearningRate(owner.LearningRateScale, owner.MaxLearningRate ?? double.PositiveInfinity)
                : node.Rate;
            var current = new Node(owner, node, rate, node.BelowSegments);
            // A child writes over what its parents set for the same tensor; two unrelated layers that share a tensor must agree.
            bool Set(Tensor<T> tensor, LayerLearningRate value)
            {
                if (setBy.TryGetValue(tensor, out var other) && !other.IsAncestorOf(current)
                    && (rates.TryGetValue(tensor, out var known) ? known : LayerLearningRate.Base) != value) return false;
                setBy[tensor] = current;
                if (value == LayerLearningRate.Base) rates.Remove(tensor);
                else rates[tensor] = value;
                return true;
            }

            bool agreed = true;
            if (!node.BelowSegments)
                foreach (var tensor in owner.GetTrainableParameters())
                    if (tensor is not null) agreed &= Set(tensor, rate);

            var scales = owner.OwnParameterLearningRateSegments;
            var caps = owner.OwnParameterMaxLearningRates;
            bool segmented = scales is { Count: > 0 } || caps is { Count: > 0 };
            if (segmented)
            {
                var tensors = new List<(Tensor<T> Tensor, int Offset, bool Trainable)>();
                if (!owner.TryGetParameterTensors(tensors))
                {
                    reason = $"{owner.GetType().Name} has per-tensor rates but holds parameters outside its tensors";
                    return null;
                }

                foreach (var (tensor, offset, trainable) in tensors)
                {
                    if (!trainable) continue;
                    var value = rate;
                    if (!TryApply(scales, offset, tensor.Length, (r, f) => new LayerLearningRate(r.Scale * f,
                                Math.Min(r.Cap * f, owner.MaxLearningRate ?? double.PositiveInfinity)), rate, ref value)
                        || !TryApply(caps, offset, tensor.Length, (r, c) => new LayerLearningRate(r.Scale, Math.Min(r.Cap, c)), rate, ref value))
                    {
                        reason = $"{owner.GetType().Name} declares different rates inside one tensor";
                        return null;
                    }

                    agreed &= Set(tensor, value);
                }
            }

            if (!agreed)
            {
                reason = $"{owner.GetType().Name} shares a tensor with a layer of another rate";
                return null;
            }

            var subLayers = owner.GetSubLayers();
            if (subLayers is not null)
                for (int i = subLayers.Count - 1; i >= 0; i--)
                    pending.Push(new Node(subLayers[i], current, rate, node.BelowSegments || segmented));
        }

        reason = null;
        return new LayerLearningRates<T>(rates);
    }

    /// <summary>
    /// Applies the segments that cover the tensor, the last one winning as in the step's own walk; false when a segment
    /// covers only a part of it.
    /// </summary>
    private static bool TryApply(IReadOnlyList<(int Offset, int Length, double Value)>? segments, int offset, int length,
        Func<LayerLearningRate, double, LayerLearningRate> apply, LayerLearningRate layerRate, ref LayerLearningRate value)
    {
        if (segments is null || length == 0) return true;
        foreach (var (start, count, setting) in segments)
        {
            long end = (long)start + count;
            if (end <= offset || start >= offset + length) continue;
            if (start > offset || end < offset + length) return false;
            value = apply(layerRate, setting);
        }

        return true;
    }

    /// <summary>
    /// A text that is equal exactly when two walks of a network's layers find the same policies at the same places.
    /// </summary>
    internal static string Describe(IReadOnlyList<ILayer<T>> layers)
    {
        var text = new System.Text.StringBuilder();
        var pending = new Stack<ILayer<T>>();
        for (int i = layers.Count - 1; i >= 0; i--) pending.Push(layers[i]);
        var seen = new HashSet<ILayer<T>>(TensorReferenceComparer<ILayer<T>>.Instance);
        string Number(double value) => value.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
        while (pending.Count > 0)
        {
            var layer = pending.Pop();
            if (!seen.Add(layer) || layer is not LayerBase<T> owner) continue;
            if (owner.DeclaresLearningRatePolicy)
            {
                text.Append(seen.Count).Append(':').Append(Number(owner.LearningRateScale));
                if (owner.MaxLearningRate is { } cap) text.Append('<').Append(Number(cap));
                foreach (var (offset, length, factor) in owner.OwnParameterLearningRateSegments ?? [])
                    text.Append(" s").Append(offset).Append('+').Append(length).Append('*').Append(Number(factor));
                foreach (var (offset, length, limit) in owner.OwnParameterMaxLearningRates ?? [])
                    text.Append(" c").Append(offset).Append('+').Append(length).Append('<').Append(Number(limit));
                text.Append(';');
            }

            var subLayers = owner.GetSubLayers();
            if (subLayers is not null)
                for (int i = subLayers.Count - 1; i >= 0; i--) pending.Push(subLayers[i]);
        }

        return text.ToString();
    }

    /// <summary>Whether a compiled plan can run <paramref name="type"/> with one rate per group.</summary>
    /// <param name="type">The optimizer.</param>
    /// <param name="hasExtras">Whether it has settings of its own beyond the shared ones (momentum among them).</param>
    /// <param name="hasCaps">Whether a group's rate is capped, so its ratio to the optimizer's rate can change.</param>
    /// <remarks>
    /// These methods multiply their whole update by the rate, so a group's step at its own rate is the scaled step the eager
    /// path takes. A velocity that already contains the rate stays proportional to it only while the ratio is constant.
    /// </remarks>
    internal static bool Supports(AiDotNet.Tensors.Engines.Compilation.OptimizerType type, bool hasExtras, bool hasCaps) => type switch
    {
        AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGD or AiDotNet.Tensors.Engines.Compilation.OptimizerType.Adam or AiDotNet.Tensors.Engines.Compilation.OptimizerType.AdamW or AiDotNet.Tensors.Engines.Compilation.OptimizerType.AMSGrad or AiDotNet.Tensors.Engines.Compilation.OptimizerType.Nadam
            or AiDotNet.Tensors.Engines.Compilation.OptimizerType.RAdam or AiDotNet.Tensors.Engines.Compilation.OptimizerType.AdaMax or AiDotNet.Tensors.Engines.Compilation.OptimizerType.Adagrad or AiDotNet.Tensors.Engines.Compilation.OptimizerType.Lion => true,
        AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGDMomentum => !hasCaps,
        AiDotNet.Tensors.Engines.Compilation.OptimizerType.RMSprop => !hasExtras || !hasCaps,
        _ => false,
    };

    /// <summary>Whether a policy text of <see cref="Describe"/> holds a cap.</summary>
    internal static bool DescribesCaps(string policy) => policy.IndexOf('<') >= 0;

    /// <summary>The groups of <paramref name="parameters"/> (group 0 is the optimizer's own rate) and each parameter's group.</summary>
    internal (LayerLearningRate[] Groups, int[] ParameterToGroup) GroupsOf(IReadOnlyList<Tensor<T>> parameters)
    {
        var groups = new List<LayerLearningRate> { LayerLearningRate.Base };
        var parameterToGroup = new int[parameters.Count];
        for (int p = 0; p < parameterToGroup.Length; p++)
        {
            var rate = _rates.TryGetValue(parameters[p], out var own) ? own : LayerLearningRate.Base;
            int group = groups.IndexOf(rate);
            if (group < 0)
            {
                group = groups.Count;
                groups.Add(rate);
            }

            parameterToGroup[p] = group;
        }

        return (groups.ToArray(), parameterToGroup);
    }

    /// <summary>One schedule per group: the optimizer's own for group 0, and that schedule at the group's rate for the others.</summary>
    internal static LrSchedule[] SchedulesOf(LayerLearningRate[] groups, LrSchedule schedule)
    {
        var schedules = new LrSchedule[groups.Length];
        for (int g = 0; g < schedules.Length; g++)
            schedules[g] = groups[g] == LayerLearningRate.Base ? schedule : new LayerLearningRateSchedule(schedule, groups[g]);
        return schedules;
    }

    /// <summary>
    /// Gives a plan whose optimizer state was just loaded this model's groups again (or none, when
    /// <paramref name="rates"/> is null): the file carries the groups of the model that saved it.
    /// </summary>
    internal static void ReapplyTo(CompiledTrainingPlan<T> plan, LayerLearningRates<T>? rates)
    {
        if (rates is null && plan.LearningRateSchedules.Count < 2) return;
        if (plan.CaptureFusedOptimizerCheckpoint() is not { } state) return;
        var schedule = plan.LearningRateSchedules[0];
        LrSchedule[] schedules = [schedule];
        state.IsGrouped = rates is not null;
        state.ParamToGroup = null;
        state.GroupOptimizerTypes = null;
        state.GroupWeightDecays = null;
        if (rates is not null)
        {
            var (groups, parameterToGroup) = rates.GroupsOf(plan.Parameters);
            schedules = SchedulesOf(groups, schedule);
            state.ParamToGroup = parameterToGroup;
        }

        state.Schedules = Enumerable.Repeat(state.Schedules[0], schedules.Length).ToArray();
        plan.RestoreFusedOptimizerCheckpoint(state, schedules);
    }

    /// <summary>A layer on the walk with the rate it inherits and the layers above it.</summary>
    private sealed class Node(ILayer<T> layer, Node? parent, LayerLearningRate rate, bool belowSegments)
    {
        internal ILayer<T> Layer { get; } = layer;
        internal LayerLearningRate Rate { get; } = rate;
        internal bool BelowSegments { get; } = belowSegments;
        private Node? Parent { get; } = parent;

        internal bool IsAncestorOf(Node node)
        {
            for (Node? n = node; n is not null; n = n.Parent)
                if (ReferenceEquals(n.Layer, Layer)) return true;
            return false;
        }
    }
}
