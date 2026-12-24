using System.Collections;
using System.Collections.Concurrent;
using System.Reflection;
using System.Runtime.CompilerServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

/// <summary>
/// Finds the tensors a traced training step reads that are neither its declared input and target, nor a trained
/// parameter, nor a per-step draw the plan refills, and keeps a compiled plan from training on their old values.
/// </summary>
/// <remarks>
/// <para>
/// A compiled plan holds every tensor it did not compute itself by reference. A decoder target, an adjacency matrix or a
/// noise tensor the model prepares per step therefore stays the one of the traced step for the whole run, without any
/// error. Each such tensor is one of two kinds:
/// </para>
/// <para>
/// <b>Held</b>: a field of the model or of one of its layers held it before the forward ran. The plan reads it live, so
/// only a new tensor in that field can go unnoticed. Every step compares the field's reference and, when it changed,
/// lends the new tensor's data to the plan for that step (<see cref="TryLoad"/>, <see cref="Restore"/>). Nothing is
/// compiled again and an unchanged field costs one reference comparison.
/// </para>
/// <para>
/// <b>Built by the forward</b>: no field held it, so only running the forward again can tell what the next step's value
/// is (<see cref="BuiltByForward"/>). Such a step trains through the closure guard, which does that and copies the new
/// data in.
/// </para>
/// <para>
/// A plain number, flag or enum is a constant of the plan. The record therefore also holds the value of every setting
/// (<see cref="ModelSetting"/>) the model had when it was traced; a step that finds another value is traced again.
/// </para>
/// </remarks>
internal sealed class StepTensorTrace<T>
{
    private static readonly ConditionalWeakTable<object, StepTensorTrace<T>> ByPlan = new();

    private readonly List<HeldTensor> _held = new();
    private List<ModelSetting> _settings = new();

    private StepTensorTrace()
    {
    }

    /// <summary>The first traced operation whose value the forward or loss read on the host, or null. A plan cannot
    /// replay what the host computed from it.</summary>
    internal string? HostRead { get; private set; }

    /// <summary>Tensors the forward or the loss built itself from something other than traced operations.</summary>
    internal int BuiltByForward { get; private set; }

    /// <summary>Tensors read from fields of the model or its layers.</summary>
    internal int HeldCount => _held.Count;

    /// <summary>What the trace computed, scalar operands included; null outside a trace.</summary>
    internal ObjectiveSignature? Signature { get; private set; }

    /// <summary>The settings that no longer have the value the plan was traced with, or null when all still do.</summary>
    internal List<ModelSetting>? ChangedSettings()
    {
        List<ModelSetting>? changed = null;
        foreach (var setting in _settings)
            if (setting.Changed) (changed ??= new List<ModelSetting>()).Add(setting);
        return changed;
    }

    /// <summary>Stops comparing settings that turned out not to change what the step computes.</summary>
    internal void Forget(IReadOnlyCollection<ModelSetting> settings)
        => _settings.RemoveAll(setting => settings.Any(setting.IsSameSetting));

    /// <summary>The record attached to a plan, or null.</summary>
    internal static StepTensorTrace<T>? For(object plan) => ByPlan.TryGetValue(plan, out var trace) ? trace : null;

    /// <summary>Keeps this record with the plan its trace produced.</summary>
    internal void AttachTo(object plan)
    {
        ByPlan.Remove(plan);
        if (_held.Count > 0 || _settings.Count > 0) ByPlan.Add(plan, this);
    }

    /// <summary>
    /// Classifies what the current training trace read. Call it at the end of the traced step, before compilation.
    /// </summary>
    /// <param name="before">The model's tensor fields before the forward ran (<see cref="TensorHolders.Collect"/>).</param>
    /// <param name="after">Collects the same fields now, for a layer that allocated its per-step sample in the forward.</param>
    /// <param name="parameters">The trained parameters.</param>
    /// <param name="input">The plan's input tensor.</param>
    /// <param name="target">The plan's target tensor.</param>
    /// <param name="loss">The traced loss.</param>
    /// <param name="settings">The model's settings, collected before the forward ran.</param>
    internal static StepTensorTrace<T> Read(
        IReadOnlyList<TensorHolder> before, Func<IReadOnlyList<TensorHolder>> after, Tensor<T>[] parameters, Tensor<T> input, Tensor<T> target, Tensor<T> loss,
        IEnumerable<ModelSetting> settings)
    {
        // A value the forward itself wrote is state it reports, not a setting it was given.
        var result = new StepTensorTrace<T> { _settings = settings.Where(setting => !setting.Changed).ToList() };
        if (GraphMode.Current is not { } scope) return result;
        result.HostRead = scope.HostReadOp;

        var known = new HashSet<object>(TensorReferenceComparer<object>.Instance);
        void Know(object? tensor)
        {
            if (tensor is ISignatureTensor signature) known.Add(signature.SignatureStorageIdentity);
        }
        foreach (var parameter in parameters) Know(parameter);
        Know(input);
        Know(target);
        foreach (var refilled in CompiledStepRandom<T>.RecordedTensors()) Know(refilled);
        if (before.Any(holder => holder.RefilledByLayer))
            foreach (var holder in after().Where(holder => holder.RefilledByLayer)) Know(holder.Tensor);

        var holdersByStorage = new Dictionary<object, List<TensorHolder>>(TensorReferenceComparer<object>.Instance);
        foreach (var holder in before)
        {
            if (holder.RefilledByLayer)
            {
                Know(holder.Tensor);
                continue;
            }
            var storage = ((ISignatureTensor)holder.Tensor).SignatureStorageIdentity;
            if (!holdersByStorage.TryGetValue(storage, out var list)) holdersByStorage[storage] = list = new List<TensorHolder>();
            list.Add(holder);
        }

        var seen = new HashSet<object>(TensorReferenceComparer<object>.Instance);
        // Declared outside the loop: a variable declared in its header ends with it.
        ObjectiveSignature traceSignature;
        foreach (var read in ExternalReads(scope, parameters, loss, out traceSignature))
        {
            if (read is not ISignatureTensor tensor || tensor.SignatureShape.Any(d => d == 0)) continue;
            var storage = tensor.SignatureStorageIdentity;
            if (known.Contains(storage) || !seen.Add(storage)) continue;
            if (holdersByStorage.TryGetValue(storage, out var holders))
                result._held.Add(new HeldTensor(holders));
            else
                result.BuiltByForward++;
        }
        result.Signature = traceSignature;
        return result;
    }

    // Everything the traced operations read that no traced operation produced. The signature's leaves include tensors an
    // operation's delegate captured (an index tensor, say); when an operation has a capture that cannot be compared, the
    // walk stops there, so the operations' declared inputs and saved state are added for all of them.
    private static IEnumerable<object> ExternalReads(
        LazyTensorScope scope, Tensor<T>[] parameters, Tensor<T> loss, out ObjectiveSignature signature)
    {
        var produced = new HashSet<object>(TensorReferenceComparer<object>.Instance);
        var reads = new List<object>();
        foreach (var node in scope.Nodes)
        {
            if (node is not ISignableLazyNode signable) continue;
            for (int i = 0; i < signable.SignatureInputCount; i++)
                if (signable.GetSignatureInput(i) is { } operand && !produced.Contains(operand)) reads.Add(operand);
            if (signable.SavedStateObjects is { } saved)
                foreach (var state in saved)
                    if (state is ISignatureTensor && !produced.Contains(state)) reads.Add(state);
            produced.Add(signable.OutputTensor);
            if (signable.AuxiliaryOutput is { } auxiliary) produced.Add(auxiliary);
        }
        signature = ObjectiveSignature.Build(scope.Nodes, parameters, out var leaves, loss);
        reads.AddRange(leaves);
        return reads.Where(read => !produced.Contains(read));
    }

    /// <summary>
    /// Gives the plan this step's data for every held tensor whose field now holds another tensor. The replaced contents
    /// come back with <see cref="Restore"/>: the plan's tensor may still belong to the caller.
    /// </summary>
    /// <returns>False, with nothing changed, when the plan cannot take the data (another shape, an empty field); the
    /// step then needs a plan traced from it.</returns>
    internal bool TryLoad()
    {
        List<(HeldTensor Held, ISignatureTensor Source)>? changed = null;
        foreach (var held in _held)
        {
            if (!held.TryCurrent(out var current)) return false;
            if (current is null) continue;
            (changed ??= new List<(HeldTensor, ISignatureTensor)>()).Add((held, current));
        }
        if (changed is null) return true;

        // A tensor the plan reads in one place and this step supplies in another would be overwritten before it is copied.
        foreach (var (_, source) in changed)
            if (_held.Any(held => ReferenceEquals(held.Target.SignatureStorageIdentity, source.SignatureStorageIdentity)))
                return false;

        foreach (var (held, source) in changed) held.Load(source);
        return true;
    }

    /// <summary>Gives every tensor <see cref="TryLoad"/> overwrote its own contents back.</summary>
    internal void Restore()
    {
        foreach (var held in _held) held.Restore();
    }

    private sealed class HeldTensor
    {
        private readonly IReadOnlyList<TensorHolder> _holders;
        private ISignatureTensor? _saved;
        private bool _loaded;

        internal HeldTensor(IReadOnlyList<TensorHolder> holders)
        {
            _holders = holders;
            Target = (ISignatureTensor)holders[0].Tensor;
        }

        internal ISignatureTensor Target { get; }

        // True with null: unchanged. False: the fields disagree, or the new tensor does not fit.
        internal bool TryCurrent(out ISignatureTensor? current)
        {
            current = null;
            bool anyUnchanged = false;
            foreach (var holder in _holders)
            {
                var now = holder.Read();
                if (ReferenceEquals(now, holder.Tensor))
                {
                    anyUnchanged = true;
                    continue;
                }
                if (now is not ISignatureTensor tensor || tensor.ElementType != Target.ElementType
                    || !tensor.SignatureShape.SequenceEqual(Target.SignatureShape)
                    || !tensor.SignatureIsContiguous || !Target.SignatureIsContiguous
                    || (current is not null && !ReferenceEquals(current, tensor)))
                    return false;
                current = tensor;
            }
            return current is null || !anyUnchanged;
        }

        internal void Load(ISignatureTensor source)
        {
            _saved ??= (ISignatureTensor)(Activator.CreateInstance(Target.GetType(), new object[] { (int[])Target.SignatureShape.Clone() })
                ?? throw new InvalidOperationException($"A {Target.GetType().Name} the plan reads cannot be saved."));
            _saved.CopyLeafFrom(Target);
            _loaded = true;
            Target.CopyLeafFrom(source);
        }

        internal void Restore()
        {
            if (!_loaded || _saved is null) return;
            _loaded = false;
            Target.CopyLeafFrom(_saved);
        }
    }
}

/// <summary>One place in a model that holds a tensor, and the tensor it held when it was collected.</summary>
internal sealed class TensorHolder
{
    internal TensorHolder(object tensor, Func<object?> read, bool refilledByLayer)
    {
        Tensor = tensor;
        Read = read;
        RefilledByLayer = refilledByLayer;
    }

    internal object Tensor { get; }

    internal Func<object?> Read { get; }

    /// <summary>The owning layer refills the tensor in place before each replay.</summary>
    internal bool RefilledByLayer { get; }
}

/// <summary>Lists the tensors held in the fields of a model and everything it owns.</summary>
internal static class TensorHolders
{
    private static readonly ConcurrentDictionary<Type, FieldInfo[]> FieldsOf = new();

    /// <summary>Every tensor reachable from <paramref name="owner"/> through fields, arrays, lists and dictionaries.</summary>
    /// <param name="owner">The model.</param>
    /// <param name="also">Further objects the step reads, such as its layers.</param>
    /// <param name="settings">Receives the settings of every object visited, when given.</param>
    internal static IReadOnlyList<TensorHolder> Collect(object? owner, IEnumerable<object> also, List<ModelSetting>? settings = null)
    {
        var found = new List<TensorHolder>();
        var visited = new HashSet<object>(TensorReferenceComparer<object>.Instance);
        var pending = new Stack<object>();
        if (owner is not null) pending.Push(owner);
        foreach (var root in also) pending.Push(root);
        while (pending.Count > 0)
        {
            var current = pending.Pop();
            if (!visited.Add(current)) continue;
            bool refilled = IsRefilledLayer(current.GetType());
            switch (current)
            {
                case IDictionary dictionary:
                    foreach (var key in dictionary.Keys.Cast<object>().ToArray())
                    {
                        Visit(key, () => key, refilled);
                        Visit(dictionary[key], () => dictionary.Contains(key) ? dictionary[key] : null, refilled);
                    }
                    break;
                case IList list:
                    for (int i = 0; i < list.Count; i++)
                    {
                        int index = i;
                        Visit(list[i], () => index < list.Count ? list[index] : null, refilled);
                    }
                    break;
                case IEnumerable items when IsFramework(current.GetType()):
                    foreach (var item in items.Cast<object?>().ToArray()) Visit(item, () => item, refilled);
                    break;
                default:
                    settings?.AddRange(ModelSetting.Of(current));
                    foreach (var field in FieldsOf.GetOrAdd(current.GetType(), ReferenceFields))
                        Visit(field.GetValue(current), () => field.GetValue(current), refilled);
                    break;
            }
        }
        return found;

        void Visit(object? value, Func<object?> read, bool refilled)
        {
            if (value is null) return;
            if (value is ISignatureTensor) found.Add(new TensorHolder(value, read, refilled));
            else if (CanHoldTensors(value.GetType())) pending.Push(value);
        }
    }

    private static bool IsRefilledLayer(Type type)
    {
        for (Type? t = type; t is not null; t = t.BaseType)
            if (t.IsGenericType && t.GetGenericTypeDefinition() == typeof(UncertaintyQuantification.Layers.BayesianDenseLayer<>))
                return true;
        return false;
    }

    private static FieldInfo[] ReferenceFields(Type type)
    {
        var fields = new List<FieldInfo>();
        for (Type? t = type; t is not null && !IsFramework(t); t = t.BaseType)
            fields.AddRange(t.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly)
                .Where(f => !f.FieldType.IsValueType && !f.FieldType.IsPointer && f.FieldType != typeof(string)
                    && !typeof(Delegate).IsAssignableFrom(f.FieldType)));
        return fields.ToArray();
    }

    private static bool CanHoldTensors(Type type)
    {
        if (type.IsValueType || type == typeof(string) || typeof(Delegate).IsAssignableFrom(type)
            || typeof(MemberInfo).IsAssignableFrom(type))
            return false;
        if (type.IsArray) return type.GetElementType() is { IsValueType: false } element && element != typeof(string);
        if (IsFramework(type))
            return typeof(IEnumerable).IsAssignableFrom(type) && (!type.IsGenericType
                || type.GetGenericArguments().Any(argument => !argument.IsValueType && argument != typeof(string)));
        // The tensor library's own types hold plans and buffers, the training types hold plans and optimizer state.
        return type.Assembly != typeof(GraphMode).Assembly
            && type.Namespace?.StartsWith("AiDotNet.Training", StringComparison.Ordinal) != true
            && type.Namespace?.StartsWith("AiDotNet.Optimizers", StringComparison.Ordinal) != true;
    }

    private static bool IsFramework(Type type)
        => type.Namespace is { } name && (name == "System" || name.StartsWith("System.", StringComparison.Ordinal)
            || name.StartsWith("Microsoft.", StringComparison.Ordinal));
}
