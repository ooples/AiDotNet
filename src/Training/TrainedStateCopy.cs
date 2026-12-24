using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Parameters;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

/// <summary>
/// One copy of what training changes in a network: its weights, the buffers its layers registered (running statistics)
/// and the state it declares. <see cref="Restore"/> writes the values back into the same tensors.
/// </summary>
/// <remarks>
/// No layer is rebuilt, so a layer that cannot be made again from its saved form is restored like any other, tensors
/// that layers share stay shared, and an optimizer keeps pointing at the parameters it trains. The values are kept in
/// host memory, a shared tensor once, and a later <see cref="Capture"/> overwrites them. Settings and the optimizer
/// are not part of the copy.
/// </remarks>
internal sealed class TrainedStateCopy<T>
{
    private enum Pass { Capture, Check, Restore }

    private delegate void Reader(Span<T> destination);

    private delegate void Writer(T[] values);

    /// <summary>The tensors of one declared entry; the values are null for a tensor that is kept elsewhere.</summary>
    private sealed class DeclaredTensors
    {
        public DeclaredTensors(int[][] shapes, T[]?[] values)
        {
            Shapes = shapes;
            Values = values;
        }

        public int[][] Shapes { get; }
        public T[]?[] Values { get; }
        public Dictionary<int, Tensor<T>>? Aliases { get; set; }
    }

    private readonly NeuralNetworkBase<T> _network;
    private Dictionary<(object Owner, int Index), T[]> _values = new(OwnerComparer.Instance);
    private Dictionary<(object Owner, int Index), T[]> _reusable = new(OwnerComparer.Instance);
    private readonly Dictionary<ModelStateRegistry<T>.LiveState, object> _declared = new(EntryComparer.Instance);
    private readonly Dictionary<object, IReadOnlyList<(string Name, int[] Shape, T[] Values)>> _inputSized
        = new(TensorReferenceComparer<object>.Instance);
    private readonly Dictionary<object, byte[]> _undeclared = new(TensorReferenceComparer<object>.Instance);
    private bool _captured;

    // Of the pass that is running.
    private Pass _pass;
    private int _checked;
    private readonly HashSet<object> _tensors = new(TensorReferenceComparer<object>.Instance);
    private readonly Dictionary<object, long> _visited = new(TensorReferenceComparer<object>.Instance);
    private readonly List<NeuralNetworkBase<T>> _networks = new();

    public TrainedStateCopy(NeuralNetworkBase<T> network)
        => _network = network ?? throw new ArgumentNullException(nameof(network));

    /// <summary>Keeps the network's current state in place of the one kept before.</summary>
    public void Capture()
    {
        _captured = false;
        _reusable = _values;
        _values = new Dictionary<(object Owner, int Index), T[]>(OwnerComparer.Instance);
        _declared.Clear();
        _inputSized.Clear();
        _undeclared.Clear();
        Run(Pass.Capture);
        foreach (var network in _networks)
        {
            if (network.SaveUndeclaredState() is { } state) _undeclared.Add(network, state);
        }

        _reusable = new Dictionary<(object Owner, int Index), T[]>(OwnerComparer.Instance);
        _captured = true;
    }

    /// <summary>Puts the kept state back.</summary>
    /// <exception cref="InvalidOperationException">
    /// Nothing was kept, or the network has other weights than then. The network is unchanged in that case.
    /// </exception>
    public void Restore()
    {
        if (!_captured) throw new InvalidOperationException("No state of the network was kept.");
        Run(Pass.Check);
        if (_checked != _values.Count) throw Changed(_network);

        var restoring = _networks.ToArray();
        foreach (var network in restoring) network.BeginTrainedStateRestore();
        int pending = restoring.Length;
        try
        {
            Run(Pass.Restore);
            // Nested networks first, so the outer one rebuilds what it derives from finished parts.
            while (pending > 0)
            {
                // What it writes can include values the pass above put back, so only what still differs is read again.
                if (_undeclared.TryGetValue(restoring[pending - 1], out var state))
                    restoring[pending - 1].RestoreUndeclaredState(state);
                restoring[pending - 1].TrainedStateDeclarations.RefreshAfterLiveRestore();
                restoring[--pending].EndTrainedStateRestore();
            }
        }
        finally
        {
            // A failed repair must not leave any model with caches for the previous weights.
            while (pending > 0) restoring[--pending].EndTrainedStateRestore();
        }
    }

    /// <summary>Finds, before training, a part of the network whose state could not be put back afterwards.</summary>
    /// <remarks>
    /// Nothing is sized or drawn for it: a layer that has no weights yet is passed over. Weights that a layer registered
    /// are always written in place, so only layers that hand their weights over in other ways are tried.
    /// </remarks>
    /// <exception cref="InvalidOperationException">Such a part exists; the message names it and the ways out.</exception>
    public static void EnsureRestorable(NeuralNetworkBase<T> network)
    {
        if (network is null) throw new ArgumentNullException(nameof(network));
        var seen = new HashSet<object>(TensorReferenceComparer<object>.Instance);
        foreach (var layer in network.Layers.ToArray())
        {
            if (layer is not null) TryLayer(layer, seen);
        }

        try
        {
            _ = network.SaveUndeclaredState();
        }
        catch (Exception ex) when (ex is NotSupportedException or NotImplementedException)
        {
            throw NotRestorable($"the data {Name(network)} saves itself", ex);
        }

        foreach (var entry in network.TrainedStateDeclarations.LiveStates())
        {
            if (entry.Object is not null) continue;
            try
            {
                entry.Check(entry.Write());
            }
            catch (NotSupportedException ex)
            {
                throw NotRestorable($"the state '{entry.Name}' of {Name(network)}", ex);
            }
        }
    }

    /// <summary>The error for a model whose best epoch could not be put back.</summary>
    internal static InvalidOperationException NotRestorable(string part, Exception cause) => new(
        $"Training returns the model of its best validation epoch, but {part} cannot be put back: {cause.Message} "
        + "Set RestoreBestModel to false on the training options to return the model of the last epoch instead. A layer "
        + "of your own can also register its weights with RegisterTrainableParameter, or implement SetParameters.",
        cause);

    private static void TryLayer(ILayer<T> layer, HashSet<object> seen)
    {
        if (!seen.Add(layer)) return;
        var known = layer as LayerBase<T>;
        foreach (var child in known?.GetTrainedStateSubLayers() ?? layer.GetSubLayers())
        {
            if (child is not null) TryLayer(child, seen);
        }

        if (known is not null && (known.UsesBaseGetParametersMethod() || !known.IsShapeResolved)) return;
        try
        {
            var values = layer.GetParameters();
            if (values.Length == 0 || known is not null && values.Length <= known.MaterializedParameterCount()) return;
            layer.SetParameters(values);
        }
        catch (Exception ex) when (ex is NotSupportedException or NotImplementedException)
        {
            throw NotRestorable($"the weights of its layer {Name(layer)}", ex);
        }
    }

    private void Run(Pass pass)
    {
        _pass = pass;
        _checked = 0;
        _tensors.Clear();
        _visited.Clear();
        _networks.Clear();
        Network(_network);
    }

    private void Network(NeuralNetworkBase<T> network)
    {
        if (_visited.ContainsKey(network)) return;
        _visited.Add(network, 0);
        _networks.Add(network);

        foreach (var layer in network.TrainedStateLayers().ToArray()) Layer(layer);
        int index = 0;
        foreach (var tensor in network.TrainedStateTensors().ToArray()) LiveTensor(network, index++, tensor);
        foreach (var component in network.TrainedStateComponents()) Component(component);
        foreach (var entry in network.TrainedStateDeclarations.LiveStates()) Declared(entry);
    }

    /// <returns>The number of values the layer and the layers inside it hold.</returns>
    private long Layer(ILayer<T> layer)
    {
        if (_visited.TryGetValue(layer, out long known)) return known;
        _visited.Add(layer, 0);

        long count = 0;
        int index = 0;
        var concrete = layer as LayerBase<T>;
        if (concrete is not null)
        {
            foreach (var target in concrete.GetOwnTrainedState())
            {
                count += target.ScalarCount;
                Values(layer, index++, target.Storage, checked((int)target.ScalarCount), target.CopyTo,
                    values => target.CopyFrom((ReadOnlySpan<T>)values));
            }

            // Input-sized buffers are outside the flat parameter surface. Visit them
            // separately so they cannot hide legacy parameters in the length check
            // below. They are kept by name, because a later batch can replace them by
            // ones of another size.
            if (_pass == Pass.Capture) _inputSized[layer] = concrete.CopyInputSizedBuffers();
            else if (_pass == Pass.Restore && _inputSized.TryGetValue(layer, out var buffers)) concrete.RestoreInputSizedBuffers(buffers);
        }

        foreach (var child in concrete?.GetTrainedStateSubLayers() ?? layer.GetSubLayers())
        {
            if (child is not null) count += Layer(child);
        }

        // A layer that hands its weights over in its own way may hold more than it registered.
        if (concrete is null || !concrete.UsesBaseGetParametersMethod())
        {
            var values = layer.GetParameters();
            if (values.Length > count)
            {
                count = values.Length;
                FlatValues(layer, index, values, layer.SetParameters);
            }
        }

        _visited[layer] = count;
        return count;
    }

    private void Component(IParameterSource<T> component)
    {
        switch (component)
        {
            case NeuralNetworkBase<T> network:
                Network(network);
                return;
            case ILayer<T> layer:
                Layer(layer);
                return;
        }

        if (_visited.ContainsKey(component)) return;
        _visited.Add(component, 0);

        // The chunks include buffers and are the live tensors; the flat vector is a copy of the whole component.
        if (component is IParameterChunkSource<T> source)
        {
            var chunks = source.GetParameterStateChunks().ToArray();
            if (Array.TrueForAll(chunks, chunk => chunk.IsWritableInPlace))
            {
                for (int i = 0; i < chunks.Length; i++) LiveTensor(component, i, chunks[i].Tensor);
                return;
            }
        }

        FlatValues(component, 0, component.GetParameters(), component.SetParameters);
    }

    private void Declared(ModelStateRegistry<T>.LiveState entry)
    {
        object? live = entry.Object;
        if (live is Tensor<T> or List<Tensor<T>> || (_pass == Pass.Check && live is null))
        {
            DeclaredTensorsOf(entry, live switch
            {
                Tensor<T> single => new[] { single },
                List<Tensor<T>> tensors => tensors.ToArray(),
                _ => Array.Empty<Tensor<T>>()
            });
            return;
        }

        if (live is IParameterSource<T> and not IModelSerializer)
        {
            Component((IParameterSource<T>)live);
            return;
        }

        if (live is not null)
        {
            var parts = live is System.Collections.IEnumerable list && live is not IModelSerializer
                ? list.Cast<object?>().ToArray()
                : new object?[] { live };
            if (parts.Length > 0 && Array.TrueForAll(parts, part => part is null or NeuralNetworkBase<T> or ILayer<T> || IsOptimizer(part)))
            {
                foreach (object? part in parts)
                {
                    if (part is IParameterSource<T> source && !IsOptimizer(part)) Component(source);
                }

                return;
            }
        }

        // Anything else travels as its saved form, and is put back only when it changed.
        switch (_pass)
        {
            case Pass.Capture:
                _declared[entry] = entry.Write();
                break;
            case Pass.Restore when _declared.TryGetValue(entry, out object? kept):
                if (kept is byte[] saved)
                {
                    if (!entry.Write().AsSpan().SequenceEqual(saved)) entry.Restore(saved);
                }
                else if (kept is DeclaredTensors tensors)
                {
                    // Emptied since.
                    entry.Install(Rebuild(entry, tensors));
                }

                break;
        }
    }

    private void DeclaredTensorsOf(ModelStateRegistry<T>.LiveState entry, Tensor<T>[] live)
    {
        // A tensor that the layers or the parameters already brought up is kept there.
        var own = Array.ConvertAll(live, tensor => tensor is not null && _tensors.Add(tensor));
        if (_pass == Pass.Capture)
        {
            var values = new T[]?[live.Length];
            var captured = new DeclaredTensors(Array.ConvertAll(live, tensor => tensor?.Shape.ToArray() ?? Array.Empty<int>()), values);
            for (int i = 0; i < live.Length; i++)
            {
                if (!own[i])
                {
                    if (live[i] is { } alias)
                        (captured.Aliases ??= new Dictionary<int, Tensor<T>>()).Add(i, alias);
                    continue;
                }
                var slot = Slot(live[i]);
                var copy = new T[slot.ScalarCount];
                slot.CopyTo(copy);
                values[i] = copy;
            }

            _declared[entry] = captured;
            return;
        }

        if (!_declared.TryGetValue(entry, out object? kept)) return;
        if (_pass == Pass.Check)
        {
            // Check both new and broken ties before writing any part of the network.
            if (kept is not DeclaredTensors expected) return;
            for (int i = 0; i < live.Length; i++)
            {
                if (live[i] is not null && !own[i] && expected.Aliases?.ContainsKey(i) != true)
                    throw new InvalidOperationException(
                        $"The best epoch cannot be put back: '{entry.Name}' now shares tensor {i}.");
            }
            if (expected.Aliases is { } aliases)
            {
                foreach (var alias in aliases)
                {
                    if (alias.Key >= live.Length || own[alias.Key] || !ReferenceEquals(live[alias.Key], alias.Value)
                        || !live[alias.Key].Shape.ToArray().SequenceEqual(expected.Shapes[alias.Key]))
                        throw new InvalidOperationException(
                            $"The best epoch cannot be put back: '{entry.Name}' no longer shares tensor {alias.Key}.");
                }
            }
            return;
        }

        if (kept is byte[] saved)
        {
            // There was no tensor then.
            entry.Restore(saved);
            return;
        }

        if (kept is not DeclaredTensors tensors) return;
        bool same = tensors.Values.Length == live.Length;
        for (int i = 0; same && i < live.Length; i++)
        {
            same = tensors.Values[i] is not { } values
                || live[i] is not null && Slot(live[i]).ScalarCount == values.Length
                    && live[i].Shape.ToArray().SequenceEqual(tensors.Shapes[i]);
        }

        if (!same)
        {
            entry.Install(Rebuild(entry, tensors, live));
            return;
        }

        for (int i = 0; i < live.Length; i++)
        {
            if (tensors.Values[i] is { } values) Write(live[i], values);
        }
    }

    private static Tensor<T>[] Rebuild(ModelStateRegistry<T>.LiveState entry, DeclaredTensors kept, Tensor<T>[]? live = null)
    {
        var tensors = new Tensor<T>[kept.Values.Length];
        for (int i = 0; i < tensors.Length; i++)
        {
            if (kept.Aliases is { } aliases && aliases.TryGetValue(i, out var alias))
            {
                tensors[i] = alias;
                continue;
            }
            var values = kept.Values[i] ?? throw new InvalidOperationException(
                $"The best epoch cannot be put back: the state '{entry.Name}' no longer holds the tensors it had then.");
            // A size change in one slot must not detach a matching owner from its aliases.
            if (live is not null && i < live.Length && live[i] is { } owner
                && Slot(owner).ScalarCount == values.Length && owner.Shape.ToArray().SequenceEqual(kept.Shapes[i]))
            {
                Write(owner, values);
                tensors[i] = owner;
            }
            else
            {
                tensors[i] = new Tensor<T>((T[])values.Clone(), kept.Shapes[i]);
            }
        }

        return tensors;
    }

    private void LiveTensor(object owner, int index, Tensor<T> tensor)
    {
        var slot = Slot(tensor);
        Values(owner, index, tensor, slot.ScalarCount, slot.CopyTo, values => Write(tensor, values));
    }

    private void FlatValues(object owner, int index, Vector<T> current, Action<Vector<T>> write)
        => Values(owner, index, null, current.Length, destination => current.AsSpan().CopyTo(destination),
            values => write(new Vector<T>((T[])values.Clone())));

    private void Values(object owner, int index, object? storage, int count, Reader read, Writer write)
    {
        if (count == 0 || storage is not null && !_tensors.Add(storage)) return;
        var key = (owner, index);
        if (_pass == Pass.Capture)
        {
            if (!_reusable.TryGetValue(key, out var values) || values.Length != count) values = new T[count];
            read(values);
            _values.Add(key, values);
            return;
        }

        if (!_values.TryGetValue(key, out var kept) || kept.Length != count) throw Changed(owner);
        if (_pass == Pass.Check) _checked++;
        else write(kept);
    }

    private static LayerBase<T>.TrainableParameterValueSlot Slot(Tensor<T> tensor) => new(tensor, null);

    private static void Write(Tensor<T> tensor, T[] values)
    {
        Slot(tensor).CopyFrom((ReadOnlySpan<T>)values);
        AiDotNetEngine.Current.InvalidatePersistentTensor(tensor);
    }

    private static InvalidOperationException Changed(object owner) => new(
        $"The best epoch cannot be put back: {Name(owner)} has other weights than it had then, because layers were added, "
        + "removed or resized during training. Set RestoreBestModel to false on the training options to keep the last epoch.");

    private static bool IsOptimizer(object? part) => part is not null && Array.Exists(part.GetType().GetInterfaces(),
        type => type.IsGenericType && type.GetGenericTypeDefinition() == typeof(IOptimizer<,,>));

    private static string Name(object value) => value.GetType().Name.Split('`')[0];

    private sealed class OwnerComparer : IEqualityComparer<(object Owner, int Index)>
    {
        public static readonly OwnerComparer Instance = new();

        public bool Equals((object Owner, int Index) x, (object Owner, int Index) y)
            => ReferenceEquals(x.Owner, y.Owner) && x.Index == y.Index;

        public int GetHashCode((object Owner, int Index) key)
            => unchecked(System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(key.Owner) * 397 ^ key.Index);
    }

    private sealed class EntryComparer : IEqualityComparer<ModelStateRegistry<T>.LiveState>
    {
        public static readonly EntryComparer Instance = new();

        public bool Equals(ModelStateRegistry<T>.LiveState? x, ModelStateRegistry<T>.LiveState? y)
            => ReferenceEquals(x?.Identity, y?.Identity);

        public int GetHashCode(ModelStateRegistry<T>.LiveState entry)
            => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(entry.Identity);
    }
}
