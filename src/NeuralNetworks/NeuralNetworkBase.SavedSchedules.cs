using AiDotNet.DistributedTraining;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks;

public abstract partial class NeuralNetworkBase<T>
{
    /// <summary>A schedule read from a file, waiting for the optimizer it belongs to.</summary>
    private sealed class AwaitingSchedule
    {
        public AwaitingSchedule(SavedSchedule saved) => Saved = saved;

        public SavedSchedule Saved { get; }

        // Weak: a walk over the network's fields must not reach an optimizer's model through a schedule.
        private WeakReference<object>? _givenTo;

        /// <summary>The optimizer that has it now. A network can still replace that one before its first step.</summary>
        public object? GivenTo
        {
            get => _givenTo is not null && _givenTo.TryGetTarget(out object? optimizer) ? optimizer : null;
            set => _givenTo = value is null ? null : new WeakReference<object>(value);
        }
    }

    // The schedules of the loaded file by the name of the optimizer that had them. Most networks create an optimizer when it
    // first trains, so an entry stays until its optimizer steps.
    private Dictionary<string, AwaitingSchedule>? _savedSchedules;

    // The network whose file named the schedules of this one, which is a part of it.
    private WeakReference<NeuralNetworkBase<T>>? _savedSchedulesOwner;

    // Whether this thread writes or copies a network that others are part of. Its schedules cover theirs.
    [ThreadStatic]
    private static bool t_insideAnotherNetwork;

    private readonly struct OutermostNetwork : IDisposable
    {
        private readonly bool _previous;

        private OutermostNetwork(bool previous) => _previous = previous;

        public static OutermostNetwork Enter()
        {
            var scope = new OutermostNetwork(t_insideAnotherNetwork);
            t_insideAnotherNetwork = true;
            return scope;
        }

        public void Dispose() => t_insideAnotherNetwork = _previous;
    }

    /// <summary>
    /// Every optimizer this network and the networks in it hold, by a name that is the same in another instance: the class
    /// and field, with the key or index in a collection, after the names of the objects on the way.
    /// </summary>
    internal List<(string Name, NeuralNetworkBase<T> Holder, GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> Optimizer)> NamedOptimizers()
    {
        var found = new List<(string, NeuralNetworkBase<T>, GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>)>();
        CollectNamedOptimizers(string.Empty, found, NewReferenceSet());
        return found;
    }

    private void CollectNamedOptimizers(string prefix,
        List<(string, NeuralNetworkBase<T>, GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>)> found, HashSet<object> visited)
    {
        if (visited.Add(this)) CollectFrom(this, prefix);

        void CollectFrom(object holder, string path)
        {
            var plan = GetOwnedOptimizerPlan(holder.GetType());
            foreach (var field in plan.Optimizers) AddOptimizer(field.GetValue(holder), path + NameOf(field));
            foreach (var field in plan.OptimizerSequences)
                foreach (var (key, item) in NamedItems(field.GetValue(holder))) AddOptimizer(item, $"{path}{NameOf(field)}[{key}]");
            foreach (var field in plan.Holders) AddHolder(field.GetValue(holder), path + NameOf(field));
            foreach (var field in plan.Models)
                (field.GetValue(holder) as NeuralNetworkBase<T>)?.CollectNamedOptimizers($"{path}{NameOf(field)}/", found, visited);
            foreach (var field in plan.ModelSequences)
                foreach (var (key, item) in NamedItems(field.GetValue(holder)))
                    (item as NeuralNetworkBase<T>)?.CollectNamedOptimizers($"{path}{NameOf(field)}[{key}]/", found, visited);
        }

        void AddOptimizer(object? value, string name)
        {
            while (value is IShardedOptimizer<T, Tensor<T>, Tensor<T>> sharded) value = sharded.WrappedOptimizer;
            if (value is not GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> optimizer) return;
            // One optimizer can be in several fields. Each is named, because a loaded network may fill them in another order.
            found.Add((name, this, optimizer));
            AddHolder(optimizer, name);
        }

        void AddHolder(object? value, string name)
        {
            if (value is IHoldsOptimizers && visited.Add(value)) CollectFrom(value, name + "/");
        }
    }

    private static string NameOf(System.Reflection.FieldInfo field)
        => $"{field.DeclaringType?.Name.Split('`')[0]}.{field.Name}";

    private static IEnumerable<(string Key, object? Item)> NamedItems(object? collection)
    {
        if (collection is System.Collections.IDictionary map)
        {
            foreach (System.Collections.DictionaryEntry entry in map)
                yield return (Convert.ToString(entry.Key, System.Globalization.CultureInfo.InvariantCulture) ?? string.Empty, entry.Value);
            yield break;
        }

        int index = 0;
        foreach (object? item in EnumerateOwned(collection))
            yield return (index++.ToString(System.Globalization.CultureInfo.InvariantCulture), item);
    }

    /// <summary>Writes the schedule of every optimizer that has one, and those of the loaded file that no optimizer took yet.</summary>
    private void WriteSavedSchedules(BinaryWriter writer, bool include)
    {
        var schedules = new SortedDictionary<string, SavedSchedule>(StringComparer.Ordinal);
        if (include && !t_insideAnotherNetwork)
        {
            GiveSavedSchedules();
            if (_savedSchedules is { } awaiting)
                foreach (var entry in awaiting) schedules[entry.Key] = entry.Value.Saved;
            foreach (var (name, _, optimizer) in NamedOptimizers())
            {
                if (optimizer.CaptureSchedule() is { } saved) schedules[name] = saved;
                else schedules.Remove(name);
            }
        }

        writer.Write(schedules.Count);
        foreach (var entry in schedules)
        {
            writer.Write(entry.Key);
            entry.Value.Write(writer);
        }
    }

    private static Dictionary<string, AwaitingSchedule>? ReadSavedSchedules(BinaryReader reader)
    {
        int count = reader.ReadInt32();
        // Each has a name of at least one byte.
        if (count < 0 || count > reader.BaseStream.Length - reader.BaseStream.Position)
            throw new InvalidDataException($"The saved network declares {count} learning-rate schedules.");
        if (count == 0) return null;
        var schedules = new Dictionary<string, AwaitingSchedule>(StringComparer.Ordinal);
        for (int i = 0; i < count; i++)
        {
            string name = reader.ReadString();
            schedules[name] = new AwaitingSchedule(SavedSchedule.Read(reader));
        }

        return schedules;
    }

    /// <summary>
    /// Takes over the schedules of a loaded file: optimizers that exist continue with theirs now, the others when they are
    /// created.
    /// </summary>
    /// <param name="schedules">What the file has, or null for a file without schedules.</param>
    /// <param name="shared">Optimizers that another network trains with too, whose schedules stay as they are.</param>
    private void TakeOverSavedSchedules(Dictionary<string, AwaitingSchedule>? schedules, HashSet<object>? shared = null)
    {
        _savedSchedules = schedules;
        if (schedules is null) return;

        foreach (var (name, _, optimizer) in NamedOptimizers())
        {
            if (!schedules.TryGetValue(name, out var awaiting)) continue;
            if (shared is not null && shared.Contains(optimizer)) awaiting.GivenTo = optimizer;
            else optimizer.AwaitsSavedSchedule = true;
        }

        VisitOwnedOptimizers(_ => { }, network =>
        {
            if (!ReferenceEquals(network, this)) network._savedSchedulesOwner = new WeakReference<NeuralNetworkBase<T>>(this);
        }, NewReferenceSet(), NewReferenceSet());
        GiveSavedSchedules(loading: true);
    }

    /// <summary>
    /// Gives the optimizers that exist by now the schedules the loaded file has for them. Called wherever an optimizer can
    /// have been created since, before anything reads its rate.
    /// </summary>
    internal void GiveSavedSchedules() => GiveSavedSchedules(loading: false);

    private void GiveSavedSchedules(bool loading)
    {
        if (_savedSchedules is not { } schedules) return;
        foreach (var (name, holder, optimizer) in NamedOptimizers())
        {
            if (!schedules.TryGetValue(name, out var awaiting) || ReferenceEquals(awaiting.GivenTo, optimizer)) continue;
            if (schedules.Values.Any(other => ReferenceEquals(other.GivenTo, optimizer)))
            {
                awaiting.GivenTo = optimizer; // The same optimizer in another field.
                continue;
            }

            // An optimizer the caller configured after loading has the schedule the caller wants.
            if (!loading && holder.IsConfiguredByCaller(optimizer)) continue;
            if (!optimizer.AwaitsSavedSchedule)
            {
                schedules.Remove(name); // Set again, or already training.
                continue;
            }

            awaiting.GivenTo = optimizer;
            optimizer.ContinueSavedSchedule(awaiting.Saved, $"{GetType().Name.Split('`')[0]}'s {name}");
        }
    }

    /// <summary>
    /// Refuses a first step that would change weights before its optimizer can say that its schedule is missing.
    /// </summary>
    private void RefuseMissingSchedule()
    {
        if (_externalStepOptimizer is not null || BaseTrainOptimizerTakesPrecedence && !HasMissingSchedule(_baseTrainOptimizer)) return;
        foreach (var (_, _, optimizer) in NamedOptimizers())
            if (HasMissingSchedule(optimizer)) optimizer.BeginSavedSchedule();

        static bool HasMissingSchedule(object? optimizer)
            => optimizer is GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> { LearningRateScheduler: MissingSchedule };
    }

    private bool IsConfiguredByCaller(object optimizer)
        => _baseTrainOptimizerExplicitlyConfigured && ReferenceEquals(_baseTrainOptimizer, optimizer);

    /// <summary>
    /// Runs before the first step of <paramref name="optimizer"/>: it takes its saved schedule if it has not yet, and from
    /// then on goes its own way.
    /// </summary>
    internal void BeginSavedSchedule(object optimizer)
    {
        if (_savedSchedulesOwner is not null && _savedSchedulesOwner.TryGetTarget(out var owner)) Begin(owner);
        Begin(this);

        void Begin(NeuralNetworkBase<T> network)
        {
            if (network._savedSchedules is not { } schedules) return;
            network.GiveSavedSchedules();
            foreach (string name in schedules.Where(entry => ReferenceEquals(entry.Value.GivenTo, optimizer)).Select(entry => entry.Key).ToList())
                schedules.Remove(name);
            if (schedules.Count == 0) network._savedSchedules = null;
        }
    }

    /// <summary>A copy made before the first training step continues the loaded schedules as this network would.</summary>
    private void GiveCopyTheSavedSchedules(NeuralNetworkBase<T> copy)
    {
        if (ReferenceEquals(copy, this) || _savedSchedules is not { } own) return;
        var shared = NewReferenceSet();
        foreach (var (_, _, optimizer) in NamedOptimizers()) shared.Add(optimizer);
        copy.TakeOverSavedSchedules(
            own.ToDictionary(entry => entry.Key, entry => new AwaitingSchedule(entry.Value.Saved), StringComparer.Ordinal), shared);
    }
}
