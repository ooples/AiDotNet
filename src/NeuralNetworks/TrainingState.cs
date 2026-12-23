using System.Collections;
using System.Reflection;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// What a network that is being trained holds besides its weights: the positions of the random streams it draws from, such
/// as dropout's, and the optimizers it steps itself. A saved network leaves them out, because they do not change its
/// predictions; training that is to go on exactly where it stopped needs them.
/// </summary>
internal static class TrainingState<T>
{
    /// <summary>Writes the state of <paramref name="model"/>. A model that is no network keeps its own.</summary>
    /// <param name="optimizer">The optimizer that trains the model, which the caller saves.</param>
    /// <exception cref="NotSupportedException">The state cannot be saved; the message says why.</exception>
    public static void Save(BinaryWriter writer, object model, object optimizer)
    {
        var parts = new Parts(model);
        writer.Write(parts.Owners.Count);
        foreach (object owner in parts.Owners)
        {
            writer.Write(NameOf(owner));
            if (owner is NeuralNetworkBase<T> network)
            {
                if (network.HoldsStreamingOptimizerState)
                {
                    throw new NotSupportedException("its optimizer state is streamed from disk while it trains");
                }

                network.SaveRandomStreams(writer);
            }
            else if (owner is LayerBase<T> layer)
            {
                layer.SaveRandomStreams(writer);
            }
        }

        var stepped = parts.Optimizers.Where(own => !ReferenceEquals(own.Value, optimizer) && own.Value.HasStepped).ToList();
        writer.Write(stepped.Count);
        foreach (var own in stepped)
        {
            writer.Write(own.Key);
            own.Value.SaveRun(writer, (_, _) => throw new NotSupportedException($"its optimizer {own.Key} is in the middle of a run"));
        }
    }

    /// <summary>Puts the state back into a network of the same structure.</summary>
    /// <exception cref="InvalidDataException">The network has other layers or optimizers than the saved one.</exception>
    public static void Load(BinaryReader reader, object model)
    {
        var parts = new Parts(model);
        int count = reader.ReadInt32();
        if (count != parts.Owners.Count)
        {
            throw new InvalidDataException(
                $"The training state of {count} layers and networks was saved, and {model.GetType().Name} has {parts.Owners.Count}.");
        }

        foreach (object owner in parts.Owners)
        {
            string name = reader.ReadString();
            if (name != NameOf(owner))
            {
                throw new InvalidDataException($"The training state of a {name} was saved where {NameOf(owner)} is now.");
            }

            if (owner is NeuralNetworkBase<T> network) network.LoadRandomStreams(reader);
            else if (owner is LayerBase<T> layer) layer.LoadRandomStreams(reader);
        }

        for (int stepped = reader.ReadInt32(); stepped > 0; stepped--)
        {
            string name = reader.ReadString();
            if (!parts.Optimizers.TryGetValue(name, out var optimizer))
            {
                throw new InvalidDataException($"{model.GetType().Name} had an optimizer {name}, which it does not have now.");
            }

            optimizer.LoadRun(
                reader, (_, _) => throw new InvalidDataException($"The optimizer {name} was saved in the middle of a run."),
                new Models.Inputs.OptimizationInputData<T, Tensor<T>, Tensor<T>>());
        }
    }

    private static string NameOf(object owner) => owner.GetType().ToString();

    /// <summary>
    /// The network, its layers with their sublayers, and the networks and optimizers it holds in its fields (a generator
    /// and a discriminator, for example), each once and always in the same order.
    /// </summary>
    private sealed class Parts
    {
        private readonly HashSet<object> _seen = new(AiDotNet.Helpers.TensorReferenceComparer<object>.Instance);

        public Parts(object model)
        {
            if (model is NeuralNetworkBase<T> network) Visit(network);
        }

        public List<object> Owners { get; } = new();

        public Dictionary<string, OptimizerBase<T, Tensor<T>, Tensor<T>>> Optimizers { get; } = new(StringComparer.Ordinal);

        private void Visit(NeuralNetworkBase<T> network)
        {
            if (!_seen.Add(network)) return;
            string place = Owners.Count.ToString(System.Globalization.CultureInfo.InvariantCulture);
            Owners.Add(network);
            foreach (var layer in network.Layers) Visit(layer);
            foreach (var layer in network.ExtraLayers) Visit(layer);
            for (Type? type = network.GetType(); type is not null && type != typeof(object); type = type.BaseType)
            {
                foreach (var field in type.GetFields(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public
                    | BindingFlags.DeclaredOnly).OrderBy(field => field.Name, StringComparer.Ordinal))
                {
                    if (!MayHoldParts(field.FieldType)) continue;
                    string name = $"{place}/{type.Name}.{field.Name}";
                    object? value = field.GetValue(network);
                    if (value is IDictionary map) value = map.Values;
                    if (value is not IEnumerable parts || value is NeuralNetworkBase<T>)
                    {
                        Visit(value, name);
                        continue;
                    }

                    int index = 0;
                    foreach (object? part in parts) Visit(part, $"{name}[{index++}]");
                }
            }
        }

        private void Visit(object? part, string name)
        {
            if (part is NeuralNetworkBase<T> network) Visit(network);
            else if (part is OptimizerBase<T, Tensor<T>, Tensor<T>> optimizer && _seen.Add(optimizer)) Optimizers.Add(name, optimizer);
        }

        private void Visit(ILayer<T>? layer)
        {
            if (layer is null || !_seen.Add(layer)) return;
            if (layer is LayerBase<T>) Owners.Add(layer);
            foreach (var part in layer.GetSubLayers()) Visit(part);
        }

        // A field declared as an interface or a base class may hold a network; numbers and tensors never do.
        private static bool MayHoldParts(Type type)
        {
            if (type.IsArray) return type.GetElementType() is { } element && MayHoldParts(element);
            if (type.IsGenericType && typeof(IEnumerable).IsAssignableFrom(type))
            {
                return type.GetGenericArguments().Any(MayHoldParts);
            }

            return IsOrMayBe(type, typeof(NeuralNetworkBase<T>))
                || IsOrMayBe(type, typeof(GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>));
        }

        private static bool IsOrMayBe(Type type, Type part)
            => part.IsAssignableFrom(type) || (type.IsInterface && type.IsAssignableFrom(part));
    }
}
