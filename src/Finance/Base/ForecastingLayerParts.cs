using System.Runtime.CompilerServices;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Finance.Base;

/// <summary>
/// The layers of a forecasting network split into named parts, some of which the caller can build. One place checks what
/// the caller's functions return, so every network that offers such options reports the same mistakes the same way.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// A model adds its parts in the order of its layer list, then hands the list to
/// <c>ForecastingModelBase.PublishLayerParts</c>. A replaceable part is named after the option that replaces it and has a
/// contract: the shape it reads and the shape it must return. A part that is repeated is added once per block.
/// </para>
/// <para>
/// A saved model records the options that were set and how many layers each gave. Loading compares that with the model
/// that loads and only restores weights into the layers its own functions built.
/// </para>
/// </remarks>
internal sealed class ForecastingLayerParts<T>
{
    // Which live model holds a layer a caller's function returned. Two models that hold one layer train each other.
    private static readonly ConditionalWeakTable<object, WeakReference<object>> Owners = new();

    private readonly object _model;
    private readonly string _optionsName;
    private readonly Dictionary<string, List<Part>> _byName = new(StringComparer.Ordinal);
    private readonly List<Part> _parts = new();
    private readonly HashSet<ILayer<T>> _callerLayers = new(TensorReferenceComparer<ILayer<T>>.Instance);
    private readonly List<ILayer<T>> _built = new();
    private IReadOnlyList<ILayer<T>> _layers = Array.Empty<ILayer<T>>();
    private int _count;

    private sealed class Part
    {
        public Part(string name, int first, int count, int[]? inputWidths, int[] sampleInput, int[] sampleOutput)
        {
            Name = name;
            First = first;
            Count = count;
            InputWidths = inputWidths;
            SampleInput = sampleInput;
            SampleOutput = sampleOutput;
        }

        public string Name { get; }

        public int First { get; }

        public int Count { get; }

        /// <summary>What each published layer reads; null when the caller built the part.</summary>
        public int[]? InputWidths { get; }

        public int[] SampleInput { get; }

        public int[] SampleOutput { get; }

        public bool IsCustom => InputWidths is null;
    }

    /// <summary>Starts an empty list for <paramref name="model"/>, whose options class is named in errors.</summary>
    public ForecastingLayerParts(object model, string optionsName)
    {
        _model = model;
        _optionsName = optionsName;
    }

    /// <summary>Adds layers that no option replaces, each with the width it reads.</summary>
    public void Add(string name, IEnumerable<(int InputWidth, ILayer<T> Layer)> published)
        => AddPublished(name, Array.Empty<int>(), Array.Empty<int>(), published);

    /// <summary>
    /// Adds a part that <paramref name="factory"/> replaces when it is set. Call it once per block for a repeated part.
    /// </summary>
    /// <param name="option">The option's name.</param>
    /// <param name="factory">The option's value.</param>
    /// <param name="input">The shape of one small input of the part, used to size and check the caller's layers.</param>
    /// <param name="output">The shape the part must return for that input.</param>
    /// <param name="published">The model's own layers, each with the width it reads. Not read when the part is replaced.</param>
    public void Add(
        string option, Func<IEnumerable<ILayer<T>>>? factory, int[] input, int[] output,
        IEnumerable<(int InputWidth, ILayer<T> Layer)> published)
    {
        if (factory is null)
        {
            AddPublished(option, input, output, published);
            return;
        }

        var layers = (factory() ?? throw Refused(option, "returned null; it must return the part's layers")).ToList();
        if (layers.Count == 0) throw Refused(option, "returned no layers");
        foreach (var layer in layers)
        {
            if (layer is null) throw Refused(option, "returned a null layer");
            if (!_callerLayers.Add(layer))
                throw Refused(option, "returned a layer that is already in this model; it must create new layers on every call");
        }

        Append(new Part(option, _built.Count, layers.Count, null, input, output), layers);
    }

    /// <summary>Refuses a factory for a part these options leave out, where it would silently do nothing.</summary>
    public void RefuseUnused(string option, Func<IEnumerable<ILayer<T>>>? factory, string reason)
    {
        if (factory is not null) throw Refused(option, $"is set but {reason}, so the model has no such part");
    }

    private void AddPublished(
        string name, int[] input, int[] output, IEnumerable<(int InputWidth, ILayer<T> Layer)> published)
    {
        var entries = published.ToArray();
        Append(
            new Part(name, _built.Count, entries.Length, entries.Select(entry => entry.InputWidth).ToArray(), input, output),
            entries.Select(entry => entry.Layer));
    }

    private void Append(Part part, IEnumerable<ILayer<T>> layers)
    {
        if (!_byName.TryGetValue(part.Name, out var blocks)) _byName[part.Name] = blocks = new List<Part>();
        blocks.Add(part);
        _parts.Add(part);
        _built.AddRange(layers);
    }

    private ArgumentException Refused(string option, string problem) => new($"{_optionsName}.{option} {problem}.");

    /// <summary>
    /// Puts the layers into the model's list: the ones built here, or the architecture's own list in their place.
    /// </summary>
    /// <exception cref="ArgumentException">The architecture has layers of its own and either a factory is set too or
    /// their number is wrong, or another model holds one of the caller's layers.</exception>
    public void Publish(List<ILayer<T>> modelLayers, IReadOnlyList<ILayer<T>>? architectureLayers)
    {
        _count = _built.Count;
        _layers = _built.ToArray();
        if (architectureLayers is { Count: > 0 })
        {
            var custom = _parts.FirstOrDefault(part => part.IsCustom);
            if (custom is not null)
                throw Refused(
                    custom.Name, "cannot be combined with layers in the architecture, which already replace the whole network");
            RequireCount(architectureLayers.Count);
            _layers = architectureLayers.ToArray();
        }

        foreach (var part in _parts.Where(part => part.IsCustom))
        {
            foreach (var layer in Slice(part)) Claim(part.Name, layer);
        }

        modelLayers.AddRange(_layers);

        // From here on the model's list is the only one: a second one would keep layers alive that a load replaced.
        _layers = modelLayers;
        _built.Clear();
        _callerLayers.Clear();
    }

    private void Claim(string option, ILayer<T> layer)
    {
        lock (Owners)
        {
            if (Owners.TryGetValue(layer, out var owner) && owner.TryGetTarget(out var other) && !ReferenceEquals(other, _model))
                throw Refused(option, "returned a layer that another model already holds; it must create new layers on every call");
            Owners.Remove(layer);
            Owners.Add(layer, new WeakReference<object>(_model));
        }
    }

    private void RequireCount(int count)
    {
        if (count != _count)
            throw new ArgumentException(
                $"{_model.GetType().Name} with these options needs {_count} layers but got {count}.");
    }

    /// <summary>Takes the model's current layers: a load or clone may have replaced published ones.</summary>
    public void BindTo(IReadOnlyList<ILayer<T>> modelLayers)
    {
        RequireCount(modelLayers.Count);
        _layers = modelLayers;
    }

    /// <summary>Whether the caller built this part.</summary>
    public bool IsCustom(string name) => _byName[name][0].IsCustom;

    /// <summary>Whether the caller built any part.</summary>
    public bool AnyCustom => _parts.Any(part => part.IsCustom);

    /// <summary>Whether the model has this part.</summary>
    public bool Has(string name) => _byName.ContainsKey(name);

    /// <summary>The layers of one block of a part.</summary>
    public ILayer<T>[] Layers(string name, int block = 0) => Slice(_byName[name][block]);

    private ILayer<T>[] Slice(Part part) => Enumerable.Range(part.First, part.Count).Select(i => _layers[i]).ToArray();

    /// <summary>Runs the part's layers one after the other, and checks what a caller's part returns.</summary>
    /// <exception cref="InvalidOperationException">The caller's layers returned another shape than the part must.</exception>
    public Tensor<T> Run(string name, int block, Tensor<T> input, int[] output) => Run(_byName[name][block], input, output);

    private Tensor<T> Run(Part part, Tensor<T> input, int[] output)
    {
        var x = input;
        foreach (var layer in Slice(part)) x = layer.Forward(x);
        if (part.IsCustom && !x.Shape.ToArray().SequenceEqual(output))
            throw new InvalidOperationException(
                $"The layers of {_optionsName}.{part.Name} returned [{string.Join(", ", x.Shape.ToArray())}] for an input of "
                + $"[{string.Join(", ", input.Shape.ToArray())}], but must return [{string.Join(", ", output)}].");
        return x;
    }

    /// <summary>
    /// Sizes every lazy layer. The model's own layers know their input widths; the caller's run once on zeros in inference
    /// mode, which also checks their output shape before any training.
    /// </summary>
    public void ResolveShapes(bool trainingMode)
    {
        foreach (var part in _parts)
        {
            var layers = Slice(part);
            if (part.InputWidths is { } widths)
            {
                for (int i = 0; i < layers.Length; i++)
                    (layers[i] as LayerBase<T>)?.ResolveShapesOnly(new[] { widths[i] });
                continue;
            }

            foreach (var layer in layers) layer.SetTrainingMode(false);
            try
            {
                using var noGrad = new NoGradScope<T>();
                _ = Run(part, new Tensor<T>((int[])part.SampleInput.Clone()), part.SampleOutput);
            }
            finally
            {
                foreach (var layer in layers)
                {
                    layer.ResetState();
                    layer.SetTrainingMode(trainingMode);
                }
            }
        }
    }

    /// <summary>The option whose function built the layer at this position, or null for the model's own layers.</summary>
    public string? CallerOption(int layerIndex)
        => _parts.FirstOrDefault(part => part.IsCustom && layerIndex >= part.First && layerIndex < part.First + part.Count) is { } custom
            ? $"{_optionsName}.{custom.Name}"
            : null;

    /// <summary>What a saved model records: each option that was set with its number of layers, "Name=count;...".</summary>
    public string SavedOptions => string.Join(";", Counts().Select(entry => $"{entry.Key}={entry.Value}"));

    private Dictionary<string, int> Counts() => _parts
        .Where(part => part.IsCustom)
        .GroupBy(part => part.Name, StringComparer.Ordinal)
        .ToDictionary(group => group.Key, group => group.Sum(part => part.Count), StringComparer.Ordinal);

    /// <summary>Refuses a file whose record differs from this model's options, naming the option.</summary>
    /// <exception cref="InvalidDataException">An option is missing here, set only here, or gives another number of layers.</exception>
    public void RequireSavedOptions(string saved)
    {
        var here = Counts();
        var inFile = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (string entry in saved.Split(new[] { ';' }, StringSplitOptions.RemoveEmptyEntries))
        {
            int separator = entry.LastIndexOf('=');
            if (separator < 1 || !int.TryParse(
                    entry.Substring(separator + 1), System.Globalization.NumberStyles.None,
                    System.Globalization.CultureInfo.InvariantCulture, out int count))
                throw new InvalidDataException($"The saved model's record of own layers is damaged: '{entry}'.");
            inFile[entry.Substring(0, separator)] = count;
        }

        foreach (var entry in inFile)
        {
            if (!here.TryGetValue(entry.Key, out int count))
                throw new InvalidDataException(
                    $"This model was saved with layers from {_optionsName}.{entry.Key}. Set that option to a function that "
                    + "builds the same layers on the model that loads the file; a file never creates them.");
            if (count != entry.Value)
                throw new InvalidDataException(
                    $"This model was saved with {entry.Value} layers from {_optionsName}.{entry.Key}, but the function set here "
                    + $"gives {count}. It must build the same layers.");
        }

        foreach (var entry in here)
        {
            if (!inFile.ContainsKey(entry.Key))
                throw new InvalidDataException(
                    $"This model was saved without {_optionsName}.{entry.Key}. Clear that option on the model that loads the file.");
        }
    }
}
