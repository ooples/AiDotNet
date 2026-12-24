using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Regression.MultiOutput;

/// <summary>
/// Wraps a single-output regression model into a MULTI-OUTPUT one: given an n×H target, it trains H independent
/// "head" models (one per target column, the direct-multi-horizon strategy) and predicts an n×H matrix. This is
/// the regression analogue of the multi-label classifier chain, and the substrate the shape-polymorphic facade
/// routes to when the training target has more than one column (e.g. a multi-horizon forecast vector).
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> some models (linear/forest/boosting) only predict a single number. To forecast several
/// horizons at once (1, 5, 10, 20 bars ahead), this trains one copy per horizon behind a single object, so the
/// caller trains once with an n×H target and gets an n×H prediction back — no per-horizon plumbing.
/// Deep sequence models that emit a horizon vector natively don't need this; they output n×H directly.
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.Regression)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Multi-Target Regression via Input Space Expansion", "https://doi.org/10.1007/s10994-016-5546-z", Year = 2016, Authors = "Eleftherios Spyromitros-Xioufis, Grigorios Tsoumakas, William Groves, Ioannis Vlahavas")]
public sealed class MultiOutputRegressor<T>
    : IFullModel<T, Matrix<T>, Matrix<T>>, IParameterizable<T, Matrix<T>, Matrix<T>>, IFeatureAware
{
    private readonly Func<IFullModel<T, Matrix<T>, Vector<T>>> _baseFactory;
    private readonly List<IFullModel<T, Matrix<T>, Vector<T>>> _heads = new();
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <param name="baseFactory">Creates a fresh single-output model for each output column.</param>
    public MultiOutputRegressor(Func<IFullModel<T, Matrix<T>, Vector<T>>> baseFactory)
        => _baseFactory = baseFactory ?? throw new ArgumentNullException(nameof(baseFactory));

    /// <summary>Number of output columns (horizons) the last <see cref="Train"/> produced.</summary>
    public int OutputCount => _heads.Count;

    /// <inheritdoc />
    public ILossFunction<T> DefaultLossFunction => new MeanSquaredErrorLoss<T>();

    /// <inheritdoc />
    public void Train(Matrix<T> input, Matrix<T> expectedOutput)
    {
        if (expectedOutput.Columns < 1)
        {
            throw new ArgumentException("Multi-output target must have at least one column.", nameof(expectedOutput));
        }

        if (input is null) throw new ArgumentNullException(nameof(input));
        int width = InputFeatureSelection.InputWidth(_activeFeatures, input.Columns, _inputFeatures);
        var selected = InputFeatureSelection.Cut(input, _activeFeatures, width);
        var trained = new List<IFullModel<T, Matrix<T>, Vector<T>>>();
        try
        {
            for (var j = 0; j < expectedOutput.Columns; j++)
            {
                var head = _baseFactory();
                trained.Add(head);
                head.Train(selected, AiDotNetEngine.Current.GetColumn(expectedOutput, j));
            }
        }
        catch
        {
            foreach (var head in trained) head.Dispose();
            throw;
        }
        RetireHeads();
        _heads.AddRange(trained);
        _inputFeatures = width;
    }

    /// <inheritdoc />
    public Matrix<T> Predict(Matrix<T> input)
    {
        if (_heads.Count == 0)
        {
            throw new InvalidOperationException(
                "MultiOutputRegressor has not been trained. Call Train(input, expectedOutput) before Predict().");
        }

        input = InputFeatureSelection.Cut(input, _activeFeatures, _inputFeatures);
        var result = new Matrix<T>(input.Rows, _heads.Count);
        for (var j = 0; j < _heads.Count; j++)
        {
            var col = _heads[j].Predict(input);
            if (col.Length != input.Rows)
            {
                throw new InvalidOperationException(
                    $"MultiOutputRegressor head {j} predicted {col.Length} values for {input.Rows} input rows.");
            }
            AiDotNetEngine.Current.SetColumn(result, j, col);
        }

        return result;
    }

    /// <inheritdoc />
    public ModelMetadata<T> GetModelMetadata() => new()
    {
        Name = $"MultiOutputRegressor[{_heads.Count}]",
        FeatureCount = _heads.Count > 0 ? _heads[0].GetModelMetadata().FeatureCount : 0,
        Complexity = _heads.Sum(h => h.GetModelMetadata().Complexity),
        Description = "H single-output regression heads (one per target column / horizon).",
    };

    // --- IParameterizable: parameters are the concatenation of every head's parameters, in head order. ---

    /// <inheritdoc />
    public long ParameterCount => _heads.Sum(h => AsParameterizable(h)?.ParameterCount ?? 0L);

    /// <inheritdoc />
    public bool SupportsParameterInitialization => ParameterCount > 0;

    /// <inheritdoc />
    public Vector<T> GetParameters()
    {
        var all = new List<Vector<T>>();
        foreach (var head in _heads)
        {
            var p = AsParameterizable(head)?.GetParameters();
            if (p is null)
            {
                continue;
            }

            all.Add(p);
        }

        return all.Count == 0 ? new Vector<T>(0) : Vector<T>.Concatenate(all);
    }

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        var offset = 0;
        foreach (var head in _heads)
        {
            var param = AsParameterizable(head);
            if (param is null)
            {
                continue;
            }

            var count = (int)param.ParameterCount;
            param.SetParameters(parameters.GetSubVector(offset, count));
            offset += count;
        }
    }

    private static IParameterizable<T, Matrix<T>, Vector<T>>? AsParameterizable(
        IFullModel<T, Matrix<T>, Vector<T>> head) => head as IParameterizable<T, Matrix<T>, Vector<T>>;

    /// <inheritdoc />
    public IFullModel<T, Matrix<T>, Matrix<T>> WithParameters(Vector<T> parameters)
    {
        var clone = (MultiOutputRegressor<T>)Clone();
        clone.SetParameters(parameters);
        return clone;
    }

    /// <inheritdoc />
    public Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;

    // --- IFeatureImportance: aggregate across heads. ---

    /// <inheritdoc />
    public Dictionary<string, T> GetFeatureImportance()
    {
        var engine = AiDotNetEngine.Current;
        var perHead = _heads.Select(h => h.GetFeatureImportance()).ToList();

        // Union of feature names in first-seen order (matches the previous insertion order).
        var keys = new List<string>();
        var seen = new HashSet<string>();
        foreach (var importance in perHead)
        {
            foreach (var key in importance.Keys)
            {
                if (seen.Add(key))
                {
                    keys.Add(key);
                }
            }
        }

        if (keys.Count == 0)
        {
            return new Dictionary<string, T>();
        }

        // A head that lacks a feature contributes zero, exactly like the previous running sum.
        var zero = NumOps.Zero;
        var total = engine.FillZero<T>(keys.Count);
        foreach (var importance in perHead)
        {
            var aligned = new Vector<T>(keys.Select(k => importance.TryGetValue(k, out var v) ? v : zero));
            total = engine.Add(total, aligned);
        }

        if (_heads.Count > 1)
        {
            total = engine.Divide(total, NumOps.FromDouble(_heads.Count));
        }

        // The heads number the columns they were given; name the columns of the data instead.
        var importances = keys.Zip(total, (k, v) => new KeyValuePair<string, T>(DataFeatureName(k), v))
            .ToDictionary(kv => kv.Key, kv => kv.Value);
        if (_activeFeatures is null) return importances;

        // A feature left out has no influence.
        string? prefix = keys.Select(k => k.TrimEnd(Digits)).FirstOrDefault(k => k.Length > 0);
        foreach (int feature in Enumerable.Range(0, _inputFeatures).Except(_activeFeatures))
        {
            if (prefix is not null) importances[prefix + feature.ToString(CultureInfo.InvariantCulture)] = zero;
        }

        return importances;
    }

    private static readonly char[] Digits = "0123456789".ToCharArray();

    /// <summary>
    /// The name of a feature with its number in the data, from the name a head gives it, such as <c>Feature_1</c>.
    /// </summary>
    private string DataFeatureName(string name)
    {
        string prefix = name.TrimEnd(Digits);
        return _activeFeatures is { } active
            && int.TryParse(name.Substring(prefix.Length), NumberStyles.None, CultureInfo.InvariantCulture, out int column)
            && column < active.Length
                ? prefix + active[column].ToString(CultureInfo.InvariantCulture)
                : name;
    }

    // The columns in use, in the order given, or null for all; and the number of columns of the training data, or 0 when it
    // is not known. The heads only ever see the columns in use, so any kind of head can be restricted.
    private int[]? _activeFeatures;
    private int _inputFeatures;

    /// <summary>
    /// Restricts the model to some columns of the data: training and prediction then ignore the rest.
    /// </summary>
    /// <param name="featureIndices">Column numbers, starting at 0: at least one, and none twice.</param>
    /// <remarks>
    /// A different selection discards the trained heads, so train again after changing it. Selecting every column of the
    /// training data requires the original order. Methods accept all columns or just the selected ones in this order.
    /// The selection is saved and copied with the model.
    /// </remarks>
    public void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
        int[] selection = InputFeatureSelection.Validate(featureIndices, _inputFeatures);
        if (InputFeatureSelection.IsCurrent(selection, _activeFeatures, _inputFeatures)) return;
        _activeFeatures = selection;
        RetireHeads();
    }

    /// <inheritdoc />
    public bool IsFeatureUsed(int featureIndex) => GetActiveFeatureIndices().Contains(featureIndex);

    /// <summary>
    /// Gets the columns of the data that the trained heads use; before training, the selected ones.
    /// </summary>
    public IEnumerable<int> GetActiveFeatureIndices()
    {
        if (_heads.Count == 0 && _activeFeatures is not null) return (int[])_activeFeatures.Clone();
        var used = _heads.OfType<IFeatureAware>().SelectMany(head => head.GetActiveFeatureIndices()).Distinct();
        return _activeFeatures is { } active ? used.Where(column => column < active.Length).Select(column => active[column]) : used;
    }

    // --- Serialization: length-prefixed concatenation of each head's bytes, then the selected features if there are any. ---

    private const int SelectionMarker = 0x4C455346; // "FSEL"

    /// <inheritdoc />
    public byte[] Serialize()
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms);
        w.Write(_heads.Count);
        foreach (var head in _heads)
        {
            var bytes = head.Serialize();
            w.Write(bytes.Length);
            w.Write(bytes);
        }

        if (_activeFeatures is { } active)
        {
            w.Write(SelectionMarker);
            w.Write(_inputFeatures);
            w.Write(active.Length);
            foreach (int feature in active)
            {
                w.Write(feature);
            }
        }

        w.Flush();
        return ms.ToArray();
    }

    /// <inheritdoc />
    public void Deserialize(byte[] data)
    {
        using var ms = new MemoryStream(data);
        using var r = new BinaryReader(ms);
        var loaded = new List<IFullModel<T, Matrix<T>, Vector<T>>>();
        int[]? selection = null;
        int width = 0;
        try
        {
            int count = r.ReadInt32();
            if (count < 0 || count > (ms.Length - ms.Position) / sizeof(int))
                throw new InvalidDataException("Invalid saved number of output heads.");
            for (int j = 0; j < count; j++)
            {
                int length = r.ReadInt32();
                if (length < 0 || length > ms.Length - ms.Position)
                    throw new InvalidDataException("Invalid saved output head length.");
                var head = _baseFactory();
                loaded.Add(head);
                head.Deserialize(r.ReadBytes(length));
            }

            // A legacy model without a selection ends after the heads.
            if (ms.Position < ms.Length)
            {
                if (r.ReadInt32() != SelectionMarker) throw new InvalidDataException("Invalid saved selection marker.");
                width = r.ReadInt32();
                int size = r.ReadInt32();
                if (width < 0 || size <= 0 || (width > 0 && size > width) || (long)size * sizeof(int) != ms.Length - ms.Position)
                    throw new InvalidDataException("Invalid saved selection size.");
                var active = new int[size];
                for (int k = 0; k < active.Length; k++) active[k] = r.ReadInt32();
                try
                {
                    selection = InputFeatureSelection.Validate(active, width);
                }
                catch (ArgumentException e)
                {
                    throw new InvalidDataException("Invalid saved selection of input features.", e);
                }
            }
        }
        catch (Exception e)
        {
            foreach (var head in loaded) head.Dispose();
            if (e is EndOfStreamException) throw new InvalidDataException("Truncated multi-output model.", e);
            throw;
        }
        RetireHeads();
        _heads.AddRange(loaded);
        _activeFeatures = selection;
        _inputFeatures = width;
    }

    /// <inheritdoc />
    public void SaveModel(string filePath) => File.WriteAllBytes(filePath, Serialize());

    /// <inheritdoc />
    public void LoadModel(string filePath) => Deserialize(File.ReadAllBytes(filePath));

    /// <inheritdoc />
    public void SaveState(Stream stream)
    {
        // Delegate to the (verified round-tripping) Serialize path, length-prefixed so the stream can carry more.
        var bytes = Serialize();
        var w = new BinaryWriter(stream);
        w.Write(bytes.Length);
        w.Write(bytes);
        w.Flush();
    }

    /// <inheritdoc />
    public void LoadState(Stream stream)
    {
        var r = new BinaryReader(stream);
        var len = r.ReadInt32();
        var bytes = r.ReadBytes(len);
        Deserialize(bytes);
    }

    /// <inheritdoc />
    public IFullModel<T, Matrix<T>, Matrix<T>> Clone()
    {
        var clone = new MultiOutputRegressor<T>(_baseFactory)
        {
            _activeFeatures = (int[]?)_activeFeatures?.Clone(),
            _inputFeatures = _inputFeatures
        };
        foreach (var head in _heads)
        {
            clone._heads.Add((IFullModel<T, Matrix<T>, Vector<T>>)head.Clone());
        }

        return clone;
    }

    /// <inheritdoc />
    public IFullModel<T, Matrix<T>, Matrix<T>> DeepCopy() => Clone();

    public void Dispose() => RetireHeads();

    private void RetireHeads()
    {
        foreach (var head in _heads)
        {
            head.Dispose();
        }

        _heads.Clear();
    }
}
