namespace AiDotNet.Models;

/// <summary>
/// One trial's hyperparameter values, as a model factory reads them.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> During a hyperparameter search your factory is called once per trial with one set of
/// values, such as a depth of 3 and a width of 64. Read them by the names you gave them in the search space and build
/// the model they describe.</para>
/// </remarks>
public sealed class HyperparameterValues
{
    internal const string FactoryPrefix = "factory.";

    private readonly IReadOnlyDictionary<string, object> _values;
    private readonly Action<string> _read;

    /// <param name="values">The trial's values, by their names in the search space.</param>
    /// <param name="read">Told the search space name of every value that is read.</param>
    internal HyperparameterValues(IReadOnlyDictionary<string, object> values, Action<string> read)
    {
        _values = values;
        _read = read;
    }

    /// <summary>Gets a value, converted to <typeparamref name="TValue"/>.</summary>
    /// <typeparam name="TValue">The type to read the value as: a number, a string, a boolean or an enum. An enum is
    /// also read from its name.</typeparam>
    /// <param name="name">The name in the search space. Its <c>factory.</c> prefix, if it has one, can be left out.</param>
    /// <returns>The value of this trial.</returns>
    /// <exception cref="ArgumentException">The search space has no such name, or the value does not convert without
    /// changing it, such as 0.4 to an integer.</exception>
    public TValue Get<TValue>(string name)
    {
        string key = Find(name) ?? throw new ArgumentException(
            $"The hyperparameter search space has no '{name}'. It has: " +
            $"{string.Join(", ", _values.Keys.OrderBy(k => k, StringComparer.Ordinal))}.", nameof(name));
        _read(key);
        return (TValue)Helpers.HyperparameterAssignment.ConvertValue(key, _values[key], typeof(TValue), "the factory");
    }

    /// <summary>Whether the search space has this name.</summary>
    /// <param name="name">The name in the search space. Its <c>factory.</c> prefix, if it has one, can be left out.</param>
    /// <returns><c>true</c> when <see cref="Get{TValue}"/> can read it.</returns>
    public bool Contains(string name) => Find(name) is not null;

    private string? Find(string name)
    {
        if (name is null) throw new ArgumentNullException(nameof(name));
        if (_values.ContainsKey(name)) return name;
        return _values.ContainsKey(FactoryPrefix + name) ? FactoryPrefix + name : null;
    }
}
