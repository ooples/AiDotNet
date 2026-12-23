using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ReinforcementLearning.Parameters;

/// <summary>
/// Exposes a linear agent's weight matrix as a parameter source, row-major.
/// </summary>
/// <remarks>
/// The four linear agents (LSPI, LSTD, LinearQLearning, LinearSARSA) keep their weights in a
/// <see cref="Matrix{T}"/>, which the parameter generator cannot discover -- it only recognises
/// tensors -- so each hand-wrote its own flattening. Registering this instead puts them on the same
/// footing as every other component.
/// </remarks>
/// <typeparam name="T">The numeric type of the weights.</typeparam>
public sealed class MatrixParameterSource<T> : IParameterSource<T>
{
    private readonly Func<Matrix<T>> _get;

    /// <summary>Wraps whatever matrix <paramref name="accessor"/> currently returns, so an agent
    /// that REPLACES its matrix rather than mutating it stays correctly described.</summary>
    public MatrixParameterSource(Func<Matrix<T>> accessor)
    {
        _get = accessor ?? throw new ArgumentNullException(nameof(accessor));
    }

    /// <inheritdoc />
    public long ParameterCount
    {
        get { var m = _get(); return (long)m.Rows * m.Columns; }
    }

    /// <inheritdoc />
    public Vector<T> GetParameters()
    {
        // Row-major flatten: one bulk copy of the matrix storage.
        return Vector<T>.FromSpan(_get().AsSpan());
    }

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        var m = _get();
        // Row-major refill of as many entries as the vector holds, as one bulk copy.
        int count = Math.Min(parameters.Length, m.Rows * m.Columns);
        parameters.AsSpan().Slice(0, count).CopyTo(m.AsWritableSpan());
    }
}

/// <summary>
/// Exposes a plain <see cref="Vector{T}"/> of learned values -- a bandit's action preferences, for
/// instance -- as a parameter source.
/// </summary>
/// <typeparam name="T">The numeric type of the values.</typeparam>
public sealed class VectorParameterSource<T> : IParameterSource<T>
{
    private readonly Func<Vector<T>> _get;

    /// <summary>Wraps whatever vector <paramref name="accessor"/> currently returns.</summary>
    public VectorParameterSource(Func<Vector<T>> accessor)
    {
        _get = accessor ?? throw new ArgumentNullException(nameof(accessor));
    }

    /// <inheritdoc />
    public long ParameterCount => _get().Length;

    /// <inheritdoc />
    public Vector<T> GetParameters()
    {
        return Vector<T>.FromSpan(_get().AsSpan());
    }

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        var v = _get();
        int count = Math.Min(v.Length, parameters.Length);
        parameters.AsSpan().Slice(0, count).CopyTo(v.AsWritableSpan());
    }
}
