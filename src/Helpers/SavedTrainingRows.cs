namespace AiDotNet.Helpers;

/// <summary>
/// Whether models that are serialized now also write the state from which training rows can be read.
/// </summary>
/// <remarks>
/// A model leaves that state out of its bytes by default. Two callers want all of it, whatever the model's own options
/// say: a copy in memory, which passes nothing on, and a result saved with
/// <see cref="AiDotNet.Models.Options.ModelSaveOptions.IncludeTrainingData"/>.
/// </remarks>
internal static class SavedTrainingRows
{
    [ThreadStatic]
    private static bool s_included;

    /// <summary>Whether the rows are written by every model serialized on this thread.</summary>
    internal static bool Included => s_included;

    /// <summary>Writes the rows until the returned scope is disposed; <c>false</c> leaves the choice as it is.</summary>
    internal static Scope Include(bool include = true)
    {
        var scope = new Scope(s_included);
        s_included |= include;
        return scope;
    }

    /// <summary>Restores the choice that was in effect before.</summary>
    internal readonly struct Scope : IDisposable
    {
        private readonly bool _outer;

        internal Scope(bool outer) => _outer = outer;

        /// <inheritdoc/>
        public void Dispose() => s_included = _outer;
    }
}
