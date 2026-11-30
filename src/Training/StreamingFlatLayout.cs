using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

/// <summary>
/// Keeps the flat-vector layout of a whole-model streaming solver (conjugate gradient, L-BFGS) canonical across steps.
/// Gradients arrive in callback order, which can change between steps; the solver's saved history is a flat vector, so
/// each parameter must occupy the same slice every step. The layout is packed in the model's registered parameter
/// order, and history is only reused when the packed layout (parameter identities and lengths) matches the layout the
/// history was built from.
/// </summary>
internal sealed class StreamingFlatLayout<T>
{
    private Dictionary<Tensor<T>, int>? _rank;
    private List<(Tensor<T> Param, int Length)>? _historyLayout;

    /// <summary>Records the registered parameter order; null or empty keeps arrival order.</summary>
    public void Register(IReadOnlyList<Tensor<T>>? modelParameters)
    {
        if (modelParameters is null || modelParameters.Count == 0)
        {
            _rank = null;
            return;
        }

        var rank = new Dictionary<Tensor<T>, int>(modelParameters.Count, TensorReferenceComparer<Tensor<T>>.Instance);
        for (int i = 0; i < modelParameters.Count; i++)
        {
            if (modelParameters[i] is { } p && !rank.ContainsKey(p))
                rank[p] = i;
        }
        _rank = rank;
    }

    /// <summary>
    /// Reorders <paramref name="layout"/> into registered order (parameters the registration does not name follow, in
    /// arrival order) and repacks every flat buffer to match.
    /// </summary>
    public void Canonicalize(List<(Tensor<T> Param, int Offset, int Length)> layout, int n, params double[][] flats)
    {
        if (_rank is null || layout.Count < 2) return;

        var order = new List<int>(layout.Count);
        for (int i = 0; i < layout.Count; i++) order.Add(i);
        var rank = _rank;
        int Key(int i) => rank.TryGetValue(layout[i].Param, out int r) ? r : int.MaxValue;
        // Stable: ties (unregistered parameters, repeated entries) keep arrival order.
        order.Sort((a, b) => Key(a) != Key(b) ? Key(a).CompareTo(Key(b)) : a.CompareTo(b));

        bool inOrder = true;
        for (int i = 0; i < order.Count && inOrder; i++) inOrder = order[i] == i;
        if (inOrder) return;

        var packed = new List<(Tensor<T> Param, int Offset, int Length)>(layout.Count);
        int offset = 0;
        foreach (int i in order)
        {
            packed.Add((layout[i].Param, offset, layout[i].Length));
            offset += layout[i].Length;
        }

        foreach (var flat in flats)
        {
            var copy = new double[n];
            int write = 0;
            foreach (int i in order)
            {
                var entry = layout[i];
                System.Array.Copy(flat, entry.Offset, copy, write, entry.Length);
                write += entry.Length;
            }
            System.Array.Copy(copy, flat, n);
        }

        layout.Clear();
        layout.AddRange(packed);
    }

    /// <summary>Whether history saved for an earlier step describes the same parameters at the same slices.</summary>
    public bool HistoryMatches(List<(Tensor<T> Param, int Offset, int Length)> layout)
    {
        var saved = _historyLayout;
        if (saved is null || saved.Count != layout.Count) return false;
        for (int i = 0; i < saved.Count; i++)
        {
            if (!ReferenceEquals(saved[i].Param, layout[i].Param) || saved[i].Length != layout[i].Length)
                return false;
        }
        return true;
    }

    /// <summary>Records the layout the just-produced history describes. Call only after the history is complete.</summary>
    public void CommitHistoryLayout(List<(Tensor<T> Param, int Offset, int Length)> layout)
    {
        var saved = _historyLayout ??= new List<(Tensor<T> Param, int Length)>(layout.Count);
        saved.Clear();
        foreach (var entry in layout) saved.Add((entry.Param, entry.Length));
    }

    /// <summary>Forgets the saved layout (the solver discarded its history).</summary>
    public void ClearHistoryLayout() => _historyLayout = null;
}
