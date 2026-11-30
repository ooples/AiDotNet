using System.Collections.Generic;
using AiDotNet.Agentic.Models.Local;

namespace AiDotNet.ModelLoading.Pretrained;

/// <summary>
/// Exposes the per-expert tensors (<c>experts.{e}.gate_proj.weight</c>, <c>up_proj</c>, <c>down_proj</c>, or Mixtral's
/// <c>w1</c>/<c>w3</c>/<c>w2</c>) that the MoE builders read, slicing them out of the fused layout Transformers 5 saves:
/// <c>experts.gate_up_proj [E, 2·I, H]</c> (gate rows first, then up) and <c>experts.down_proj [E, H, I]</c>.
/// Checkpoints that already store per-expert tensors pass straight through.
/// </summary>
internal sealed class FusedExpertSource : INamedTensorSource
{
    private const string GateUp = "experts.gate_up_proj";
    private const string Down = "experts.down_proj";

    private readonly INamedTensorSource _inner;
    private readonly int _numExperts;
    private readonly HashSet<string> _underlying;
    private readonly HashSet<string> _names;
    private readonly Dictionary<string, (string Fused, int Part)> _slices = new(StringComparer.Ordinal);
    private string? _cachedName;
    private double[]? _cached;

    public FusedExpertSource(INamedTensorSource inner, int numExperts)
    {
        Guard.NotNull(inner);
        if (numExperts <= 0) throw new ArgumentOutOfRangeException(nameof(numExperts));
        _inner = inner;
        _numExperts = numExperts;
        _underlying = new HashSet<string>(inner.TensorNames, StringComparer.Ordinal);
        _names = new HashSet<string>(_underlying, StringComparer.Ordinal);
        foreach (var n in _underlying)
        {
            // Part 0 = gate half of gate_up, 1 = up half, 2 = down.
            if (n.EndsWith(GateUp, StringComparison.Ordinal))
            {
                string pfx = n.Substring(0, n.Length - GateUp.Length) + "experts.";
                for (int e = 0; e < numExperts; e++)
                {
                    Add(pfx + e + ".gate_proj.weight", n, 0, e);
                    Add(pfx + e + ".w1.weight", n, 0, e);
                    Add(pfx + e + ".up_proj.weight", n, 1, e);
                    Add(pfx + e + ".w3.weight", n, 1, e);
                }
            }
            else if (n.EndsWith(Down, StringComparison.Ordinal))
            {
                string pfx = n.Substring(0, n.Length - Down.Length) + "experts.";
                for (int e = 0; e < numExperts; e++)
                {
                    Add(pfx + e + ".down_proj.weight", n, 2, e);
                    Add(pfx + e + ".w2.weight", n, 2, e);
                }
            }
        }
    }

    private void Add(string split, string fused, int part, int expert)
    {
        if (_underlying.Contains(split)) return;
        _names.Add(split);
        _slices[split] = (fused, part * _numExperts + expert);
    }

    /// <summary>The wrapped source (used to detect a GGUF backing).</summary>
    internal INamedTensorSource Inner => _inner;

    /// <summary>Wraps <paramref name="weights"/> only when it stores fused expert tensors.</summary>
    internal static INamedTensorSource WrapIfFused(INamedTensorSource weights, int numExperts)
    {
        foreach (var n in weights.TensorNames)
            if (n.EndsWith(GateUp, StringComparison.Ordinal) || n.EndsWith(Down, StringComparison.Ordinal))
                return new FusedExpertSource(weights, numExperts);
        return weights;
    }

    /// <inheritdoc/>
    public IReadOnlyCollection<string> TensorNames => _names;

    /// <inheritdoc/>
    public double[] ReadAsDouble(string name)
    {
        if (!_slices.TryGetValue(name, out var slice))
            return _inner.ReadAsDouble(name);

        // Experts are read in order, so keep the last fused tensor instead of re-reading it once per expert.
        if (!string.Equals(_cachedName, slice.Fused, StringComparison.Ordinal))
        {
            _cached = _inner.ReadAsDouble(slice.Fused);
            _cachedName = slice.Fused;
        }
        var full = _cached!;
        int part = slice.Part / _numExperts, expert = slice.Part % _numExperts;
        if (full.Length % _numExperts != 0)
            throw new InvalidDataException($"Fused tensor '{slice.Fused}' has {full.Length} elements, not a multiple of {_numExperts} experts.");
        int perExpert = full.Length / _numExperts;
        int start = expert * perExpert, count = perExpert;
        if (part < 2)
        {
            if (perExpert % 2 != 0)
                throw new InvalidDataException($"Fused tensor '{slice.Fused}' cannot split {perExpert} elements per expert into gate and up halves.");
            count = perExpert / 2;
            start += part * count;
        }
        var result = new double[count];
        Array.Copy(full, start, result, 0, count);
        return result;
    }
}
