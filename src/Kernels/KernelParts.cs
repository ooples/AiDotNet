using AiDotNet.Interfaces;

namespace AiDotNet.Kernels;

/// <summary>
/// The parameters of the kernels that another kernel is made of. A kernel that occurs more than once has its parameters once.
/// </summary>
internal sealed class KernelParts<T>
{
    private readonly IKernelFunction<T>[] _kernels;
    private readonly int[] _starts;
    private readonly int[] _counts;
    private readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    internal KernelParts(params IKernelFunction<T>[] kernels)
    {
        _kernels = kernels;
        _starts = new int[kernels.Length];
        _counts = new int[kernels.Length];
        for (int i = 0; i < kernels.Length; i++)
        {
            int first = FirstOf(i);
            _starts[i] = first < i ? _starts[first] : Count;
            _counts[i] = first < i ? _counts[first] : (kernels[i] as ITrainableKernel<T>)?.Parameters.Count ?? 0;
            if (first == i) Count += _counts[i];
        }
    }

    /// <summary>The number of parameters of all parts.</summary>
    internal int Count { get; }

    private int FirstOf(int kernel) => Array.FindIndex(_kernels, other => ReferenceEquals(other, _kernels[kernel]));

    /// <summary>The parameters of all parts; with several parts their names begin with the part.</summary>
    internal IEnumerable<KernelParameter> Parameters()
        => Enumerable.Range(0, _kernels.Length).Where(i => FirstOf(i) == i && _kernels[i] is ITrainableKernel<T>).SelectMany(i =>
            ((ITrainableKernel<T>)_kernels[i]).Parameters.Select(p => _kernels.Length == 1
                ? p
                : new KernelParameter($"Kernel{i + 1}.{p.Name}", p.Value, p.LowerBound, p.UpperBound, p.IsTrainable)));

    /// <summary>The parts with the values from place <paramref name="offset"/> on.</summary>
    internal IKernelFunction<T>[] With(IReadOnlyList<double> values, int offset)
    {
        var result = new IKernelFunction<T>[_kernels.Length];
        for (int i = 0; i < result.Length; i++)
        {
            int first = FirstOf(i);
            result[i] = first < i ? result[first]
                : _kernels[i] is ITrainableKernel<T> kernel
                    ? kernel.WithParameters(Enumerable.Range(offset + _starts[i], _counts[i]).Select(k => values[k]).ToArray())
                    : _kernels[i];
        }

        return result;
    }

    /// <summary>Adds the derivatives of one part to the places from <paramref name="offset"/> on.</summary>
    internal void AddGradients(int part, Vector<T> x1, Vector<T> x2, double weight, double[] gradients, int offset)
    {
        if (_counts[part] == 0 || _kernels[part] is not ITrainableKernel<T> kernel) return;
        if (_counts[part] == gradients.Length)
        {
            kernel.AddGradients(x1, x2, _numOps.FromDouble(weight), gradients);
            return;
        }

        var own = new double[_counts[part]];
        kernel.AddGradients(x1, x2, _numOps.FromDouble(weight), own);
        for (int k = 0; k < own.Length; k++) gradients[offset + _starts[part] + k] += own[k];
    }

    /// <summary>Adds the derivatives of the product of all parts, each on its own vectors.</summary>
    internal void AddProductGradients(Func<int, (Vector<T> X1, Vector<T> X2)> vectors, double weight, double[] gradients)
    {
        var pairs = Enumerable.Range(0, _kernels.Length).Select(vectors).ToArray();
        double[] others = KernelArguments.ProductsOfOthers(
            Enumerable.Range(0, _kernels.Length).Select(i => _numOps.ToDouble(_kernels[i].Calculate(pairs[i].X1, pairs[i].X2))).ToArray());
        for (int i = 0; i < _kernels.Length; i++) AddGradients(i, pairs[i].X1, pairs[i].X2, weight * others[i], gradients, 0);
    }
}
