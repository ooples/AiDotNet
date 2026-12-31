namespace AiDotNet.AnomalyDetection;

/// <summary>
/// The one-class SVM dual solver of LIBSVM (<c>solve_one_class</c> with the generic <c>Solver</c>), which is
/// what scikit-learn's <c>OneClassSVM</c> runs.
/// </summary>
/// <remarks>
/// <para>
/// The dual of Schölkopf et al. (2001) is <c>min ½·αᵀKα</c> subject to <c>0 ≤ αᵢ ≤ 1/(ν·l)</c> and
/// <c>Σα = 1</c>. Like LIBSVM this solves the equivalent problem scaled by <c>ν·l</c>:
/// <c>0 ≤ αᵢ ≤ 1</c>, <c>Σα = ν·l</c>, and the caller divides α and ρ by <c>ν·l</c>.
/// </para>
/// <para>
/// It follows LIBSVM step for step: the first <c>⌊ν·l⌋</c> multipliers start at the bound and the next one
/// takes the remainder; pairs are chosen by WSS3 (maximal violating <c>i</c>, then the <c>j</c> with the largest
/// second-order decrease of the objective, Fan, Chen and Lin 2005); the solver stops when the maximal KKT
/// violation <c>m(α) − M(α)</c> falls below <c>eps</c>; inactive bounded multipliers are shrunk every
/// <c>min(l, 1000)</c> iterations with the gradient reconstructed from <c>Ḡ</c> before the final check; and
/// ρ is the mean gradient over the free multipliers (the midpoint of the bound gradients if none are free).
/// The kernel is held in double precision, where LIBSVM caches rows in single precision.
/// </para>
/// <para>
/// The work is a sequence of dependent scalar pair updates, so it runs on <see cref="double"/> arrays.
/// </para>
/// </remarks>
internal static class OneClassSvmDualSolver
{
    private const double Tau = 1e-12;

    private const byte LowerBound = 0;
    private const byte UpperBound = 1;
    private const byte Free = 2;

    /// <summary>
    /// Solves the scaled one-class dual.
    /// </summary>
    /// <param name="kernel">The row-major <c>l × l</c> kernel matrix.</param>
    /// <param name="l">The number of training points.</param>
    /// <param name="nu">ν in (0, 1].</param>
    /// <param name="eps">The stopping tolerance on the maximal KKT violation (LIBSVM's <c>eps</c>, 1e-3 by default).</param>
    /// <param name="maxIterations">The cap on pair updates.</param>
    /// <returns>The multipliers in LIBSVM's scale (each in [0, 1], summing to ν·l) and ρ in the same scale.</returns>
    internal static (double[] Alpha, double Rho) Solve(double[] kernel, int l, double nu, double eps, long maxIterations)
    {
        if (kernel is null) throw new ArgumentNullException(nameof(kernel));
        if (kernel.Length != (long)l * l) throw new ArgumentException("The kernel must be l × l.", nameof(kernel));

        var solver = new State(kernel, l, nu, eps);
        solver.Run(maxIterations);
        return solver.Result();
    }

    private sealed class State
    {
        private readonly double[] _kernel;
        private readonly int _l;
        private readonly double _eps;
        private readonly double[] _alpha;
        private readonly byte[] _status;
        private readonly double[] _gradient;
        private readonly double[] _gradientBar;
        private readonly double[] _diagonal;
        private readonly int[] _index;
        private readonly double[] _rowI;
        private readonly double[] _rowJ;
        private int _activeSize;
        private bool _unshrink;

        // C = 1 for every multiplier in the scaled problem.
        private const double C = 1.0;

        public State(double[] kernel, int l, double nu, double eps)
        {
            _kernel = kernel;
            _l = l;
            _eps = eps;
            _alpha = new double[l];
            _status = new byte[l];
            _gradient = new double[l];
            _gradientBar = new double[l];
            _diagonal = new double[l];
            _index = new int[l];
            _rowI = new double[l];
            _rowJ = new double[l];

            // LIBSVM's starting point: n = ⌊ν·l⌋ multipliers at the bound, the remainder on the next one.
            int n = (int)(nu * l);
            for (int i = 0; i < n && i < l; i++)
            {
                _alpha[i] = 1.0;
            }

            if (n < l)
            {
                _alpha[n] = nu * l - n;
            }

            for (int i = 0; i < l; i++)
            {
                _index[i] = i;
                _diagonal[i] = kernel[(long)i * l + i];
                _status[i] = StatusOf(_alpha[i]);
            }

            // G = Qα (the linear term is zero); Ḡ = Σ over bounded multipliers of C·Q_i.
            for (int i = 0; i < l; i++)
            {
                if (_status[i] == LowerBound)
                {
                    continue;
                }

                long row = (long)i * l;
                double a = _alpha[i];
                bool upper = _status[i] == UpperBound;
                for (int j = 0; j < l; j++)
                {
                    double q = kernel[row + j];
                    _gradient[j] += a * q;
                    if (upper)
                    {
                        _gradientBar[j] += C * q;
                    }
                }
            }

            _activeSize = l;
        }

        private static byte StatusOf(double alpha) =>
            alpha >= C ? UpperBound : alpha <= 0 ? LowerBound : Free;

        // Kernel entry between the multipliers currently at positions a and b (positions are permuted by shrinking).
        private double Q(int a, int b) => _kernel[(long)_index[a] * _l + _index[b]];

        private void LoadRow(int a, int length, double[] row)
        {
            long offset = (long)_index[a] * _l;
            for (int k = 0; k < length; k++)
            {
                row[k] = _kernel[offset + _index[k]];
            }
        }

        public void Run(long maxIterations)
        {
            int counter = Math.Min(_l, 1000) + 1;
            long iteration = 0;
            while (iteration < maxIterations)
            {
                if (--counter == 0)
                {
                    counter = Math.Min(_l, 1000);
                    DoShrinking();
                }

                if (!SelectWorkingSet(out int i, out int j))
                {
                    // Optimal on the active set: check the whole problem before stopping.
                    ReconstructGradient();
                    _activeSize = _l;
                    if (!SelectWorkingSet(out i, out j))
                    {
                        break;
                    }

                    counter = 1;
                }

                iteration++;
                Update(i, j);
            }

            if (_activeSize < _l)
            {
                ReconstructGradient();
                _activeSize = _l;
            }
        }

        private void Update(int i, int j)
        {
            LoadRow(i, _activeSize, _rowI);
            LoadRow(j, _activeSize, _rowJ);

            double oldAlphaI = _alpha[i];
            double oldAlphaJ = _alpha[j];

            // All labels are +1, so this is LIBSVM's y_i == y_j branch.
            double quadCoef = _diagonal[i] + _diagonal[j] - 2 * _rowI[j];
            if (quadCoef <= 0)
            {
                quadCoef = Tau;
            }

            double delta = (_gradient[i] - _gradient[j]) / quadCoef;
            double sum = _alpha[i] + _alpha[j];
            _alpha[i] -= delta;
            _alpha[j] += delta;

            if (sum > C)
            {
                if (_alpha[i] > C)
                {
                    _alpha[i] = C;
                    _alpha[j] = sum - C;
                }
            }
            else if (_alpha[j] < 0)
            {
                _alpha[j] = 0;
                _alpha[i] = sum;
            }

            if (sum > C)
            {
                if (_alpha[j] > C)
                {
                    _alpha[j] = C;
                    _alpha[i] = sum - C;
                }
            }
            else if (_alpha[i] < 0)
            {
                _alpha[i] = 0;
                _alpha[j] = sum;
            }

            double deltaI = _alpha[i] - oldAlphaI;
            double deltaJ = _alpha[j] - oldAlphaJ;
            int k = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated)
            {
                int width = System.Numerics.Vector<double>.Count;
                var vDeltaI = new System.Numerics.Vector<double>(deltaI);
                var vDeltaJ = new System.Numerics.Vector<double>(deltaJ);
                for (; k <= _activeSize - width; k += width)
                {
                    var vg = new System.Numerics.Vector<double>(_gradient, k);
                    var vi = new System.Numerics.Vector<double>(_rowI, k);
                    var vj = new System.Numerics.Vector<double>(_rowJ, k);
                    (vg + vi * vDeltaI + vj * vDeltaJ).CopyTo(_gradient, k);
                }
            }
            for (; k < _activeSize; k++)
            {
                _gradient[k] += _rowI[k] * deltaI + _rowJ[k] * deltaJ;
            }

            bool wasUpperI = _status[i] == UpperBound;
            bool wasUpperJ = _status[j] == UpperBound;
            _status[i] = StatusOf(_alpha[i]);
            _status[j] = StatusOf(_alpha[j]);
            UpdateGradientBar(i, wasUpperI);
            UpdateGradientBar(j, wasUpperJ);
        }

        private void UpdateGradientBar(int a, bool wasUpper)
        {
            bool isUpper = _status[a] == UpperBound;
            if (wasUpper == isUpper)
            {
                return;
            }

            double sign = wasUpper ? -C : C;
            long offset = (long)_index[a] * _l;
            for (int k = 0; k < _l; k++)
            {
                _gradientBar[k] += sign * _kernel[offset + _index[k]];
            }
        }

        // WSS3 (LIBSVM's Solver::select_working_set) for all-positive labels. Returns false at optimality.
        private bool SelectWorkingSet(out int outI, out int outJ)
        {
            double gMax = double.NegativeInfinity;
            double gMax2 = double.NegativeInfinity;
            int gMaxIndex = -1;
            int gMinIndex = -1;
            double objDiffMin = double.PositiveInfinity;

            for (int t = 0; t < _activeSize; t++)
            {
                if (_status[t] != UpperBound && -_gradient[t] >= gMax)
                {
                    gMax = -_gradient[t];
                    gMaxIndex = t;
                }
            }

            int i = gMaxIndex;
            long rowIOffset = i >= 0 ? (long)_index[i] * _l : 0;
            double diagI = i >= 0 ? _diagonal[i] : 0.0;
            for (int j = 0; j < _activeSize; j++)
            {
                if (_status[j] == LowerBound)
                {
                    continue;
                }

                double gradDiff = gMax + _gradient[j];
                if (_gradient[j] >= gMax2)
                {
                    gMax2 = _gradient[j];
                }

                if (gradDiff > 0)
                {
                    double quadCoef = diagI + _diagonal[j] - 2.0 * _kernel[rowIOffset + _index[j]];
                    double objDiff = -(gradDiff * gradDiff) / (quadCoef > 0 ? quadCoef : Tau);
                    if (objDiff <= objDiffMin)
                    {
                        gMinIndex = j;
                        objDiffMin = objDiff;
                    }
                }
            }

            outI = gMaxIndex;
            outJ = gMinIndex;
            return !(gMax + gMax2 < _eps || gMinIndex == -1);
        }

        private bool BeShrunk(int a, double gMax1, double gMax2)
        {
            if (_status[a] == UpperBound)
            {
                return -_gradient[a] > gMax1;
            }

            if (_status[a] == LowerBound)
            {
                return _gradient[a] > gMax2;
            }

            return false;
        }

        private void DoShrinking()
        {
            double gMax1 = double.NegativeInfinity; // max { -G_i | i in I_up }
            double gMax2 = double.NegativeInfinity; // max {  G_i | i in I_low }
            for (int a = 0; a < _activeSize; a++)
            {
                if (_status[a] != UpperBound && -_gradient[a] >= gMax1)
                {
                    gMax1 = -_gradient[a];
                }

                if (_status[a] != LowerBound && _gradient[a] >= gMax2)
                {
                    gMax2 = _gradient[a];
                }
            }

            if (!_unshrink && gMax1 + gMax2 <= _eps * 10)
            {
                _unshrink = true;
                ReconstructGradient();
                _activeSize = _l;
            }

            for (int a = 0; a < _activeSize; a++)
            {
                if (!BeShrunk(a, gMax1, gMax2))
                {
                    continue;
                }

                _activeSize--;
                while (_activeSize > a)
                {
                    if (!BeShrunk(_activeSize, gMax1, gMax2))
                    {
                        Swap(a, _activeSize);
                        break;
                    }

                    _activeSize--;
                }
            }
        }

        private void Swap(int a, int b)
        {
            (_alpha[a], _alpha[b]) = (_alpha[b], _alpha[a]);
            (_status[a], _status[b]) = (_status[b], _status[a]);
            (_gradient[a], _gradient[b]) = (_gradient[b], _gradient[a]);
            (_gradientBar[a], _gradientBar[b]) = (_gradientBar[b], _gradientBar[a]);
            (_diagonal[a], _diagonal[b]) = (_diagonal[b], _diagonal[a]);
            (_index[a], _index[b]) = (_index[b], _index[a]);
        }

        // Rebuilds the gradient of the shrunk multipliers from Ḡ and the free multipliers.
        private void ReconstructGradient()
        {
            if (_activeSize == _l)
            {
                return;
            }

            for (int k = _activeSize; k < _l; k++)
            {
                _gradient[k] = _gradientBar[k];
            }

            for (int a = 0; a < _activeSize; a++)
            {
                if (_status[a] != Free)
                {
                    continue;
                }

                double alpha = _alpha[a];
                for (int k = _activeSize; k < _l; k++)
                {
                    _gradient[k] += alpha * Q(a, k);
                }
            }
        }

        // LIBSVM's Solver::calculate_rho, then the multipliers in the original order.
        public (double[] Alpha, double Rho) Result()
        {
            double upper = double.PositiveInfinity;
            double lower = double.NegativeInfinity;
            double sumFree = 0;
            int free = 0;
            for (int a = 0; a < _l; a++)
            {
                double g = _gradient[a];
                if (_status[a] == UpperBound)
                {
                    lower = Math.Max(lower, g);
                }
                else if (_status[a] == LowerBound)
                {
                    upper = Math.Min(upper, g);
                }
                else
                {
                    free++;
                    sumFree += g;
                }
            }

            double rho = free > 0 ? sumFree / free : (upper + lower) / 2;
            var alpha = new double[_l];
            for (int a = 0; a < _l; a++)
            {
                alpha[_index[a]] = _alpha[a];
            }

            return (alpha, rho);
        }
    }
}
