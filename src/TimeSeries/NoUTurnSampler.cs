namespace AiDotNet.TimeSeries;

/// <summary>
/// Draws from a density known up to a constant, given its logarithm and gradient: the No-U-Turn sampler of Hoffman and
/// Gelman (2014) in the form Stan runs it, with multinomial draws along the trajectory (Betancourt 2017), a step size
/// adapted by dual averaging and a diagonal metric learned in widening windows of the warm-up.
/// </summary>
internal sealed class NoUTurnSampler
{
    private const int MaximumDepth = 10;
    private const double AcceptanceTarget = 0.8;
    private const double DivergenceLimit = 1000.0;

    private readonly Func<double[], double[], double> _density;
    private readonly Random _random;
    private readonly int _count;
    private readonly double[] _variance; // the inverse metric
    private double _step = 1.0;
    private double _acceptance;
    private int _leaps;

    private sealed class State
    {
        internal double[] Position = Array.Empty<double>();
        internal double[] Momentum = Array.Empty<double>();
        internal double[] Gradient = Array.Empty<double>();
        internal double LogDensity;
    }

    private sealed class Tree
    {
        internal State First = new();
        internal State Last = new();
        internal State Draw = new();
        internal double[] Momentum = Array.Empty<double>(); // summed over the trajectory
        internal double LogWeight = double.NegativeInfinity;
        internal bool Valid;
    }

    /// <param name="density">Returns the log density of a point and fills in its gradient.</param>
    /// <param name="count">The number of coordinates.</param>
    /// <param name="random">The source of randomness.</param>
    internal NoUTurnSampler(Func<double[], double[], double> density, int count, Random random)
    {
        (_density, _count, _random) = (density, count, random);
        _variance = new double[count];
        for (int p = 0; p < count; p++) _variance[p] = 1.0;
    }

    /// <summary>Runs the warm-up from a starting point, then returns the draws that follow it, or null when cancelled.</summary>
    internal double[][]? Run(double[] start, int warmup, int draws, CancellationToken cancellation)
    {
        State state = At((double[])start.Clone());
        if (double.IsNaN(state.LogDensity) || double.IsInfinity(state.LogDensity)) throw new InvalidOperationException("The sampler's starting point has no density.");
        FindStep(state);

        // Stan's schedule: a first and a last stretch that adapt the step only, and windows that double in between.
        int first = 75, last = 50, window = 25;
        if (warmup < 150) (first, last, window) = ((int)(0.15 * warmup), (int)(0.1 * warmup), warmup - (int)(0.15 * warmup) - (int)(0.1 * warmup));
        int windowEnd = first + window - 1;
        double[] mean = new double[_count], spread = new double[_count];
        int seen = 0;

        double centre = Math.Log(10.0 * _step), errorMean = 0.0, logStepMean = 0.0;
        int adapted = 0;
        void Restart() => (centre, errorMean, logStepMean, adapted) = (Math.Log(10.0 * _step), 0.0, 0.0, 0);

        for (int i = 0; i < warmup; i++)
        {
            if (cancellation.IsCancellationRequested) return null;
            state = Next(state);
            adapted++;
            double weight = 1.0 / (adapted + 10.0);
            errorMean = (1.0 - weight) * errorMean + weight * (AcceptanceTarget - _acceptance);
            double logStep = centre - errorMean * Math.Sqrt(adapted) / 0.05;
            double share = Math.Pow(adapted, -0.75);
            logStepMean = share * logStep + (1.0 - share) * logStepMean;
            _step = Math.Exp(logStep);

            if (i < first || i >= warmup - last) continue;
            seen++;
            for (int p = 0; p < _count; p++)
            {
                double before = state.Position[p] - mean[p];
                mean[p] += before / seen;
                spread[p] += before * (state.Position[p] - mean[p]);
            }

            if (i != windowEnd) continue;
            for (int p = 0; p < _count && seen > 1; p++)
            {
                _variance[p] = spread[p] / (seen - 1) * (seen / (seen + 5.0)) + 1e-3 * (5.0 / (seen + 5.0));
            }

            Array.Clear(mean, 0, _count);
            Array.Clear(spread, 0, _count);
            seen = 0;
            FindStep(state);
            Restart();
            window *= 2;
            windowEnd += window;
            // A window too short to be followed by one of twice its length runs to the end of the stretch.
            if (windowEnd + 2 * window >= warmup - last) windowEnd = warmup - last - 1;
        }

        // A restart in the last iteration leaves no average; the step found for the final metric then stays.
        if (adapted > 0) _step = Math.Exp(logStepMean);
        var result = new double[draws][];
        for (int i = 0; i < draws; i++)
        {
            if (cancellation.IsCancellationRequested) return null;
            state = Next(state);
            result[i] = (double[])state.Position.Clone();
        }

        return result;
    }

    private State At(double[] position)
    {
        var state = new State { Position = position, Gradient = new double[_count] };
        state.LogDensity = _density(position, state.Gradient);
        return state;
    }

    private double Energy(State state)
    {
        double kinetic = 0.0;
        for (int p = 0; p < _count; p++) kinetic += state.Momentum[p] * state.Momentum[p] * _variance[p];
        double energy = 0.5 * kinetic - state.LogDensity;
        return double.IsNaN(energy) ? double.PositiveInfinity : energy;
    }

    private State WithMomentum(State state)
    {
        var momentum = new double[_count];
        for (int p = 0; p < _count; p++) momentum[p] = NormalDistribution.Sample(_random) / Math.Sqrt(_variance[p]);
        return new State { Position = state.Position, Gradient = state.Gradient, LogDensity = state.LogDensity, Momentum = momentum };
    }

    private State Leap(State state, double step)
    {
        double[] momentum = new double[_count], position = new double[_count];
        for (int p = 0; p < _count; p++)
        {
            momentum[p] = state.Momentum[p] + 0.5 * step * state.Gradient[p];
            position[p] = state.Position[p] + step * _variance[p] * momentum[p];
        }

        State next = At(position);
        for (int p = 0; p < _count; p++) momentum[p] += 0.5 * step * next.Gradient[p];
        next.Momentum = momentum;
        return next;
    }

    // A step at which one leap is accepted with a probability near the target.
    private void FindStep(State state)
    {
        double threshold = Math.Log(AcceptanceTarget);
        int direction = 0;
        for (int i = 0; i < 100; i++)
        {
            State start = WithMomentum(state);
            double change = Energy(start) - Energy(Leap(start, _step));
            int wanted = change > threshold ? 1 : -1;
            if (direction == 0) direction = wanted;
            else if (wanted != direction) return;
            _step *= direction > 0 ? 2.0 : 0.5;
        }
    }

    private State Next(State state)
    {
        State start = WithMomentum(state);
        double energy = Energy(start);
        var whole = new Tree { First = start, Last = start, Draw = start, Momentum = start.Momentum, LogWeight = 0.0, Valid = true };
        _acceptance = 0.0;
        _leaps = 0;
        for (int depth = 0; depth < MaximumDepth; depth++)
        {
            bool forward = _random.NextDouble() > 0.5;
            Tree added = Build(forward ? whole.Last : whole.First, depth, forward, energy);
            if (!added.Valid) break;
            // The new half is preferred, which moves further from the start (biased progressive sampling).
            State draw = Math.Log(1.0 - _random.NextDouble()) < added.LogWeight - whole.LogWeight ? added.Draw : whole.Draw;
            whole = forward ? Join(whole, added) : Join(added, whole);
            whole.Draw = draw;
            if (!whole.Valid) break;
        }

        _acceptance = _leaps == 0 ? 0.0 : _acceptance / _leaps;
        return whole.Draw;
    }

    private Tree Build(State from, int depth, bool forward, double energy)
    {
        if (depth == 0)
        {
            State next = Leap(from, forward ? _step : -_step);
            double change = energy - Energy(next);
            _leaps++;
            _acceptance += Math.Min(1.0, Math.Exp(change));
            return new Tree { First = next, Last = next, Draw = next, Momentum = next.Momentum, LogWeight = change, Valid = -change <= DivergenceLimit };
        }

        Tree near = Build(from, depth - 1, forward, energy);
        if (!near.Valid) return near;
        Tree far = Build(forward ? near.Last : near.First, depth - 1, forward, energy);
        if (!far.Valid) return far;
        Tree both = forward ? Join(near, far) : Join(far, near);
        both.Draw = Math.Log(1.0 - _random.NextDouble()) < far.LogWeight - both.LogWeight ? far.Draw : near.Draw;
        return both;
    }

    // Two neighbouring trajectories as one; it is valid while neither it nor a half with the first point of the other turns back.
    private Tree Join(Tree left, Tree right)
    {
        var sum = new double[_count];
        for (int p = 0; p < _count; p++) sum[p] = left.Momentum[p] + right.Momentum[p];
        double high = Math.Max(left.LogWeight, right.LogWeight), low = Math.Min(left.LogWeight, right.LogWeight);
        return new Tree
        {
            First = left.First,
            Last = right.Last,
            Momentum = sum,
            LogWeight = double.IsNegativeInfinity(high) ? high : high + Math.Log(1.0 + Math.Exp(low - high)),
            Valid = Onward(left.First, right.Last, sum, null)
                && Onward(left.First, right.First, left.Momentum, right.First)
                && Onward(left.Last, right.Last, right.Momentum, left.Last),
        };
    }

    private bool Onward(State from, State to, double[] momentum, State? extra)
    {
        double atStart = 0.0, atEnd = 0.0;
        for (int p = 0; p < _count; p++)
        {
            double along = _variance[p] * (momentum[p] + (extra is null ? 0.0 : extra.Momentum[p]));
            atStart += along * from.Momentum[p];
            atEnd += along * to.Momentum[p];
        }

        return atStart > 0.0 && atEnd > 0.0;
    }
}
