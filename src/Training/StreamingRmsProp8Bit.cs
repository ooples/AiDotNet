namespace AiDotNet.Training;

internal sealed class StreamingRmsProp8Bit<T> : BlockQuantizedStreamingOptimizer<T>
{
    private readonly double _decay;
    private readonly double _epsilon;
    private readonly double _momentum;
    private readonly bool _epsilonInsideRoot;
    private readonly bool _velocityIncludesLearningRate;

    public StreamingRmsProp8Bit(double learningRate, double decay, double epsilon, double momentum = 0.0,
        bool epsilonInsideRoot = false, bool velocityIncludesLearningRate = false)
        : base(nameof(StreamingRmsProp8Bit<T>), learningRate, momentum != 0.0 ? new[] { false, true } : new[] { false })
    {
        _decay = decay;
        _epsilon = epsilon;
        _momentum = momentum;
        _epsilonInsideRoot = epsilonInsideRoot;
        _velocityIncludesLearningRate = velocityIncludesLearningRate;
    }

    protected override double UpdateElement(double parameter, double gradient, ReadOnlySpan<double> moments, Span<double> nextMoments, int index)
    {
        double sq = _decay * moments[0] + (1.0 - _decay) * gradient * gradient;
        nextMoments[0] = sq;
        double step = gradient / (_epsilonInsideRoot ? Math.Sqrt(sq + _epsilon) : Math.Sqrt(sq) + _epsilon);
        if (_momentum == 0.0) return parameter - ClampUpdate(LearningRate * step);

        double velocity = _momentum * moments[1] + (_velocityIncludesLearningRate ? LearningRate * step : step);
        nextMoments[1] = velocity;
        return parameter - ClampUpdate(_velocityIncludesLearningRate ? velocity : LearningRate * velocity);
    }
}

