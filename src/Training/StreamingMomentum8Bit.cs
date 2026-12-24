namespace AiDotNet.Training;

internal sealed class StreamingMomentum8Bit<T> : BlockQuantizedStreamingOptimizer<T>
{
    private readonly double _momentum;
    private readonly bool _velocityIncludesLearningRate;

    public StreamingMomentum8Bit(double learningRate, double momentum, bool velocityIncludesLearningRate = false)
        : base(nameof(StreamingMomentum8Bit<T>), learningRate, new[] { true })
    {
        _momentum = momentum;
        _velocityIncludesLearningRate = velocityIncludesLearningRate;
    }

    protected override double UpdateElement(double parameter, double gradient, ReadOnlySpan<double> moments, Span<double> nextMoments, int index)
    {
        double added = _velocityIncludesLearningRate ? LearningRate * gradient : gradient;
        double velocity = _momentum * moments[0] + added;
        nextMoments[0] = velocity;
        return parameter - ClampUpdate(_velocityIncludesLearningRate ? velocity : LearningRate * velocity);
    }
}

