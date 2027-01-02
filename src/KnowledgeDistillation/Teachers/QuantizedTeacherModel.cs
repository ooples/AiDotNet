using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.KnowledgeDistillation.Teachers;

/// <summary>
/// Quantized teacher model with reduced precision for efficient deployment.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Quantization reduces the numerical precision of model weights
/// and activations to use fewer bits (e.g., 8-bit instead of 32-bit floating point).
/// This enables:</para>
/// <list type="bullet">
/// <item><description>Smaller model size</description></item>
/// <item><description>Faster inference on hardware with integer support</description></item>
/// <item><description>Reduced memory bandwidth requirements</description></item>
/// </list>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Compression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Distilling the Knowledge in a Neural Network",
    "https://arxiv.org/abs/1503.02531",
    Year = 2015,
    Authors = "Geoffrey Hinton, Oriol Vinyals, Jeff Dean")]
[ComponentType(ComponentType.DistillationStrategy)]
[PipelineStage(PipelineStage.Training)]
public class QuantizedTeacherModel<T> : TeacherModelBase<Vector<T>, Vector<T>, T>
{
    private readonly ITeacherModel<Vector<T>, Vector<T>>? _baseTeacher;
    private readonly int _quantizationBits;
    private readonly int _outputDim;
    private readonly T _scale;
    private readonly T _zeroPoint;
    private readonly bool _symmetric;

    /// <summary>
    /// Gets the output dimension of the teacher model.
    /// </summary>
    public override int OutputDimension => _outputDim;

    /// <summary>
    /// Initializes a new instance of QuantizedTeacherModel wrapping a teacher interface.
    /// </summary>
    /// <param name="baseTeacher">The base teacher model to quantize.</param>
    /// <param name="quantizationBits">Number of bits for quantization (1-32).</param>
    /// <remarks>
    /// <para>Uses dynamic quantization (per-batch min/max). The underlying teacher's forward
    /// pass goes through Tensors' AutoTracer and is auto-compiled after the input-shape
    /// pattern repeats.</para>
    /// </remarks>
    public QuantizedTeacherModel(
        ITeacherModel<Vector<T>, Vector<T>> baseTeacher,
        int quantizationBits = 8)
    {
        Guard.NotNull(baseTeacher);
        _baseTeacher = baseTeacher;
        _quantizationBits = quantizationBits;
        _outputDim = baseTeacher.OutputDimension;
        _scale = NumOps.One;
        _zeroPoint = NumOps.Zero;
        _symmetric = true;

        if (quantizationBits < 1 || quantizationBits > 32)
            throw new ArgumentException("Quantization bits must be between 1 and 32");
    }


    /// <summary>
    /// Gets quantized logits from the teacher model.
    /// </summary>
    /// <param name="input">Input to the model.</param>
    /// <returns>Quantized logits.</returns>
    public override Vector<T> GetLogits(Vector<T> input)
    {
        if (_baseTeacher == null)
            throw new InvalidOperationException("No base teacher configured");

        var baseLogits = _baseTeacher.GetLogits(input);
        return QuantizeDynamic(baseLogits);
    }

    /// <summary>
    /// Applies fixed-scale quantization (JIT-compatible).
    /// </summary>
    private Vector<T> QuantizeFixedScale(Vector<T> vector)
    {
        var engine = AiDotNetEngine.Current;
        var t = Tensor<T>.FromVector(vector);
        T qmin = NumOps.FromDouble(_symmetric ? -(1 << (_quantizationBits - 1)) : 0);
        T qmax = NumOps.FromDouble(_symmetric ? (1 << (_quantizationBits - 1)) - 1 : (1 << _quantizationBits) - 1);

        var scaled = engine.TensorDivideScalar(engine.TensorSubtractScalar(t, _zeroPoint), _scale);
        var quantized = engine.TensorClamp(engine.TensorRound(scaled), qmin, qmax);
        return engine.TensorAddScalar(engine.TensorMultiplyScalar(quantized, _scale), _zeroPoint).ToVector();
    }

    /// <summary>
    /// Applies dynamic quantization (per-batch min/max).
    /// </summary>
    private Vector<T> QuantizeDynamic(Vector<T> vector)
    {
        int n = vector.Length;
        double scale = (1 << _quantizationBits) - 1;
        double[] vals = Tensor<T>.FromVector(vector).Cast<double>().ToArray();

        double minVal = vals[0], maxVal = vals[0];
        for (int i = 1; i < n; i++)
        {
            if (vals[i] < minVal) minVal = vals[i];
            if (vals[i] > maxVal) maxVal = vals[i];
        }

        double range = maxVal - minVal;
        if (range < 1e-10) return vector;

        double[] dequantized = new double[n];
        for (int i = 0; i < n; i++)
        {
            double normalized = (vals[i] - minVal) / range;
            int quantized = (int)(normalized * scale);
            dequantized[i] = minVal + (quantized / scale) * range;
        }

        return new Tensor<double>(dequantized, [n]).Cast<T>().ToVector();
    }
}
