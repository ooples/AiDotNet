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

    private static IEngine Engine => AiDotNetEngine.Current;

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
        if (vector.Length == 0)
            return new Vector<T>(0);

        double scaleVal = Convert.ToDouble(_scale);
        double zpVal = Convert.ToDouble(_zeroPoint);
        double qmin = _symmetric ? -(1 << (_quantizationBits - 1)) : 0;
        double qmax = _symmetric ? (1 << (_quantizationBits - 1)) - 1 : (1 << _quantizationBits) - 1;

        var x = Tensor<T>.FromVector(vector).Cast<double>();
        var scaled = Engine.TensorDivideScalar(Engine.TensorSubtractScalar(x, zpVal), scaleVal);
        var quantized = Engine.TensorClamp(Engine.TensorRound(scaled), qmin, qmax);
        var dequantized = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(quantized, scaleVal), zpVal);
        return dequantized.Cast<T>().ToVector();
    }

    /// <summary>
    /// Applies dynamic quantization (per-batch min/max).
    /// </summary>
    private Vector<T> QuantizeDynamic(Vector<T> vector)
    {
        if (vector.Length == 0)
            return new Vector<T>(0);

        double scale = (1 << _quantizationBits) - 1;
        var x = Tensor<T>.FromVector(vector).Cast<double>();
        double minVal = Engine.TensorMinValue(x);
        double maxVal = Engine.TensorMaxValue(x);
        double range = maxVal - minVal;
        if (range < 1e-10)
            return vector;

        var normalized = Engine.TensorDivideScalar(Engine.TensorSubtractScalar(x, minVal), range);
        var quantized = Engine.TensorFloor(Engine.TensorMultiplyScalar(normalized, scale));
        var dequantized = Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(Engine.TensorDivideScalar(quantized, scale), range),
            minVal);
        return dequantized.Cast<T>().ToVector();
    }
}
