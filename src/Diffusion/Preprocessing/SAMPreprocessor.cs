using AiDotNet.Diffusion.Control;
using AiDotNet.Models;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Diffusion.Preprocessing;

/// <summary>
/// SAM (Segment Anything Model) preprocessor for ControlNet conditioning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Produces segmentation masks using gradient-based region detection as an
/// approximation of SAM-style segmentation. Each detected region receives
/// a unique color label in the output.
/// </para>
/// <para>
/// <b>For Beginners:</b> SAM can segment any object in an image. This preprocessor
/// creates a colored map where each object gets its own color, helping ControlNet
/// understand object boundaries for generation.
/// </para>
/// <para>
/// Reference: Kirillov et al., "Segment Anything", ICCV 2023
/// </para>
/// </remarks>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SAMPreprocessor<T> : DiffusionPreprocessorBase<T>
{
    private readonly double _edgeThreshold;

    /// <inheritdoc />
    public override ControlType OutputControlType => ControlType.SAMSegment;
    /// <inheritdoc />
    public override int OutputChannels => 3;

    /// <summary>
    /// Initializes a new SAM preprocessor.
    /// </summary>
    /// <param name="edgeThreshold">Threshold for region boundary detection. Default: 0.15.</param>
    public SAMPreprocessor(double edgeThreshold = 0.15)
    {
        _edgeThreshold = edgeThreshold;
    }

    /// <inheritdoc />
    public override Tensor<T> Transform(Tensor<T> data)
    {
        var shape = data._shape;
        int batch = shape[0];
        int height = shape[2];
        int width = shape[3];
        var result = new Tensor<T>(new[] { batch, 3, height, width });
        int channels = shape[1];
        int plane = height * width;
        var source = data.Contiguous();
        var output = result.AsWritableSpan();
        // Only channel 0 is read, one row at a time; scratch stays proportional to the width.
        var row = new double[width];
        var above = new double[width];
        var color = new double[width];

        for (int b = 0; b < batch; b++)
        {
            int inputPlane = b * channels * plane;
            // Simple flood-fill-like region labeling using gradient thresholds
            var labels = new int[height, width];
            int nextLabel = 1;

            for (int h = 0; h < height; h++)
            {
                (row, above) = (above, row);
                ConversionsHelper.ToDoubles<T>(source.AsSpan().Slice(inputPlane + h * width, width), row);
                for (int w = 0; w < width; w++)
                {
                    if (labels[h, w] != 0) continue;

                    // Check if this pixel is similar to its left and top neighbors
                    bool mergeLeft = w > 0 && Math.Abs(row[w] - row[w - 1]) < _edgeThreshold;
                    bool mergeTop = h > 0 && Math.Abs(row[w] - above[w]) < _edgeThreshold;

                    if (mergeLeft && labels[h, w - 1] != 0)
                    {
                        labels[h, w] = labels[h, w - 1];
                    }
                    else if (mergeTop && labels[h - 1, w] != 0)
                    {
                        labels[h, w] = labels[h - 1, w];
                    }
                    else
                    {
                        labels[h, w] = nextLabel++;
                    }
                }
            }

            // Map labels to deterministic colors
            int[] multipliers = { 47, 83, 127 };
            for (int c = 0; c < 3; c++)
            {
                for (int h = 0; h < height; h++)
                {
                    for (int w = 0; w < width; w++)
                        color[w] = (labels[h, w] * multipliers[c] % 256) / 255.0;
                    ConversionsHelper.FromDoubles<T>(color, output.Slice((b * 3 + c) * plane + h * width, width));
                }
            }
        }

        return result;
    }
}
