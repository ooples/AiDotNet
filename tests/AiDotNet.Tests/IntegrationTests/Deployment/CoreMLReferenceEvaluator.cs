using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;

namespace AiDotNet.Tests.IntegrationTests.Deployment;

/// <summary>
/// Reads a serialized Core ML model and computes what it predicts, for the model types and layers the exporter
/// writes. Core ML itself runs only on Apple platforms; this follows the published format (Model.proto,
/// FeatureTypes.proto, NeuralNetwork.proto and TreeEnsemble.proto of coremltools 8.1) so the exported bytes can be
/// checked anywhere.
/// </summary>
/// <remarks>
/// It reads the protobuf wire format directly rather than through the exporter's writer, so a field written under the
/// wrong number is not read back under the same wrong number: a layer it cannot find a known type in fails the test.
/// </remarks>
internal static class CoreMLReferenceEvaluator
{
    /// <summary>What a model declares about itself.</summary>
    internal sealed class Description
    {
        internal long SpecificationVersion { get; set; }
        internal bool IsTreeEnsemble { get; set; }
        internal string InputName { get; set; } = string.Empty;
        internal long[] InputShape { get; set; } = Array.Empty<long>();
        internal long InputDataType { get; set; }
        internal string OutputName { get; set; } = string.Empty;
        internal string PredictedFeatureName { get; set; } = string.Empty;
        internal string Author { get; set; } = string.Empty;
    }

    internal const long Float32 = 65568;
    internal const long Double = 65600;

    internal static Description Describe(byte[] model)
    {
        Message root = Message.Parse(model);
        Message description = root.Single(2);
        Message input = description.Messages(1).Single();
        Message output = description.Messages(10).Single();
        Message array = input.Single(3).Single(5);
        return new Description
        {
            SpecificationVersion = root.Int(1),
            IsTreeEnsemble = root.Has(302),
            InputName = input.Text(1),
            InputShape = array.Ints(1),
            InputDataType = array.Int(2),
            OutputName = output.Text(1),
            PredictedFeatureName = description.Has(11) ? description.Text(11) : string.Empty,
            Author = description.Has(100) && description.Single(100).Has(3) ? description.Single(100).Text(3) : string.Empty,
        };
    }

    /// <summary>The model's prediction for one example, when it is a single value.</summary>
    internal static double Predict(byte[] model, double[] features)
    {
        double[] values = PredictAll(model, features);
        if (values.Length != 1) throw new InvalidOperationException($"The output has {values.Length} values for one example.");
        return values[0];
    }

    /// <summary>Every value the model's output holds for one example.</summary>
    internal static double[] PredictAll(byte[] model, double[] features)
    {
        Message root = Message.Parse(model);
        Description description = Describe(model);
        if (root.Has(302)) return new[] { Tree(root.Single(302).Single(1), features) };
        if (!root.Has(500)) throw new InvalidOperationException("The model is neither a neural network nor a tree ensemble regressor.");

        Message network = root.Single(500);
        if (network.Int(5) != 1) throw new InvalidOperationException("The network does not keep its input's declared rank (arrayInputShapeMapping).");
        if (description.InputShape.Length != 2 || description.InputShape[0] != 1 || description.InputShape[1] != features.Length)
            throw new InvalidOperationException($"The input is declared [{string.Join(",", description.InputShape)}], not [1,{features.Length}].");

        // A Core ML network computes in float32.
        var tensors = new Dictionary<string, Tensor>(StringComparer.Ordinal)
        {
            [description.InputName] = new Tensor(features.Select(value => (double)(float)value).ToArray(), 1, features.Length),
        };
        foreach (Message layer in network.Messages(1))
        {
            Tensor[] inputs = layer.Texts(2).Select(name => tensors.TryGetValue(name, out Tensor? tensor)
                ? tensor
                : throw new InvalidOperationException($"Layer '{layer.Text(1)}' reads '{name}', which no earlier layer produced.")).ToArray();
            tensors[layer.Texts(3).Single()] = Layer(layer, inputs);
        }

        return tensors[description.OutputName].Data;
    }

    // ── Tree ensembles (TreeEnsemble.proto) ─────────────────────────────────────────────────────────────────────

    private static double Tree(Message ensemble, double[] features)
    {
        var nodes = new Dictionary<(long Tree, long Node), Message>();
        foreach (Message node in ensemble.Messages(1)) nodes[(node.Int(1), node.Int(2))] = node;
        if (ensemble.Int(2) != 1) throw new InvalidOperationException("The ensemble does not predict one value.");

        double sum = ensemble.Doubles(3).DefaultIfEmpty(0.0).First();
        foreach (long tree in nodes.Keys.Select(key => key.Tree).Distinct().OrderBy(id => id))
        {
            Message node = nodes[(tree, 0)];
            while (node.Int(3) != 6) // LeafNode
            {
                double value = features[node.Int(10)];
                double split = node.Double(11);
                bool isTrue = node.Int(3) switch
                {
                    0 => value <= split,
                    1 => value < split,
                    2 => value >= split,
                    3 => value > split,
                    4 => value == split,
                    5 => value != split,
                    _ => throw new InvalidOperationException($"Unknown tree node behavior {node.Int(3)}."),
                };
                node = nodes[(tree, isTrue ? node.Int(12) : node.Int(13))];
            }

            foreach (Message evaluation in node.Messages(20))
            {
                if (evaluation.Int(1) != 0) throw new InvalidOperationException("A leaf writes to a prediction dimension other than 0.");
                sum += evaluation.Double(2);
            }
        }

        return sum;
    }

    // ── Neural network layers (NeuralNetwork.proto) ─────────────────────────────────────────────────────────────

    private static Tensor Layer(Message layer, Tensor[] inputs)
    {
        // The layer oneof: every field but name (1), input (2), output (3) and the tensor shapes (4, 5).
        int kind = layer.FieldNumbers.Single(field => field > 5);
        Message parameters = layer.Single(kind);
        switch (kind)
        {
            case 130: return inputs[0].Map(Activation(parameters));
            case 220: return inputs[0].Map(Unary(parameters));
            case 600: return inputs[0];
            case 680: return inputs[0].Map(value => Math.Sign(value));
            case 790: return inputs[0].Map(Erf);
            case 870: return Tensor.Broadcast(inputs[0], inputs[1], Math.Min);
            case 875: return Tensor.Broadcast(inputs[0], inputs[1], Math.Max);
            case 880: return Tensor.Broadcast(inputs[0], inputs[1], (a, b) => a + b);
            case 885: return Tensor.Broadcast(inputs[0], inputs[1], Math.Pow);
            case 890: return Tensor.Broadcast(inputs[0], inputs[1], (a, b) => a / b);
            case 900: return Tensor.Broadcast(inputs[0], inputs[1], (a, b) => a * b);
            case 905: return Tensor.Broadcast(inputs[0], inputs[1], (a, b) => a - b);
            case 930: return inputs[0].Gather(inputs[1], (int)parameters.Int(1));
            case 950: return inputs[0].Softmax((int)parameters.Int(1));
            case 1045:
                if (inputs.Length != 2) throw new InvalidOperationException("A batched matmul with its own weights is not one the exporter writes.");
                return Tensor.MatMul(
                    parameters.Int(1) != 0 ? inputs[0].Transpose() : inputs[0],
                    parameters.Int(2) != 0 ? inputs[1].Transpose() : inputs[1]);
            case 1070:
                return new Tensor(
                    parameters.Single(2).Floats(1).Select(value => (double)value).ToArray(),
                    parameters.Ints(1).Select(dimension => (int)dimension).ToArray());
            case 1120:
                return parameters.Int(2) != 0 ? inputs[0].Squeeze(null) : inputs[0].Squeeze(parameters.Ints(1));
            case 1125: return inputs[0].ExpandDims(parameters.Ints(1));
            case 1270:
                return parameters.Int(3) != 0
                    ? inputs[0].ReduceSum(Enumerable.Range(0, inputs[0].Shape.Length).Select(axis => (long)axis).ToArray(), parameters.Int(2) != 0)
                    : inputs[0].ReduceSum(parameters.Ints(1), parameters.Int(2) != 0);
            default:
                throw new InvalidOperationException($"Layer '{layer.Text(1)}' is of a type (field {kind}) this evaluator does not know.");
        }
    }

    private static Func<double, double> Activation(Message parameters)
    {
        int kind = parameters.FieldNumbers.Single();
        Message values = parameters.Single(kind);
        double alpha = values.Float(1);
        double beta = values.Float(2);
        switch (kind)
        {
            case 5: return value => alpha * value + beta;
            case 10: return value => Math.Max(value, 0.0);
            case 15: return value => value >= 0.0 ? value : alpha * value;
            case 20: return value => value >= alpha ? value : 0.0;
            case 30: return Math.Tanh;
            case 31: return value => alpha * Math.Tanh(beta * value);
            case 40: return value => 1.0 / (1.0 + Math.Exp(-value));
            case 41: return value => Math.Min(Math.Max(alpha * value + beta, 0.0), 1.0);
            case 50: return value => value >= 0.0 ? value : alpha * (Math.Exp(value) - 1.0);
            case 60: return value => value / (1.0 + Math.Abs(value));
            case 70: return value => Math.Max(value, 0.0) + Math.Log(1.0 + Math.Exp(-Math.Abs(value)));
            default: throw new InvalidOperationException($"Unknown activation (field {kind}).");
        }
    }

    // z = scale · x + shift, then the operation.
    private static Func<double, double> Unary(Message parameters)
    {
        long operation = parameters.Int(1);
        double alpha = parameters.Float(2);
        double epsilon = parameters.Float(3);
        double shift = parameters.Float(4);
        double scale = parameters.Float(5);
        Func<double, double> function = operation switch
        {
            0 => Math.Sqrt,
            1 => z => 1.0 / Math.Sqrt(z + epsilon),
            2 => z => 1.0 / (z + epsilon),
            3 => z => Math.Pow(z, alpha),
            4 => Math.Exp,
            5 => Math.Log,
            6 => Math.Abs,
            7 => z => Math.Max(z, alpha),
            _ => throw new InvalidOperationException($"Unknown unary operation {operation}."),
        };
        return value => function(scale * value + shift);
    }

    // erf(x) = 2/√π · e^(−x²) · Σ 2ⁿ x^(2n+1) / (1·3·…·(2n+1)): every term has one sign, so nothing cancels.
    private static double Erf(double x)
    {
        if (Math.Abs(x) > 6.0) return Math.Sign(x);
        double term = x;
        double sum = x;
        for (int n = 1; n < 200 && Math.Abs(term) > 1e-17 * Math.Abs(sum); n++)
        {
            term *= 2.0 * x * x / (2 * n + 1);
            sum += term;
        }

        return 2.0 / Math.Sqrt(Math.PI) * Math.Exp(-x * x) * sum;
    }

    // ── Tensors ─────────────────────────────────────────────────────────────────────────────────────────────────

    private sealed class Tensor
    {
        internal Tensor(double[] data, params int[] shape)
        {
            if (data.Length != shape.Aggregate(1, (count, dimension) => count * dimension))
                throw new InvalidOperationException($"{data.Length} values do not fill shape [{string.Join(",", shape)}].");
            Data = data;
            Shape = shape;
        }

        internal double[] Data { get; }

        internal int[] Shape { get; }

        // The value a float32 network would hold after each layer.
        internal Tensor Map(Func<double, double> function) => new(Data.Select(value => (double)(float)function(value)).ToArray(), Shape);

        internal static Tensor Broadcast(Tensor left, Tensor right, Func<double, double, double> function)
        {
            int rank = Math.Max(left.Shape.Length, right.Shape.Length);
            int[] a = Pad(left.Shape, rank);
            int[] b = Pad(right.Shape, rank);
            var shape = new int[rank];
            for (int axis = 0; axis < rank; axis++)
            {
                if (a[axis] != b[axis] && a[axis] != 1 && b[axis] != 1)
                    throw new InvalidOperationException($"Shapes [{string.Join(",", left.Shape)}] and [{string.Join(",", right.Shape)}] do not broadcast.");
                shape[axis] = Math.Max(a[axis], b[axis]);
            }

            var data = new double[shape.Aggregate(1, (count, dimension) => count * dimension)];
            var index = new int[rank];
            for (int i = 0; i < data.Length; i++)
            {
                int rest = i;
                for (int axis = rank - 1; axis >= 0; axis--)
                {
                    index[axis] = rest % shape[axis];
                    rest /= shape[axis];
                }

                data[i] = (float)function(left.Data[Offset(a, index)], right.Data[Offset(b, index)]);
            }

            return new Tensor(data, shape);
        }

        internal static Tensor MatMul(Tensor left, Tensor right)
        {
            if (left.Shape.Length != 2 || right.Shape.Length != 2 || left.Shape[1] != right.Shape[0])
                throw new InvalidOperationException($"Cannot multiply [{string.Join(",", left.Shape)}] by [{string.Join(",", right.Shape)}].");
            int rows = left.Shape[0], inner = left.Shape[1], columns = right.Shape[1];
            var data = new double[rows * columns];
            for (int i = 0; i < rows; i++)
            {
                for (int j = 0; j < columns; j++)
                {
                    double sum = 0.0;
                    for (int k = 0; k < inner; k++) sum += left.Data[i * inner + k] * right.Data[k * columns + j];
                    data[i * columns + j] = (float)sum;
                }
            }

            return new Tensor(data, rows, columns);
        }

        internal Tensor Transpose()
        {
            if (Shape.Length != 2) throw new InvalidOperationException("Only a matrix is transposed here.");
            int rows = Shape[0], columns = Shape[1];
            var data = new double[Data.Length];
            for (int i = 0; i < rows; i++)
            {
                for (int j = 0; j < columns; j++) data[j * rows + i] = Data[i * columns + j];
            }

            return new Tensor(data, columns, rows);
        }

        internal Tensor Softmax(int axis)
        {
            if (axis < 0) axis += Shape.Length;
            if (axis != Shape.Length - 1) throw new InvalidOperationException("Only a softmax along the last axis is evaluated here.");
            int width = Shape[axis];
            var data = new double[Data.Length];
            for (int start = 0; start < Data.Length; start += width)
            {
                double largest = Enumerable.Range(start, width).Max(i => Data[i]);
                double total = Enumerable.Range(start, width).Sum(i => Math.Exp(Data[i] - largest));
                for (int i = start; i < start + width; i++) data[i] = (float)(Math.Exp(Data[i] - largest) / total);
            }

            return new Tensor(data, Shape);
        }

        internal Tensor Gather(Tensor indices, int axis)
        {
            if (indices.Shape.Length != 1) throw new InvalidOperationException("Only a vector of indices is gathered here.");
            if (axis < 0) axis += Shape.Length;
            int[] shape = (int[])Shape.Clone();
            shape[axis] = indices.Data.Length;
            var data = new double[shape.Aggregate(1, (count, dimension) => count * dimension)];
            var index = new int[shape.Length];
            for (int i = 0; i < data.Length; i++)
            {
                int rest = i;
                for (int a = shape.Length - 1; a >= 0; a--)
                {
                    index[a] = rest % shape[a];
                    rest /= shape[a];
                }

                index[axis] = checked((int)indices.Data[index[axis]]);
                if (index[axis] < 0 || index[axis] >= Shape[axis])
                    throw new InvalidOperationException($"Index {index[axis]} is outside axis {axis} of length {Shape[axis]}.");
                data[i] = Data[Offset(Shape, index)];
            }

            return new Tensor(data, shape);
        }

        internal Tensor ExpandDims(long[] axes)
        {
            int rank = Shape.Length + axes.Length;
            var at = new HashSet<int>(axes.Select(axis => (int)(axis < 0 ? axis + rank : axis)));
            var shape = new int[rank];
            int next = 0;
            for (int axis = 0; axis < rank; axis++) shape[axis] = at.Contains(axis) ? 1 : Shape[next++];
            return new Tensor(Data, shape);
        }

        internal Tensor Squeeze(long[]? axes)
        {
            var at = axes is null ? null : new HashSet<int>(axes.Select(axis => (int)(axis < 0 ? axis + Shape.Length : axis)));
            var shape = Shape.Where((dimension, axis) => at is null ? dimension != 1 : !at.Contains(axis)).ToArray();
            return new Tensor(Data, shape.Length == 0 ? new[] { 1 } : shape);
        }

        internal Tensor ReduceSum(long[] axes, bool keepDimensions)
        {
            var at = new HashSet<int>(axes.Select(axis => (int)(axis < 0 ? axis + Shape.Length : axis)));
            int[] kept = Shape.Select((dimension, axis) => at.Contains(axis) ? 1 : dimension).ToArray();
            var data = new double[kept.Aggregate(1, (count, dimension) => count * dimension)];
            var index = new int[Shape.Length];
            for (int i = 0; i < Data.Length; i++)
            {
                int rest = i;
                for (int axis = Shape.Length - 1; axis >= 0; axis--)
                {
                    index[axis] = at.Contains(axis) ? 0 : rest % Shape[axis];
                    rest /= Shape[axis];
                }

                data[Offset(kept, index)] += Data[i];
            }

            for (int i = 0; i < data.Length; i++) data[i] = (float)data[i];
            int[] shape = keepDimensions ? kept : kept.Where((_, axis) => !at.Contains(axis)).ToArray();
            return new Tensor(data, shape.Length == 0 ? new[] { 1 } : shape);
        }

        private static int[] Pad(int[] shape, int rank)
        {
            var padded = Enumerable.Repeat(1, rank).ToArray();
            Array.Copy(shape, 0, padded, rank - shape.Length, shape.Length);
            return padded;
        }

        // The flat offset of an index, an axis of length 1 reading its only element.
        private static int Offset(int[] shape, int[] index)
        {
            int offset = 0;
            for (int axis = 0; axis < shape.Length; axis++) offset = offset * shape[axis] + (shape[axis] == 1 ? 0 : index[axis]);
            return offset;
        }
    }

    // ── The protobuf wire format ────────────────────────────────────────────────────────────────────────────────

    private sealed class Message
    {
        private readonly Dictionary<int, List<Field>> _fields = new();

        internal IEnumerable<int> FieldNumbers => _fields.Keys;

        internal static Message Parse(byte[] bytes)
        {
            var message = new Message();
            int position = 0;
            while (position < bytes.Length)
            {
                ulong tag = Varint(bytes, ref position);
                int number = (int)(tag >> 3);
                var field = new Field { WireType = (int)(tag & 7) };
                switch (field.WireType)
                {
                    case 0:
                        field.Bits = Varint(bytes, ref position);
                        break;
                    case 1:
                        field.Bits = BitConverter.ToUInt64(bytes, position);
                        position += 8;
                        break;
                    case 2:
                        int length = checked((int)Varint(bytes, ref position));
                        field.Bytes = new byte[length];
                        Array.Copy(bytes, position, field.Bytes, 0, length);
                        position += length;
                        break;
                    case 5:
                        field.Bits = BitConverter.ToUInt32(bytes, position);
                        position += 4;
                        break;
                    default:
                        throw new InvalidOperationException($"Wire type {field.WireType} is not one a Core ML model uses.");
                }

                if (!message._fields.TryGetValue(number, out List<Field>? list))
                {
                    list = new List<Field>();
                    message._fields[number] = list;
                }

                list.Add(field);
            }

            return message;
        }

        internal bool Has(int number) => _fields.ContainsKey(number);

        internal IEnumerable<Message> Messages(int number) =>
            _fields.TryGetValue(number, out List<Field>? fields) ? fields.Select(field => Parse(field.Bytes)) : Enumerable.Empty<Message>();

        internal Message Single(int number) => Messages(number).Single();

        internal long Int(int number) => _fields.TryGetValue(number, out List<Field>? fields) ? (long)fields[fields.Count - 1].Bits : 0;

        internal float Float(int number) =>
            _fields.TryGetValue(number, out List<Field>? fields) ? BitConverter.ToSingle(BitConverter.GetBytes((uint)fields[fields.Count - 1].Bits), 0) : 0f;

        internal double Double(int number) =>
            _fields.TryGetValue(number, out List<Field>? fields) ? BitConverter.Int64BitsToDouble((long)fields[fields.Count - 1].Bits) : 0.0;

        internal string Text(int number) => Texts(number).Single();

        internal IEnumerable<string> Texts(int number) =>
            _fields.TryGetValue(number, out List<Field>? fields) ? fields.Select(field => Encoding.UTF8.GetString(field.Bytes)) : Enumerable.Empty<string>();

        // A repeated integer field, packed or one value per tag.
        internal long[] Ints(int number)
        {
            var values = new List<long>();
            if (!_fields.TryGetValue(number, out List<Field>? fields)) return values.ToArray();
            foreach (Field field in fields)
            {
                if (field.WireType == 0)
                {
                    values.Add((long)field.Bits);
                    continue;
                }

                int position = 0;
                while (position < field.Bytes.Length) values.Add((long)Varint(field.Bytes, ref position));
            }

            return values.ToArray();
        }

        internal float[] Floats(int number)
        {
            var values = new List<float>();
            if (!_fields.TryGetValue(number, out List<Field>? fields)) return values.ToArray();
            foreach (Field field in fields)
            {
                if (field.WireType == 5)
                {
                    values.Add(BitConverter.ToSingle(BitConverter.GetBytes((uint)field.Bits), 0));
                    continue;
                }

                for (int position = 0; position < field.Bytes.Length; position += 4) values.Add(BitConverter.ToSingle(field.Bytes, position));
            }

            return values.ToArray();
        }

        internal double[] Doubles(int number)
        {
            var values = new List<double>();
            if (!_fields.TryGetValue(number, out List<Field>? fields)) return values.ToArray();
            foreach (Field field in fields)
            {
                if (field.WireType == 1)
                {
                    values.Add(BitConverter.Int64BitsToDouble((long)field.Bits));
                    continue;
                }

                for (int position = 0; position < field.Bytes.Length; position += 8) values.Add(BitConverter.ToDouble(field.Bytes, position));
            }

            return values.ToArray();
        }

        private static ulong Varint(byte[] bytes, ref int position)
        {
            ulong value = 0;
            int shift = 0;
            while (true)
            {
                byte current = bytes[position++];
                value |= (ulong)(current & 0x7F) << shift;
                if ((current & 0x80) == 0) return value;
                shift += 7;
            }
        }
    }

    private sealed class Field
    {
        internal int WireType { get; set; }

        internal ulong Bits { get; set; }

        internal byte[] Bytes { get; set; } = Array.Empty<byte>();
    }
}
